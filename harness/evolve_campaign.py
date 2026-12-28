"""
SIM-Guided Self-Evolving Campaign Runner for enwik8 10x Pretraining Discovery.
Executes preregistered trials, updates immutable ledger.jsonl + state.json + sim_memory.json,
and runs adaptive SIM-guided mutations & crossovers across:
  - systems-throughput
  - optimizer-dynamics
  - architecture-inductive-bias
  - looping-architectures
  - curriculum-scheduling
  - crossover-evolution
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.sim_memory import SIMCampaign, atomic_write_json

PYTHON = str(ROOT / ".venv" / "bin" / "python")
RUNNER = str(ROOT / "candidates" / "run_mlx_trial.py")
CAMPAIGN_DIR = ROOT / "research" / "enwik8-10x-campaign"


def load_baselines() -> Dict[str, Any]:
    b_dir = CAMPAIGN_DIR / "baselines"
    out = {}
    for name in ["tinytransformer_orig", "gpt2_clean"]:
        p = b_dir / f"{name}.json"
        if p.exists():
            out[name] = json.loads(p.read_text())
    return out


def execute_single_trial(
    camp: SIMCampaign,
    trial_id: str,
    family: str,
    hypothesis_text: str,
    mechanism: str,
    counterexample: str,
    parent_ids: List[str],
    model_config: Dict[str, Any],
    train_config: Dict[str, Any],
    optimization_target: str = "artifact",
    is_confirmation: bool = False,
) -> Dict[str, Any]:
    baselines = load_baselines()
    target_gpt2 = baselines["gpt2_clean"]["final_val_bpb"]
    target_tiny = baselines["tinytransformer_orig"]["final_val_bpb"]
    t_gpt2 = baselines["gpt2_clean"]["train_seconds"]
    t_tiny = baselines["tinytransformer_orig"]["train_seconds"]

    hyp = {
        "trial_id": trial_id,
        "parent_ids": parent_ids,
        "optimization_target": optimization_target,
        "family": family,
        "hypothesis": hypothesis_text,
        "mechanism": mechanism,
        "counterexample": counterexample,
        "model_config": model_config,
        "train_config": train_config,
    }
    tdir = camp.reserve_trial(trial_id, hyp, is_confirmation=is_confirmation)

    cfg_payload = {
        "label": trial_id,
        "model_config": model_config,
        "train_config": train_config,
        "target_bpb_gpt2": target_gpt2,
        "target_bpb_tinytrans": target_tiny,
        "baseline_gpt2_time": t_gpt2,
        "baseline_tinytrans_time": t_tiny,
    }
    cfg_path = tdir / "config.json"
    out_path = tdir / "raw_results.json"
    atomic_write_json(cfg_path, cfg_payload)

    cmd = [PYTHON, RUNNER, "--config", str(cfg_path), "--out", str(out_path)]
    if is_confirmation:
        cmd.append("--confirm-sealed-test")

    proc = subprocess.run(cmd, capture_output=True, text=True)
    (tdir / "stdout.log").write_text(proc.stdout)
    (tdir / "stderr.log").write_text(proc.stderr)

    if proc.returncode != 0 or not out_path.exists():
        results = {
            "label": trial_id,
            "feasible": False,
            "returncode": proc.returncode,
            "error": proc.stderr[-1000:] if proc.stderr else "Runner crashed",
        }
        diagnosis = {
            "trial_id": trial_id,
            "family": family,
            "criterion_status": "failed",
            "failure_category": "tool",
            "observation": f"Runner exited with code {proc.returncode}",
            "suspected_cause": results["error"][:300],
        }
        decision = {"verdict": "rejected", "promote_incumbent": False, "reason": "execution failure"}
        camp.record_trial_outcome(trial_id, results, diagnosis, decision, is_confirmation=is_confirmation)
        return results

    results = json.loads(out_path.read_text())
    feasible = bool(results.get("feasible", False))
    val_bpb = results.get("final_val_bpb")
    sp_gpt2 = results.get("speedup_vs_gpt2") or 0.0
    sp_gpt2_i = results.get("speedup_vs_gpt2_interp") or 0.0
    sp_tiny = results.get("speedup_vs_tinytrans") or 0.0

    state = camp.load_state()
    prev_best_sp = state.get("best_speedup_vs_gpt2") or 0.0
    prev_best_bpb = state.get("best_val_bpb")

    if not feasible:
        verdict = "rejected"
        promote = False
        reason = "Failed anti-cheat guard or diverged/NaN"
        fail_cat = "artifact"
        lesson = {
            "family": family,
            "outcome": "negative",
            "principle": f"{trial_id} ({mechanism}) failed feasibility: {reason}",
        }
    else:
        improved_sp = sp_gpt2 > prev_best_sp
        improved_bpb = (prev_best_bpb is None) or (val_bpb is not None and val_bpb < prev_best_bpb - 0.005)
        if is_confirmation and sp_gpt2 >= 10.0 and val_bpb < target_gpt2 - 0.15:
            verdict = "verified"
            promote = True
            reason = f"Confirmed {sp_gpt2:.2f}x (interp {sp_gpt2_i:.2f}x) vs GPT-2, val_bpb={val_bpb:.4f}"
        elif improved_sp or improved_bpb:
            verdict = "provisional-winner" if sp_gpt2 >= 10.0 else "archived-promising"
            promote = improved_sp or (sp_gpt2 >= prev_best_sp and improved_bpb)
            reason = (
                f"Improved frontier: speedup_vs_gpt2={sp_gpt2:.2f}x (interp {sp_gpt2_i:.2f}x), "
                f"val_bpb={val_bpb:.4f} (vs GPT-2 {target_gpt2:.4f})"
            )
        else:
            verdict = "archived-promising" if sp_gpt2 >= 5.0 else "rejected"
            promote = False
            reason = f"Did not beat frontier: speedup_vs_gpt2={sp_gpt2:.2f}x, val_bpb={val_bpb:.4f}"
        fail_cat = "none"
        lesson = {
            "family": family,
            "outcome": "positive" if (improved_sp or improved_bpb) else "neutral",
            "principle": (
                f"{trial_id}: {mechanism} -> speedup_vs_gpt2={sp_gpt2:.2f}x (interp {sp_gpt2_i:.2f}x), "
                f"val_bpb={val_bpb:.4f}, tok/s={results.get('tokens_per_sec'):,.0f}"
            ),
        }

    diagnosis = {
        "trial_id": trial_id,
        "family": family,
        "optimization_target": optimization_target,
        "criterion_status": "passed" if feasible else "failed",
        "failure_category": fail_cat,
        "observation": (
            f"val_bpb={val_bpb}, speedup_vs_gpt2={sp_gpt2}x (interp {sp_gpt2_i}x), "
            f"speedup_vs_tinytrans={sp_tiny}x, tok/s={results.get('tokens_per_sec')}, "
            f"params={results.get('params')}"
        ),
        "suspected_cause": mechanism if feasible else reason,
    }
    decision = {"verdict": verdict, "promote_incumbent": promote, "reason": reason}
    camp.record_trial_outcome(
        trial_id,
        results,
        diagnosis,
        decision,
        lesson=lesson,
        is_confirmation=is_confirmation,
    )
    bpb_str = f"{val_bpb:.4f}" if val_bpb is not None else "None"
    print(f"[CAMPAIGN] {trial_id} | {verdict} | sp_gpt2={sp_gpt2:.2f}x (interp {sp_gpt2_i:.2f}x) | "
          f"sp_tiny={sp_tiny:.2f}x | val_bpb={bpb_str} | {reason}", flush=True)
    return results
