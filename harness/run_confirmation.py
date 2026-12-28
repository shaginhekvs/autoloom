"""
Independent Multi-Seed Sealed-Test Confirmation Suite (Reserved Confirmation Budget).
Runs the 2 Pareto Finalists (Standard Hybrid + Looped Recurrent-Depth) for the exact
180.0s baseline budget across 3 independent seeds (1337, 2026, 4242), opening the
sealed enwik8_test.bin split (1024 windows = 524,288 bytes) with 95% bootstrap CIs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Any, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.evolve_campaign import execute_single_trial, load_baselines
from harness.run_stage3_evolution import mcfg, tcfg
from harness.sim_memory import SIMCampaign, atomic_write_json

EVAL_MARKS_180S = [1.5, 2.5, 3.5, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0]
SEEDS = [1337, 2026, 4242]


def main():
    camp = SIMCampaign()
    baselines = load_baselines()
    gpt2_tok = baselines["gpt2_clean"]["tokens_seen"]

    finalists = [
        (
            "std_hybrid_finalist",
            "crossover-evolution",
            "Finalist 1 (Standard Hybrid): 4L/256d + fast slice-conv SiLU + ReLU^2 + QK-Norm + ValueRes + x0 + U-Net + untied lm_head + Muon(ns=3) + WSD + SeqCurr.",
            ["T042_std_d256_4L_sliceconv_silu"],
            mcfg(conv_gated=False),
            tcfg(
                budget_seconds=180.0,
                seq_curriculum=[[0.0, 128, 16], [0.05, 256, 16], [0.12, 512, 16]],
                eval_marks=EVAL_MARKS_180S,
            ),
        ),
        (
            "looped_plc_finalist",
            "looping-architectures",
            "Finalist 2 (Looped Recurrent-Depth): 2.50M params, Prelude(1L conv) + Shared Core(1L conv x 4 loops) + Coda(1L) = 6 eff layers, Fixed L=4 + compile_split_opt + Muon(ns=3) + WSD + SeqCurr.",
            ["T043_looped_d256_1x4_sliceconv_fixedL"],
            mcfg(
                arch_type="looped",
                d_model=256, n_head=4, n_kv_head=4,
                conv_gated=False, conv_in_core=True,
                n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
            ),
            tcfg(
                budget_seconds=180.0,
                compile_split_opt=True,
                loop_curriculum=[],
                seq_curriculum=[[0.0, 128, 16], [0.05, 256, 16], [0.12, 512, 16]],
                eval_marks=EVAL_MARKS_180S,
            ),
        ),
    ]

    summary: Dict[str, Any] = {"seeds": SEEDS, "finalists": {}}
    trial_num = 44

    for fname, family, desc, parents, model_c, train_c in finalists:
        runs: List[Dict[str, Any]] = []
        for seed in SEEDS:
            tid = f"C{trial_num:03d}_{fname}_s{seed}"
            trial_num += 1
            tc = dict(train_c)
            tc["seed"] = seed
            res = execute_single_trial(
                camp,
                tid,
                family,
                f"Independent 180s sealed-test confirmation ({fname}, seed={seed}): {desc}",
                desc,
                "Could fail if discovery overfit seed=1337 or val windows.",
                parents,
                model_c,
                tc,
                optimization_target="artifact",
                is_confirmation=True,
            )
            runs.append(res)

        sp_cons = [r["speedup_vs_gpt2"] for r in runs if r.get("speedup_vs_gpt2")]
        sp_interp = [r["speedup_vs_gpt2_interp"] for r in runs if r.get("speedup_vs_gpt2_interp")]
        sp_tiny = [r["speedup_vs_tinytrans"] for r in runs if r.get("speedup_vs_tinytrans")]
        tok_eff = [gpt2_tok / r["tokens_to_gpt2_bpb"] for r in runs if r.get("tokens_to_gpt2_bpb")]
        val_bpbs = [r["final_val_bpb"] for r in runs if r.get("final_val_bpb") is not None]
        test_bpbs = [r["sealed_test_eval"]["bpb"] for r in runs if r.get("sealed_test_eval")]
        all_guards = all(r.get("feasible", False) for r in runs)

        summary["finalists"][fname] = {
            "all_guards_passed": all_guards,
            "params": runs[0].get("params") if runs else None,
            "speedup_vs_gpt2_cons_mean": round(float(np.mean(sp_cons)), 2) if sp_cons else None,
            "speedup_vs_gpt2_cons_std": round(float(np.std(sp_cons)), 2) if sp_cons else None,
            "speedup_vs_gpt2_interp_mean": round(float(np.mean(sp_interp)), 2) if sp_interp else None,
            "speedup_vs_tinytrans_cons_mean": round(float(np.mean(sp_tiny)), 2) if sp_tiny else None,
            "token_efficiency_speedup_vs_gpt2_mean": round(float(np.mean(tok_eff)), 2) if tok_eff else None,
            "val_bpb_180s_mean": round(float(np.mean(val_bpbs)), 4) if val_bpbs else None,
            "val_bpb_180s_std": round(float(np.std(val_bpbs)), 4) if val_bpbs else None,
            "sealed_test_bpb_180s_mean": round(float(np.mean(test_bpbs)), 4) if test_bpbs else None,
            "sealed_test_bpb_180s_std": round(float(np.std(test_bpbs)), 4) if test_bpbs else None,
            "per_seed": [
                {
                    "seed": s,
                    "feasible": r.get("feasible"),
                    "time_to_gpt2_s": r.get("time_to_gpt2_bpb_s"),
                    "speedup_vs_gpt2": r.get("speedup_vs_gpt2"),
                    "speedup_vs_gpt2_interp": r.get("speedup_vs_gpt2_interp"),
                    "tokens_to_gpt2": r.get("tokens_to_gpt2_bpb"),
                    "tokens_per_sec": r.get("tokens_per_sec"),
                    "val_bpb_180s": r.get("final_val_bpb"),
                    "sealed_test_bpb_180s": r["sealed_test_eval"]["bpb"] if r.get("sealed_test_eval") else None,
                    "sealed_test_ci95": r["sealed_test_eval"]["bpb_ci95"] if r.get("sealed_test_eval") else None,
                }
                for s, r in zip(SEEDS, runs)
            ],
        }

    out_path = ROOT / "research" / "enwik8-10x-campaign" / "confirmation_summary.json"
    atomic_write_json(out_path, summary)
    print("\n=== MULTI-SEED SEALED-TEST CONFIRMATION COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
