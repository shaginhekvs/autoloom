"""
Self-Improvement Memory (SIM) & Research-Loop Campaign State Manager.
Inspired by arXiv:2611.18856 (Continual Recursive Self-Improvement with SIM)
and the research-loop protocol (immutable ledger.jsonl + atomic state.json + handoff.md).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
CAMPAIGN_DIR = ROOT / "research" / "enwik8-10x-campaign"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


class SIMCampaign:
    """
    Manages:
      - contract.json (frozen campaign rules, baselines, budgets)
      - ledger.jsonl (append-only event log)
      - state.json (derived state, incumbent, Pareto archive, trial counters)
      - sim_memory.json (Self-Improvement Memory grouped by mechanism/problem family)
      - trials/<id>/ (immutable per-trial artifacts, hypotheses, raw results, diagnoses)
    """

    def __init__(self, campaign_dir: Path = CAMPAIGN_DIR):
        self.dir = campaign_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "trials").mkdir(exist_ok=True)
        self.contract_path = self.dir / "contract.json"
        self.ledger_path = self.dir / "ledger.jsonl"
        self.state_path = self.dir / "state.json"
        self.sim_path = self.dir / "sim_memory.json"
        self.handoff_path = self.dir / "handoff.md"

    def append_ledger(self, event: Dict[str, Any]) -> None:
        event = {"timestamp": utc_now(), **event}
        with open(self.ledger_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

    def load_state(self) -> Dict[str, Any]:
        if not self.state_path.exists():
            return {
                "trials_used": 0,
                "trials_reserved": 0,
                "confirmation_used": 0,
                "incumbent": None,
                "archive": [],
                "goal_status": "in_progress",
                "stop_reason": None,
                "baselines": {},
                "best_speedup_vs_gpt2": 0.0,
                "best_speedup_vs_tinytrans": 0.0,
                "best_val_bpb": None,
            }
        return json.loads(self.state_path.read_text())

    def save_state(self, state: Dict[str, Any]) -> None:
        atomic_write_json(self.state_path, state)

    def load_sim(self) -> Dict[str, Any]:
        if not self.sim_path.exists():
            return {
                "schema_version": 1,
                "description": "Self-Improvement Memory (SIM) grouped by problem/mechanism family",
                "families": {},
                "candidate_lessons": [],
            }
        return json.loads(self.sim_path.read_text())

    def save_sim(self, sim: Dict[str, Any]) -> None:
        atomic_write_json(self.sim_path, sim)

    def reserve_trial(
        self,
        trial_id: str,
        hypothesis: Dict[str, Any],
        is_confirmation: bool = False,
    ) -> Path:
        state = self.load_state()
        contract = json.loads(self.contract_path.read_text())
        max_trials = contract["budget"]["max_trials"]
        if state["trials_used"] + state["trials_reserved"] >= max_trials:
            raise RuntimeError(f"Budget exhausted: {state['trials_used']} used, {max_trials} max")
        state["trials_reserved"] += 1
        self.save_state(state)

        tdir = self.dir / "trials" / trial_id
        tdir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(tdir / "hypothesis.json", {"reserved_at": utc_now(), **hypothesis})
        self.append_ledger({
            "event": "trial_reserved",
            "trial_id": trial_id,
            "is_confirmation": is_confirmation,
            "target": hypothesis.get("optimization_target", "artifact"),
            "family": hypothesis.get("family", "general"),
        })
        return tdir

    def record_trial_outcome(
        self,
        trial_id: str,
        results: Dict[str, Any],
        diagnosis: Dict[str, Any],
        decision: Dict[str, Any],
        lesson: Optional[Dict[str, Any]] = None,
        is_confirmation: bool = False,
    ) -> Dict[str, Any]:
        tdir = self.dir / "trials" / trial_id
        atomic_write_json(tdir / "results.json", results)
        atomic_write_json(tdir / "diagnosis.json", diagnosis)
        atomic_write_json(tdir / "decision.json", decision)

        state = self.load_state()
        state["trials_reserved"] = max(0, state["trials_reserved"] - 1)
        state["trials_used"] += 1
        if is_confirmation:
            state["confirmation_used"] += 1

        # Update best metrics and archive if feasible
        verdict = decision.get("verdict", "rejected")
        if verdict in ("verified", "archived-promising", "provisional-winner"):
            val_bpb = results.get("final_val_bpb")
            sp_gpt2 = results.get("speedup_vs_gpt2") or 0.0
            sp_tiny = results.get("speedup_vs_tinytrans") or 0.0
            if val_bpb is not None and (state["best_val_bpb"] is None or val_bpb < state["best_val_bpb"]):
                state["best_val_bpb"] = val_bpb
            if sp_gpt2 > (state["best_speedup_vs_gpt2"] or 0.0):
                state["best_speedup_vs_gpt2"] = sp_gpt2
            if sp_tiny > (state["best_speedup_vs_tinytrans"] or 0.0):
                state["best_speedup_vs_tinytrans"] = sp_tiny

            entry = {
                "trial_id": trial_id,
                "verdict": verdict,
                "family": diagnosis.get("family", "general"),
                "final_val_bpb": val_bpb,
                "time_to_gpt2_bpb_s": results.get("time_to_gpt2_bpb_s"),
                "speedup_vs_gpt2": sp_gpt2,
                "speedup_vs_tinytrans": sp_tiny,
                "tokens_per_sec": results.get("tokens_per_sec"),
                "params": results.get("params"),
                "summary": decision.get("reason", ""),
            }
            state["archive"].append(entry)
            # Keep top 8 diverse entries sorted by best speedup then best val_bpb
            state["archive"] = sorted(
                state["archive"],
                key=lambda e: (-(e.get("speedup_vs_gpt2") or 0.0), e.get("final_val_bpb") or 99.0),
            )[:8]

            if decision.get("promote_incumbent"):
                state["incumbent"] = trial_id

        self.save_state(state)

        # Update Self-Improvement Memory (SIM)
        sim = self.load_sim()
        fam = diagnosis.get("family", "general")
        sim["families"].setdefault(fam, {"trials": [], "working_principles": [], "dead_ends": []})
        sim["families"][fam]["trials"].append({
            "trial_id": trial_id,
            "verdict": verdict,
            "speedup_vs_gpt2": results.get("speedup_vs_gpt2"),
            "final_val_bpb": results.get("final_val_bpb"),
            "observation": diagnosis.get("observation", ""),
            "suspected_cause": diagnosis.get("suspected_cause", ""),
        })
        if lesson:
            sim["candidate_lessons"].append({"trial_id": trial_id, **lesson})
            if lesson.get("outcome") == "positive":
                sim["families"][fam]["working_principles"].append(lesson["principle"])
            elif lesson.get("outcome") == "negative":
                sim["families"][fam]["dead_ends"].append(lesson["principle"])
        self.save_sim(sim)

        self.append_ledger({
            "event": "trial_completed",
            "trial_id": trial_id,
            "verdict": verdict,
            "final_val_bpb": results.get("final_val_bpb"),
            "speedup_vs_gpt2": results.get("speedup_vs_gpt2"),
            "is_confirmation": is_confirmation,
        })
        return state
