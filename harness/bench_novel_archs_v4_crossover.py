"""SIM Crossover of Experiment C winners: Looped + DiffAttn and Standard + DiffAttn + mHC-2 (180s enwik8)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from candidates.run_mlx_trial import TrainConfig, run_trial
from harness.bench_novel_archs_v4 import base_std_cfg, base_looped_cfg, OUT_DIR


def main():
    gpt2_ref = json.loads((ROOT / "research/enwik8-10x-campaign/baselines/gpt2_clean.json").read_text())
    target_bpb = gpt2_ref["final_val_bpb"]
    baseline_time = gpt2_ref.get("elapsed_seconds", gpt2_ref.get("total_train_seconds", 180.1))

    tc = TrainConfig(
        seed=1337, budget_seconds=180.0, batch_size=16,
        use_muon=True, lr_adam=4e-3, lr_muon=0.035, ns_steps=3, weight_decay=0.02,
        schedule="wsd", warmup_frac=0.03, cooldown_frac=0.25, z_loss_coef=1e-4,
        seq_curriculum=[[0.0, 128, 16], [0.05, 256, 16], [0.12, 512, 16]],
        compile_split_opt=True,
        eval_marks=[3.5, 5.0, 7.5, 10.0, 15.0, 30.0, 60.0, 120.0, 180.0],
    )
    variants = [
        ("v4_looped_diffattn", base_looped_cfg(diff_attn=True)),
        ("v4_std_diffattn_mhc2", base_std_cfg(diff_attn=True, mhc_lanes=2)),
    ]
    summary_path = OUT_DIR / "summary_novel_archs_v4.json"
    results = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    for name, mc in variants:
        print(f"\n=== Running SIM Crossover v4: {name} (180s enwik8) ===", flush=True)
        r = run_trial(
            mc, tc,
            target_bpb_gpt2=target_bpb,
            baseline_gpt2_time=baseline_time,
            confirm_sealed_test=True,
            label=name,
        )
        (OUT_DIR / f"{name}.json").write_text(json.dumps(r, indent=2) + "\n")
        sealed = r.get("sealed_test_eval", {})
        results[name] = {
            "params": r.get("params"),
            "val_bpb": r.get("final_val_bpb"),
            "sealed_test_bpb": sealed.get("bpb") if isinstance(sealed, dict) else None,
            "sealed_test_ci": sealed.get("ci95") if isinstance(sealed, dict) else None,
            "speedup_conservative": r.get("speedup_vs_gpt2_conservative"),
            "speedup_interpolated": r.get("speedup_vs_gpt2_interp"),
            "tokens_per_sec": r.get("avg_tokens_per_sec"),
            "feasible": r.get("feasible", True),
        }
        print(f"[{name}] params={results[name]['params']} | val={results[name]['val_bpb']:.4f} | "
              f"test={results[name]['sealed_test_bpb']:.4f}", flush=True)

    summary_path.write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== SIM CROSSOVER v4 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
