"""
Experiment C — Controlled 180s enwik8 Ablation of 2025-2026 Novel Architectures inside AutoLoom:
  1. Differential Attention (`diff_attn=True`, Ye et al., 2024)
  2. Manifold-Constrained Hyper-Connections (`mhc_lanes=2`, DeepSeek Jan 2026, Birkhoff polytope)
  3. Gated DeltaNet 3:1 Hybrid (`deltanet_ratio=3`, Yang et al., 2024/2025)
  4. Looped Recurrent-Depth + mHC-2 (`arch_type="looped", mhc_lanes=2`)

Compared directly against our verified 3-seed baselines on the identical 180s enwik8 protocol:
  - Standard Hybrid (4L/256d, 3.29M): 2.0147 val / 1.9812 sealed test BPB (seed 1337: 1.9787 test, 51.19x)
  - Looped Recurrent-Depth (1+1x4+1, 2.50M): 1.9586 val / 1.9235 sealed test BPB (seed 1337: 1.8963 test, 23.80x)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from candidates.mlx_architectures import ModelConfig
from candidates.run_mlx_trial import TrainConfig, run_trial

OUT_DIR = ROOT / "research" / "enwik8-10x-campaign" / "novel_archs_v4"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def base_std_cfg(**kw) -> ModelConfig:
    return ModelConfig(
        arch_type="standard", vocab_size=256, d_model=256, n_layer=4, n_head=4, n_kv_head=4,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16", **kw,
    )


def base_looped_cfg(**kw) -> ModelConfig:
    return ModelConfig(
        arch_type="looped", vocab_size=256, d_model=256, n_head=4, n_kv_head=4,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        conv_in_core=True, value_residual=True, x0_residual=True,
        n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
        loop_input_inject=True, loop_step_emb=True, dtype="bfloat16", **kw,
    )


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
        ("v4_std_diffattn", base_std_cfg(diff_attn=True)),
        ("v4_std_mhc2", base_std_cfg(mhc_lanes=2)),
        ("v4_std_deltanet31", base_std_cfg(deltanet_ratio=3)),
        ("v4_looped_mhc2", base_looped_cfg(mhc_lanes=2)),
    ]
    results = {}
    for name, mc in variants:
        print(f"\n=== Running Novel Arch v4: {name} (180s enwik8) ===", flush=True)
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
        print(f"[{name}] params={results[name]['params']} | val={results[name]['val_bpb']} | "
              f"test={results[name]['sealed_test_bpb']} | speedup={results[name]['speedup_conservative']}x | "
              f"tok/s={results[name]['tokens_per_sec']}", flush=True)

    (OUT_DIR / "summary_novel_archs_v4.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== NOVEL ARCHITECTURES v4 BENCHMARK COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
