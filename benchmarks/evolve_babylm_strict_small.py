"""
AutoLoom Evolution Round 2 for BabyLM Strict-Small (10M words) -> BLiMP (67 subtasks):
Target to beat: `BabyLM-community/babylm-baseline-10m-gpt2` (98.43M params, 63.14% BLiMP macro acc).

Round 1 (1,200s, ~1.2-1.6 epochs) reached 61.76% (Looped 11.61M) and 61.48% (Standard 16.93M).
Round 2 applies three targeted AutoLoom upgrades:
  1. `seq_len=256, batch_size=32` (matches short/medium BabyLM sentences & BLiMP eval, faster attention).
  2. `budget_seconds=2400.0` (~4-5 epochs over the exact 10M-word `BabyLM-2026-Strict-Small` corpus).
  3. Multi-epoch regularization: `weight_decay=0.10`, `lr_muon=0.025`, `lr_adam=3e-3`, `cooldown_frac=0.30`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.bench_babylm_strict_small import (
    OUT_DIR,
    eval_hf_babylm_blimp,
    load_blimp_pairs,
    train_autoloom_babylm,
)
from candidates.mlx_architectures import ModelConfig
from candidates.run_mlx_trial import TrainConfig


def main():
    blimp = load_blimp_pairs(pairs_per_task=200)  # Exact same 67 subtasks x 200 = 13,400 pairs
    hf_res = eval_hf_babylm_blimp(blimp)
    target_acc = hf_res["macro_accuracy"]

    runs = [
        (
            "autoloom_v4_looped_d384_babylm_2400s",
            ModelConfig(
                arch_type="looped", vocab_size=8192, d_model=384, n_head=6, n_kv_head=6,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                conv_in_core=True, value_residual=True, x0_residual=True,
                n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
                loop_input_inject=True, loop_step_emb=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=2400.0, batch_size=32,
                use_muon=True, lr_adam=3e-3, lr_muon=0.025, ns_steps=2,
                muon_mom_warmup_steps=250, weight_decay=0.10, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.02, cooldown_frac=0.30, min_lr_ratio=0.0,
                seq_curriculum=[[0.0, 128, 32], [0.03, 256, 32]],
                use_compile=True, compile_split_opt=True,
            ),
        ),
        (
            "autoloom_v4_std_6L384_babylm_2400s",
            ModelConfig(
                arch_type="standard", vocab_size=8192, d_model=384, n_layer=6, n_head=6, n_kv_head=6,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=2400.0, batch_size=32,
                use_muon=True, lr_adam=3e-3, lr_muon=0.025, ns_steps=2,
                muon_mom_warmup_steps=250, weight_decay=0.10, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.02, cooldown_frac=0.30, min_lr_ratio=0.0,
                seq_curriculum=[[0.0, 128, 32], [0.03, 256, 32]],
                use_compile=True, compile_split_opt=False,
            ),
        ),
    ]

    summary = {"hf_baseline": hf_res, "autoloom_v4_runs": {}}
    for label, mc, tc in runs:
        summary["autoloom_v4_runs"][label] = train_autoloom_babylm(label, mc, tc, blimp, target_acc)
    (OUT_DIR / "summary_v4.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== BABYLM STRICT-SMALL (BLiMP) EVOLUTION ROUND 2 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
