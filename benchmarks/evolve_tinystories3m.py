"""
AutoLoom Evolution Round 2 for Hugging Face `roneneldan/TinyStories-3M` (8.28M total params, 0.6066 BPB):
  - Uses Metal-aligned `d_model=256, n_head=4` (2x faster than d=320/n_head=5)
  - Uses `seq_len=256, batch_size=32` for first 85% (faster attention, covers >85% of full stories)
    followed by `seq_len=512, batch_size=16` for final 15% cooldown
  - Trains TWO models strictly SMALLER in total parameters than HF `roneneldan/TinyStories-3M` (8.28M):
      1) Standard Hybrid 6L/256d (6.83M total params — 17.5% smaller than HF 8.28M)
      2) Looped Recurrent-Depth 1+1x4+1 / 256d (4.46M total params — 46.1% smaller than HF 8.28M)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.bench_tinystories3m import (
    OUT_DIR,
    eval_hf_tinystories3m,
    get_official_val_stories,
    train_autoloom_ts,
)
from candidates.mlx_architectures import ModelConfig
from candidates.run_mlx_trial import TrainConfig


def main():
    stories = get_official_val_stories()
    hf_res = eval_hf_tinystories3m(stories)
    target_bpb = hf_res["bpb"]

    runs = [
        (
            "autoloom_v4_std_6L256_ts_2400s",
            ModelConfig(
                arch_type="standard", vocab_size=4096, d_model=256, n_layer=6, n_head=4, n_kv_head=4,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=2400.0, batch_size=32,
                use_muon=True, lr_adam=5e-3, lr_muon=0.04, ns_steps=2,
                muon_mom_warmup_steps=200, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.015, cooldown_frac=0.30, min_lr_ratio=0.0,
                seq_curriculum=[[0.0, 128, 32], [0.02, 256, 32], [0.85, 512, 16]],
                use_compile=True, compile_split_opt=False,
            ),
        ),
        (
            "autoloom_v4_looped_d256_ts_2400s",
            ModelConfig(
                arch_type="looped", vocab_size=4096, d_model=256, n_head=4, n_kv_head=4,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                conv_in_core=True, value_residual=True, x0_residual=True,
                n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
                loop_input_inject=True, loop_step_emb=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=2400.0, batch_size=32,
                use_muon=True, lr_adam=5e-3, lr_muon=0.04, ns_steps=2,
                muon_mom_warmup_steps=200, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.015, cooldown_frac=0.30, min_lr_ratio=0.0,
                seq_curriculum=[[0.0, 128, 32], [0.02, 256, 32], [0.85, 512, 16]],
                use_compile=True, compile_split_opt=True,
            ),
        ),
    ]

    results = {"hf_baseline": hf_res, "autoloom_v4_runs": {}}
    for label, mc, tc in runs:
        results["autoloom_v4_runs"][label] = train_autoloom_ts(label, mc, tc, stories, target_bpb)
    (OUT_DIR / "summary_v4.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== TINYSTORIES-3M EVOLUTION ROUND 2 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
