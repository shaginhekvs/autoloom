"""
AutoLoom v6 TinyStories 20%-Better Campaign (RAM-Safe Wide 4L/512d):
Target: Beat `roneneldan/TinyStories-3M` (8.28M total params, 0.6066 BPB) by >= 20% lower BPB
(<= 0.4853 BPB, byte PPL <= 1.400) on the EXACT SAME 512 official `roneneldan/TinyStories`
validation stories (reference: 68.5M-param `roneneldan/TinyStories-33M` scores 0.4487 BPB).

Architecture: AutoLoom Standard Hybrid 4L/512d (`V=8,192`, 20.99M total params — 3.26x smaller
than `TinyStories-33M`, 4.40 GB peak RAM, ~17,560 tok/s -> ~255M unique tokens in 4h).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.bench_tinystories3m import OUT_DIR, eval_hf_tinystories3m, get_official_val_stories
from benchmarks.evolve_tinystories_v5_20pct import train_ts_v5
from candidates.mlx_architectures import ModelConfig
from candidates.run_mlx_trial import TrainConfig


def main():
    stories = get_official_val_stories()
    hf_res = eval_hf_tinystories3m(stories)
    hf_bpb = hf_res["bpb"]

    label = "autoloom_v6_std_4L512_V8k_ts_14400s"
    mc = ModelConfig(
        arch_type="standard", vocab_size=8192, d_model=512, n_layer=4, n_head=8, n_kv_head=8,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
    )
    tc = TrainConfig(
        seed=1337, budget_seconds=14400.0, batch_size=32,
        use_muon=True, lr_adam=4e-3, lr_muon=0.035, ns_steps=2,
        muon_mom_warmup_steps=300, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
        schedule="wsd_1sqrt", warmup_frac=0.015, cooldown_frac=0.25, min_lr_ratio=0.0,
        seq_curriculum=[[0.0, 256, 32], [0.90, 512, 16]],
        use_compile=True, compile_split_opt=False,
    )
    res = train_ts_v5(label, mc, tc, stories, hf_bpb)
    (OUT_DIR / "summary_v6.json").write_text(json.dumps({"hf_baseline": hf_res, "v6_run": res}, indent=2) + "\n")
    print("\n=== TINYSTORIES-3M V6 (20%-BETTER CAMPAIGN) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
