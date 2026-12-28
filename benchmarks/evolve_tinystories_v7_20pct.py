"""
AutoLoom v7 TinyStories 20%-Better Overnight Push (RAM-Safe 6L/512d, 8 hours solo):
Target: Beat `roneneldan/TinyStories-3M` (8.28M total params, 0.6066 BPB) by >= 20% lower BPB
(<= 0.4853 BPB, byte PPL <= 1.400) on the EXACT SAME 512 official `roneneldan/TinyStories`
validation stories (reference: 68.5M-param `roneneldan/TinyStories-33M` scores 0.4487 BPB).

Architecture: AutoLoom Standard Hybrid 6L/512d (`V=8,192`, 27.29M total params — 2.51x smaller
than `TinyStories-33M`, `bs=16, sl=256`, synchronous `mx.eval`, ~3.4 GB peak RAM, zero swap),
trained SOLO for 28,800s (8h) on 1,000,000 official `roneneldan/TinyStories` train stories.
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

    label = "autoloom_v7_std_6L512_V8k_ts_28800s"
    mc = ModelConfig(
        arch_type="standard", vocab_size=8192, d_model=512, n_layer=6, n_head=8, n_kv_head=8,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
    )
    tc = TrainConfig(
        seed=1337, budget_seconds=28800.0, batch_size=16,
        use_muon=True, lr_adam=3.5e-3, lr_muon=0.03, ns_steps=2,
        muon_mom_warmup_steps=400, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
        schedule="wsd_1sqrt", warmup_frac=0.01, cooldown_frac=0.25, min_lr_ratio=0.0,
        seq_curriculum=[[0.0, 256, 16], [0.90, 512, 8]],
        use_compile=True, compile_split_opt=False,
    )
    res = train_ts_v5(label, mc, tc, stories, hf_bpb)
    (OUT_DIR / "summary_v7.json").write_text(json.dumps({"hf_baseline": hf_res, "v7_run": res}, indent=2) + "\n")
    print("\n=== TINYSTORIES-3M V7 (20%-BETTER CAMPAIGN) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
