"""
Stage 4: Long-Horizon Harness Generalization Discovery (H01-H05, 180s each).
Target: Break Clean GPT-2's 1,800s (30-min) validation quality (1.6739 BPB) in <= 180.0s
(>= 10.0x speedup even at the 30-minute pretraining horizon!) using generalizable harness
mechanisms: WSD 1-sqrt cooldown, Muon momentum warmup, Cooldown SWA, batch-size saturation,
and horizon-appropriate capacity (Standard + Looped Recurrent-Depth).
Sealed test remains LOCKED during Stage 4 discovery.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from candidates.mlx_architectures import ModelConfig
from candidates.run_mlx_trial import TrainConfig, run_trial

LH_DIR = ROOT / "research" / "enwik8-10x-campaign" / "long_horizon_1800s"
OUT_DIR = ROOT / "research" / "enwik8-10x-campaign" / "stage4_harness_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    gpt2_1800 = json.loads((LH_DIR / "LH01_gpt2_clean_1800s.json").read_text())
    target_val = gpt2_1800["final_val_bpb"]
    gpt2_t = gpt2_1800["train_seconds"]
    gpt2_tok = gpt2_1800["tokens_seen"]

    eval_marks = [30.0, 60.0, 90.0, 120.0, 150.0, 180.0]

    trials = [
        (
            "H01_std_4L256_wsd1sqrt_swa_mom",
            ModelConfig(
                arch_type="standard", d_model=256, n_layer=4, n_head=4, n_kv_head=4,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=180.0, batch_size=16,
                use_muon=True, lr_adam=4e-3, lr_muon=0.035, ns_steps=3,
                muon_mom_warmup_steps=200, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.25, min_lr_ratio=0.02,
                swa_cooldown=True, swa_every=8,
                seq_curriculum=[[0.0, 128, 16], [0.05, 256, 16], [0.12, 512, 16]],
                use_compile=True, compile_split_opt=False, eval_marks=eval_marks,
            ),
        ),
        (
            "H02_std_4L256_bs32_ramp_lr045",
            ModelConfig(
                arch_type="standard", d_model=256, n_layer=4, n_head=4, n_kv_head=4,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=180.0, batch_size=32,
                use_muon=True, lr_adam=5e-3, lr_muon=0.045, ns_steps=3,
                muon_mom_warmup_steps=200, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.25, min_lr_ratio=0.02,
                swa_cooldown=True, swa_every=8,
                seq_curriculum=[[0.0, 128, 16], [0.03, 256, 24], [0.08, 512, 32]],
                use_compile=True, compile_split_opt=False, eval_marks=eval_marks,
            ),
        ),
        (
            "H03_std_6L256_bs32_harness",
            ModelConfig(
                arch_type="standard", d_model=256, n_layer=6, n_head=4, n_kv_head=4,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=180.0, batch_size=32,
                use_muon=True, lr_adam=5e-3, lr_muon=0.045, ns_steps=3,
                muon_mom_warmup_steps=200, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.25, min_lr_ratio=0.02,
                swa_cooldown=True, swa_every=8,
                seq_curriculum=[[0.0, 128, 16], [0.03, 256, 24], [0.08, 512, 32]],
                use_compile=True, compile_split_opt=False, eval_marks=eval_marks,
            ),
        ),
        (
            "H04_std_4L320_bs24_harness",
            ModelConfig(
                arch_type="standard", d_model=320, n_layer=4, n_head=5, n_kv_head=5,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=180.0, batch_size=24,
                use_muon=True, lr_adam=4.5e-3, lr_muon=0.04, ns_steps=3,
                muon_mom_warmup_steps=200, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.25, min_lr_ratio=0.02,
                swa_cooldown=True, swa_every=8,
                seq_curriculum=[[0.0, 128, 16], [0.03, 256, 24], [0.08, 512, 24]],
                use_compile=True, compile_split_opt=False, eval_marks=eval_marks,
            ),
        ),
        (
            "H05_looped_d320_1x4_harness",
            ModelConfig(
                arch_type="looped", d_model=320, n_head=5, n_kv_head=5,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                conv_in_core=True, value_residual=True, x0_residual=True,
                n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
                loop_input_inject=True, loop_step_emb=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=180.0, batch_size=24,
                use_muon=True, lr_adam=4.5e-3, lr_muon=0.04, ns_steps=3,
                muon_mom_warmup_steps=200, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.25, min_lr_ratio=0.02,
                swa_cooldown=True, swa_every=8,
                seq_curriculum=[[0.0, 128, 16], [0.03, 256, 24], [0.08, 512, 24]],
                use_compile=True, compile_split_opt=True, eval_marks=eval_marks,
            ),
        ),
    ]

    summary = {"target_gpt2_1800s_val_bpb": target_val, "target_gpt2_1800s_tokens": gpt2_tok, "trials": {}}
    for label, mc, tc in trials:
        res = run_trial(
            model_cfg=mc, train_cfg=tc,
            target_bpb_gpt2=target_val, baseline_gpt2_time=gpt2_t,
            confirm_sealed_test=False, label=label,
        )
        (OUT_DIR / f"{label}.json").write_text(json.dumps(res, indent=2) + "\n")
        beat_10x = bool(res["feasible"] and res["final_val_bpb"] <= target_val)
        summary["trials"][label] = {
            "feasible": res["feasible"],
            "params": res["params"],
            "tokens_seen": res["tokens_seen"],
            "tokens_per_sec": res["tokens_per_sec"],
            "final_val_bpb_180s": res["final_val_bpb"],
            "beat_1800s_gpt2_in_180s_10x": beat_10x,
            "margin_vs_1800s_gpt2": round(target_val - res["final_val_bpb"], 4),
            "token_ratio_vs_1800s_gpt2": round(gpt2_tok / res["tokens_seen"], 2),
        }
        print(f"[STAGE4] {label} | val_bpb={res['final_val_bpb']:.4f} (target {target_val:.4f}) | "
              f"10x_BEAT={beat_10x} | tok/s={res['tokens_per_sec']:,.0f}", flush=True)

    (OUT_DIR / "stage4_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== STAGE 4 COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
