"""
Stage 6: Breaking >=10.0x vs 30-Min Clean GPT-2 (H11-H15, 180s each).
Hypotheses grounded in Stage 5 diagnosis:
  - H11: bs=16 (1,750 steps instead of 942!) + ns_steps=2 + wsd_1sqrt (cd=0.35, min_lr=0) + async_pipeline
  - H12: Same as H11 with conv_first_only=True (k=7 in Layer 0 only -> higher tok/s + wider byte window!)
  - H13: Same as H12 with Cosine schedule (smooth decay vs WSD flat plateau)
  - H14: Deeper 5L/256d (4.07M params) + conv_first_only (k=7) + bs=16 + wsd_1sqrt + async_pipeline
  - H15: Looped Recurrent-Depth (1+1x4+1, d=256) + conv in prelude only (k=7) + bs=16 + wsd_1sqrt + async_pipeline
Target: val_bpb <= 1.6739 in <= 180.0s (>= 10.0x vs 30-min 10.94M Clean GPT-2!).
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
OUT_DIR = ROOT / "research" / "enwik8-10x-campaign" / "stage6_harness_v22"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    gpt2_1800 = json.loads((LH_DIR / "LH01_gpt2_clean_1800s.json").read_text())
    target_val = gpt2_1800["final_val_bpb"]
    gpt2_t = gpt2_1800["train_seconds"]
    gpt2_tok = gpt2_1800["tokens_seen"]
    eval_marks = [30.0, 60.0, 90.0, 120.0, 150.0, 180.0]

    trials = [
        (
            "H11_std_4L256_bs16_ns2_async",
            ModelConfig(
                arch_type="standard", d_model=256, n_layer=4, n_head=4, n_kv_head=4,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=180.0, batch_size=16,
                use_muon=True, lr_adam=4.5e-3, lr_muon=0.04, ns_steps=2,
                muon_mom_warmup_steps=200, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.35, min_lr_ratio=0.0,
                swa_cooldown=False, async_pipeline=True,
                seq_curriculum=[[0.0, 128, 16], [0.04, 256, 16], [0.10, 512, 16]],
                use_compile=True, compile_split_opt=False, eval_marks=eval_marks,
            ),
        ),
        (
            "H12_std_4L256_conv0k7_bs16_async",
            ModelConfig(
                arch_type="standard", d_model=256, n_layer=4, n_head=4, n_kv_head=4,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=7, conv_gated=False,
                conv_first_only=True,
                value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=180.0, batch_size=16,
                use_muon=True, lr_adam=4.5e-3, lr_muon=0.04, ns_steps=2,
                muon_mom_warmup_steps=200, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.35, min_lr_ratio=0.0,
                swa_cooldown=False, async_pipeline=True,
                seq_curriculum=[[0.0, 128, 16], [0.04, 256, 16], [0.10, 512, 16]],
                use_compile=True, compile_split_opt=False, eval_marks=eval_marks,
            ),
        ),
        (
            "H13_std_4L256_conv0k7_cosine",
            ModelConfig(
                arch_type="standard", d_model=256, n_layer=4, n_head=4, n_kv_head=4,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=7, conv_gated=False,
                conv_first_only=True,
                value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=180.0, batch_size=16,
                use_muon=True, lr_adam=5e-3, lr_muon=0.045, ns_steps=2,
                muon_mom_warmup_steps=200, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="cosine", warmup_frac=0.03, min_lr_ratio=0.0,
                swa_cooldown=False, async_pipeline=True,
                seq_curriculum=[[0.0, 128, 16], [0.04, 256, 16], [0.10, 512, 16]],
                use_compile=True, compile_split_opt=False, eval_marks=eval_marks,
            ),
        ),
        (
            "H14_std_5L256_conv0k7_bs16_async",
            ModelConfig(
                arch_type="standard", d_model=256, n_layer=5, n_head=4, n_kv_head=4,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=7, conv_gated=False,
                conv_first_only=True,
                value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=180.0, batch_size=16,
                use_muon=True, lr_adam=4.5e-3, lr_muon=0.04, ns_steps=2,
                muon_mom_warmup_steps=200, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.35, min_lr_ratio=0.0,
                swa_cooldown=False, async_pipeline=True,
                seq_curriculum=[[0.0, 128, 16], [0.04, 256, 16], [0.10, 512, 16]],
                use_compile=True, compile_split_opt=False, eval_marks=eval_marks,
            ),
        ),
        (
            "H15_looped_1x4_conv0k7_bs16_async",
            ModelConfig(
                arch_type="looped", d_model=256, n_head=4, n_kv_head=4,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=7, conv_gated=False,
                conv_in_core=False,
                value_residual=True, x0_residual=True,
                n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
                loop_input_inject=True, loop_step_emb=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=180.0, batch_size=16,
                use_muon=True, lr_adam=4.5e-3, lr_muon=0.04, ns_steps=2,
                muon_mom_warmup_steps=200, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.35, min_lr_ratio=0.0,
                swa_cooldown=False, async_pipeline=True,
                seq_curriculum=[[0.0, 128, 16], [0.04, 256, 16], [0.10, 512, 16]],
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
        print(f"[STAGE6] {label} | val_bpb={res['final_val_bpb']:.4f} (target {target_val:.4f}) | "
              f"10x_BEAT={beat_10x} | tok/s={res['tokens_per_sec']:,.0f}", flush=True)

    (OUT_DIR / "stage6_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== STAGE 6 COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
