"""
Stage 5: Long-Horizon Harness v2.1 Evolution (H06-H10, 180s each).
Fixes Stage 4's uniform-SWA regression and tests 4 high-leverage generalizable levers:
  - H06: No SWA + WSD 1-sqrt cooldown_frac=0.35 + min_lr=0 + lr_muon=0.055 + ns_steps=2
  - H07: Compute-balanced mlp_ratio=2.5 + GQA 8:2 + extended sl=256@bs=48 -> 512@bs=32 ramp
  - H08: Strict-causal learned Bigram Hash Embedding (bigram_vocab=4096)
  - H09: Crossover (H07 + H08) Standard Hybrid
  - H10: Crossover (H07 + H08) Looped Recurrent-Depth (1+1x4+1)
Target: val_bpb <= 1.6739 in <= 180.0s (>= 10.0x vs 30-min Clean GPT-2!).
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
OUT_DIR = ROOT / "research" / "enwik8-10x-campaign" / "stage5_harness_v21"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    gpt2_1800 = json.loads((LH_DIR / "LH01_gpt2_clean_1800s.json").read_text())
    target_val = gpt2_1800["final_val_bpb"]
    gpt2_t = gpt2_1800["train_seconds"]
    gpt2_tok = gpt2_1800["tokens_seen"]
    eval_marks = [30.0, 60.0, 90.0, 120.0, 150.0, 180.0]

    trials = [
        (
            "H06_std_4L256_noswa_cd35_ns2",
            ModelConfig(
                arch_type="standard", d_model=256, n_layer=4, n_head=4, n_kv_head=4,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=180.0, batch_size=32,
                use_muon=True, lr_adam=5e-3, lr_muon=0.055, ns_steps=2,
                muon_mom_warmup_steps=200, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.35, min_lr_ratio=0.0,
                swa_cooldown=False,
                seq_curriculum=[[0.0, 128, 16], [0.03, 256, 24], [0.08, 512, 32]],
                use_compile=True, compile_split_opt=False, eval_marks=eval_marks,
            ),
        ),
        (
            "H07_std_4L256_mlp25_gqa_sl256ramp",
            ModelConfig(
                arch_type="standard", d_model=256, n_layer=4, n_head=8, n_kv_head=2,
                mlp_ratio=2.5, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=180.0, batch_size=32,
                use_muon=True, lr_adam=5e-3, lr_muon=0.055, ns_steps=2,
                muon_mom_warmup_steps=200, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.35, min_lr_ratio=0.0,
                swa_cooldown=False,
                seq_curriculum=[[0.0, 128, 32], [0.05, 256, 48], [0.55, 512, 32]],
                use_compile=True, compile_split_opt=False, eval_marks=eval_marks,
            ),
        ),
        (
            "H08_std_4L256_bigram4k",
            ModelConfig(
                arch_type="standard", d_model=256, n_layer=4, n_head=4, n_kv_head=4,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                bigram_vocab=4096,
                value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=180.0, batch_size=32,
                use_muon=True, lr_adam=5e-3, lr_muon=0.055, ns_steps=2,
                muon_mom_warmup_steps=200, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.35, min_lr_ratio=0.0,
                swa_cooldown=False,
                seq_curriculum=[[0.0, 128, 16], [0.03, 256, 24], [0.08, 512, 32]],
                use_compile=True, compile_split_opt=False, eval_marks=eval_marks,
            ),
        ),
        (
            "H09_std_crossover_bigram_fast",
            ModelConfig(
                arch_type="standard", d_model=256, n_layer=4, n_head=8, n_kv_head=2,
                mlp_ratio=2.5, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                bigram_vocab=4096,
                value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=180.0, batch_size=32,
                use_muon=True, lr_adam=5e-3, lr_muon=0.055, ns_steps=2,
                muon_mom_warmup_steps=200, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.35, min_lr_ratio=0.0,
                swa_cooldown=False,
                seq_curriculum=[[0.0, 128, 32], [0.05, 256, 48], [0.55, 512, 32]],
                use_compile=True, compile_split_opt=False, eval_marks=eval_marks,
            ),
        ),
        (
            "H10_looped_crossover_bigram_fast",
            ModelConfig(
                arch_type="looped", d_model=256, n_head=8, n_kv_head=2,
                mlp_ratio=2.5, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                conv_in_core=True, bigram_vocab=4096,
                value_residual=True, x0_residual=True,
                n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
                loop_input_inject=True, loop_step_emb=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=180.0, batch_size=32,
                use_muon=True, lr_adam=5e-3, lr_muon=0.055, ns_steps=2,
                muon_mom_warmup_steps=200, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.35, min_lr_ratio=0.0,
                swa_cooldown=False,
                seq_curriculum=[[0.0, 128, 32], [0.05, 256, 48], [0.55, 512, 32]],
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
        print(f"[STAGE5] {label} | val_bpb={res['final_val_bpb']:.4f} (target {target_val:.4f}) | "
              f"10x_BEAT={beat_10x} | tok/s={res['tokens_per_sec']:,.0f}", flush=True)

    (OUT_DIR / "stage5_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== STAGE 5 COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
