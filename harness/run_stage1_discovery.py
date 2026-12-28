"""Stage 1: Controlled Single-Factor Mechanism Discovery (Trials T001-T008)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.evolve_campaign import execute_single_trial, load_baselines
from harness.sim_memory import SIMCampaign

EVAL_MARKS_45S = [2.0, 4.0, 6.0, 9.0, 12.0, 15.0, 18.0, 25.0, 35.0, 45.0]


def base_model_cfg(**overrides):
    cfg = {
        "arch_type": "standard",
        "vocab_size": 256,
        "d_model": 384,
        "n_layer": 6,
        "n_head": 6,
        "n_kv_head": 6,
        "mlp_ratio": 4.0,
        "mlp_act": "gelu",
        "qk_norm": False,
        "rope_theta": 10000.0,
        "tie_embeddings": True,
        "logit_cap": 0.0,
        "use_conv": False,
        "conv_kernel": 4,
        "value_residual": False,
        "x0_residual": False,
        "unet_skips": False,
        "n_prelude": 1,
        "n_loop_layers": 2,
        "n_loops": 3,
        "n_coda": 1,
        "loop_input_inject": True,
        "loop_step_emb": True,
        "dtype": "bfloat16",
    }
    cfg.update(overrides)
    return cfg


def base_train_cfg(**overrides):
    cfg = {
        "seed": 1337,
        "budget_seconds": 45.0,
        "batch_size": 16,
        "grad_accum": 1,
        "use_muon": False,
        "lr_adam": 1e-3,
        "lr_muon": 0.03,
        "beta1": 0.9,
        "beta2": 0.95,
        "muon_momentum": 0.95,
        "ns_steps": 5,
        "weight_decay": 0.05,
        "grad_clip": 1.0,
        "z_loss_coef": 0.0,
        "schedule": "cosine",
        "warmup_frac": 0.05,
        "cooldown_frac": 0.25,
        "min_lr_ratio": 0.05,
        "seq_curriculum": [[0.0, 512, 16]],
        "loop_curriculum": [],
        "use_compile": True,
        "eval_marks": EVAL_MARKS_45S,
    }
    cfg.update(overrides)
    return cfg


def main():
    camp = SIMCampaign()
    baselines = load_baselines()
    state = camp.load_state()
    state["baselines"] = {
        "tinytransformer_orig": {
            "final_val_bpb": baselines["tinytransformer_orig"]["final_val_bpb"],
            "train_seconds": baselines["tinytransformer_orig"]["train_seconds"],
            "tokens_per_sec": baselines["tinytransformer_orig"]["tokens_per_sec"],
            "params": baselines["tinytransformer_orig"]["params"],
        },
        "gpt2_clean": {
            "final_val_bpb": baselines["gpt2_clean"]["final_val_bpb"],
            "train_seconds": baselines["gpt2_clean"]["train_seconds"],
            "tokens_per_sec": baselines["gpt2_clean"]["tokens_per_sec"],
            "params": baselines["gpt2_clean"]["params"],
        },
    }
    camp.save_state(state)

    trials = [
        (
            "T010_mlx_systems_ctrl",
            "systems-throughput",
            "Switch 6L/384d GPT-2 from PyTorch MPS fp32 to compiled MLX bfloat16 with RMSNorm + RoPE + fused SDPA + AdamW(lr=1e-3).",
            "MLX bfloat16 + mx.compile + fused Metal SDPA/RMSNorm/RoPE eliminates MPS fp32 overhead.",
            "Could fail if bf16 underflows gradients or mx.compile JIT overhead dominates short runs.",
            ["baseline_b_gpt2_clean"],
            base_model_cfg(),
            base_train_cfg(),
            "training_harness",
        ),
        (
            "T011_opt_muon_wsd",
            "optimizer-dynamics",
            "Replace AdamW on 2D hidden weights with Newton-Schulz Muon (lr=0.03) + AdamW(3e-3) + WSD schedule + z-loss.",
            "Orthogonalized momentum updates condition hidden weight spectra and accelerate early descent.",
            "Newton-Schulz iterations add per-step compute overhead on M1 Pro; could be slower in wall-clock.",
            ["T010_mlx_systems_ctrl"],
            base_model_cfg(qk_norm=True, logit_cap=30.0),
            base_train_cfg(use_muon=True, lr_adam=3e-3, lr_muon=0.03, weight_decay=0.02, z_loss_coef=1e-4, schedule="wsd"),
            "training_harness",
        ),
        (
            "T012_arch_relu2_vres_unet",
            "architecture-inductive-bias",
            "Switch MLP to ReLU^2 and add Value Residuals + x0 residual mixing + U-Net skip connections.",
            "ReLU^2 is faster and sparser; value/x0/U-Net skips improve gradient flow from step 1.",
            "Extra skip connections may hurt generalization or add activation memory bandwidth overhead.",
            ["T011_opt_muon_wsd"],
            base_model_cfg(mlp_act="relu2", qk_norm=True, logit_cap=30.0, value_residual=True, x0_residual=True, unet_skips=True),
            base_train_cfg(use_muon=True, lr_adam=3e-3, lr_muon=0.03, weight_decay=0.02, z_loss_coef=1e-4, schedule="wsd"),
            "artifact",
        ),
        (
            "T013_arch_causal_conv",
            "architecture-inductive-bias",
            "Add gated strict-causal depthwise Conv1d (k=4) before attention in each block for byte-level n-gram inductive bias.",
            "Local causal conv captures UTF-8 byte n-grams and XML tags in O(T), letting attention focus on long-range structure.",
            "Extra conv gate projection increases FLOPs per step; could reduce tok/s enough to offset BPB gain.",
            ["T012_arch_relu2_vres_unet"],
            base_model_cfg(mlp_act="relu2", qk_norm=True, logit_cap=30.0, value_residual=True, x0_residual=True, unet_skips=True, use_conv=True, conv_kernel=4),
            base_train_cfg(use_muon=True, lr_adam=3e-3, lr_muon=0.03, weight_decay=0.02, z_loss_coef=1e-4, schedule="wsd"),
            "artifact",
        ),
        (
            "T014_looped_plc_2x3",
            "looping-architectures",
            "Looped Recurrent-Depth Transformer: Prelude(1L conv) + Shared Core(2L x 3 loops) + Coda(1L) = 8 effective layers with 4 unique layers.",
            "Weight-shared recurrent core fits hotter in M1 Pro SLC cache, reduces parameter count/MDL, and increases effective depth.",
            "Recurrent unrolling can suffer gradient instability or slower step time than 6L standard.",
            ["T013_arch_causal_conv"],
            base_model_cfg(
                arch_type="looped",
                d_model=384, n_head=6, n_kv_head=6,
                mlp_act="relu2", qk_norm=True, logit_cap=30.0,
                use_conv=True, conv_kernel=4,
                value_residual=True, x0_residual=True,
                n_prelude=1, n_loop_layers=2, n_loops=3, n_coda=1,
                loop_input_inject=True, loop_step_emb=True,
            ),
            base_train_cfg(use_muon=True, lr_adam=3e-3, lr_muon=0.025, weight_decay=0.02, z_loss_coef=1e-4, schedule="wsd"),
            "artifact",
        ),
        (
            "T015_looped_1x6_curr",
            "looping-architectures",
            "Deeply Looped Transformer (1L Prelude conv + 1L Core x 6 loops + 1L Coda = 8 eff layers, 3 unique layers) with progressive loop-depth curriculum (2->4->6).",
            "Progressive loop unrolling trains ultra-fast at R=2 early to learn byte statistics, then deepens compute to R=4,6 without adding parameters.",
            "1-layer shared core may lack capacity compared to 2-layer shared core, or loop transitions may cause loss spikes.",
            ["T014_looped_plc_2x3"],
            base_model_cfg(
                arch_type="looped",
                d_model=384, n_head=6, n_kv_head=6,
                mlp_act="relu2", qk_norm=True, logit_cap=30.0,
                use_conv=True, conv_kernel=4,
                value_residual=True, x0_residual=True,
                n_prelude=1, n_loop_layers=1, n_loops=6, n_coda=1,
                loop_input_inject=True, loop_step_emb=True,
            ),
            base_train_cfg(
                use_muon=True, lr_adam=3e-3, lr_muon=0.025, weight_decay=0.02, z_loss_coef=1e-4, schedule="wsd",
                loop_curriculum=[[0.0, 2], [0.25, 4], [0.55, 6]],
            ),
            "artifact",
        ),
        (
            "T016_curr_seq_ramp",
            "curriculum-scheduling",
            "Add sequence-length curriculum (128@bs=64 -> 256@bs=32 -> 512@bs=16) on top of T004.",
            "Shorter early sequences reduce quadratic attention cost and increase gradient step rate during early byte-ngram learning.",
            "Short context may delay long-range attention learning evaluated at seq_len=512.",
            ["T013_arch_causal_conv"],
            base_model_cfg(mlp_act="relu2", qk_norm=True, logit_cap=30.0, value_residual=True, x0_residual=True, unet_skips=True, use_conv=True, conv_kernel=4),
            base_train_cfg(
                use_muon=True, lr_adam=3e-3, lr_muon=0.03, weight_decay=0.02, z_loss_coef=1e-4, schedule="wsd",
                seq_curriculum=[[0.0, 128, 64], [0.25, 256, 32], [0.55, 512, 16]],
            ),
            "training_harness",
        ),
        (
            "T017_compact_d256_fast",
            "architecture-inductive-bias",
            "Compute-optimal compact width (d_model=256, n_layer=6, n_head=4, bs=32) with T004 mechanisms.",
            "Smaller width cuts matmul/memory traffic by >2x on M1 Pro, enabling 2x more tokens & steps per second in short budgets.",
            "Lower capacity may plateau earlier on enwik8 than d_model=384.",
            ["T013_arch_causal_conv"],
            base_model_cfg(d_model=256, n_layer=6, n_head=4, n_kv_head=4, mlp_act="relu2", qk_norm=True, logit_cap=30.0, value_residual=True, x0_residual=True, unet_skips=True, use_conv=True, conv_kernel=4),
            base_train_cfg(
                batch_size=32, use_muon=True, lr_adam=4e-3, lr_muon=0.035, weight_decay=0.02, z_loss_coef=1e-4, schedule="wsd",
                seq_curriculum=[[0.0, 512, 32]],
            ),
            "artifact",
        ),
    ]

    for args in trials:
        execute_single_trial(camp, *args)

    print("\n=== STAGE 1 COMPLETE ===", flush=True)
    st = camp.load_state()
    print(json.dumps(st, indent=2), flush=True)


if __name__ == "__main__":
    main()
