"""Stage 2: SIM-Guided Evolution (Trials T018-T025) targeting >=10x speedup vs Baseline B."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.evolve_campaign import execute_single_trial
from harness.sim_memory import SIMCampaign

EVAL_MARKS_60S = [1.5, 3.0, 5.0, 7.5, 10.0, 12.5, 15.0, 18.0, 25.0, 35.0, 45.0, 60.0]


def mcfg(**overrides):
    cfg = {
        "arch_type": "standard",
        "vocab_size": 256,
        "d_model": 256,
        "n_layer": 4,
        "n_head": 4,
        "n_kv_head": 4,
        "mlp_ratio": 4.0,
        "mlp_act": "relu2",
        "qk_norm": True,
        "rope_theta": 10000.0,
        "tie_embeddings": False,   # SIM Principle #1: untied zero-init lm_head removes 1/sqrt(d) grad bottleneck!
        "logit_cap": 30.0,
        "use_conv": True,
        "conv_kernel": 4,
        "value_residual": True,
        "x0_residual": True,
        "unet_skips": True,
        "n_prelude": 1,
        "n_loop_layers": 1,
        "n_loops": 4,
        "n_coda": 1,
        "loop_input_inject": True,
        "loop_step_emb": True,
        "dtype": "bfloat16",
    }
    cfg.update(overrides)
    return cfg


def tcfg(**overrides):
    cfg = {
        "seed": 1337,
        "budget_seconds": 60.0,
        "batch_size": 16,
        "grad_accum": 1,
        "use_muon": True,
        "lr_adam": 4e-3,
        "lr_muon": 0.03,
        "beta1": 0.9,
        "beta2": 0.95,
        "muon_momentum": 0.95,
        "ns_steps": 3,             # Faster 3-step Newton-Schulz on M1 Pro
        "weight_decay": 0.02,
        "grad_clip": 1.0,
        "z_loss_coef": 1e-4,
        "schedule": "wsd",
        "warmup_frac": 0.03,
        "cooldown_frac": 0.25,
        "min_lr_ratio": 0.05,
        "seq_curriculum": [[0.0, 128, 16], [0.12, 256, 16], [0.30, 512, 16]],
        "loop_curriculum": [],
        "use_compile": True,
        "eval_marks": EVAL_MARKS_60S,
    }
    cfg.update(overrides)
    return cfg


def main():
    camp = SIMCampaign()

    trials = [
        (
            "T026_untied_6L384_ctrl",
            "architecture-inductive-bias",
            "Controlled fix of T013: untie lm_head (zero-init, +98K params) removing the 1/sqrt(d) logit gradient shrinkage.",
            "Restores 19.6x stronger output-layer gradients from step 0 while keeping exact 8.0000 step-0 BPB.",
            "Untied lm_head could overfit slightly on small datasets, though vocab=256 is tiny.",
            ["T013_arch_causal_conv"],
            mcfg(d_model=384, n_layer=6, n_head=6, n_kv_head=6, tie_embeddings=False),
            tcfg(seq_curriculum=[[0.0, 512, 16]], lr_adam=3e-3, lr_muon=0.025),
            "artifact",
        ),
        (
            "T027_std_d256_4L_muon_curr",
            "crossover-evolution",
            "Compute-optimal 4L/256d Standard + Causal Conv + ReLU^2 + ValueRes + U-Net + untied lm_head + Muon(ns=3) + fast early seq curriculum (128@16->256@16->512@16).",
            "High step rate (~50 steps/s early) + 3.5x M1 Pro throughput + Muon/Conv inductive bias crosses 3.4169 BPB in <10s.",
            "Smaller 3.3M model may plateau worse at 60s than 6L/384d.",
            ["T026_untied_6L384_ctrl", "T016_curr_seq_ramp"],
            mcfg(d_model=256, n_layer=4, n_head=4, n_kv_head=4),
            tcfg(),
            "artifact",
        ),
        (
            "T028_std_d256_4L_fp16",
            "systems-throughput",
            "Same as T019 but using native Apple M1 Pro float16 instead of emulated bfloat16.",
            "Apple M1 Pro has native FP16 ALUs (2x rate vs emulated bf16), increasing throughput if gradients stay finite.",
            "FP16 has smaller dynamic range than bf16 and may overflow/NaN under high LR.",
            ["T027_std_d256_4L_muon_curr"],
            mcfg(d_model=256, n_layer=4, n_head=4, n_kv_head=4, dtype="float16"),
            tcfg(),
            "training_harness",
        ),
        (
            "T029_looped_d256_1x4_curr",
            "looping-architectures",
            "Looped Recurrent-Depth Transformer (d=256, Prelude 1L conv + Shared Core 1L x 4 loops + Coda 1L = 6 eff layers, ~2.6M params) + untied lm_head + Muon(ns=3) + Joint Seq & Loop Curriculum (L=1->2->4).",
            "Combines Stage 1 winner (looped progressive unrolling) with untied lm_head & M1 Pro compute-optimal d=256.",
            "Transitioning active_loops from 1->2->4 mid-training may cause brief validation spikes.",
            ["T015_looped_1x6_curr", "T027_std_d256_4L_muon_curr"],
            mcfg(
                arch_type="looped",
                d_model=256, n_head=4, n_kv_head=4,
                n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
            ),
            tcfg(
                loop_curriculum=[[0.0, 1], [0.15, 2], [0.35, 4]],
            ),
            "artifact",
        ),
        (
            "T030_looped_d256_2x3_curr",
            "looping-architectures",
            "Looped Recurrent-Depth Transformer (d=256, Prelude 1L conv + Shared Core 2L x 3 loops + Coda 1L = 8 eff layers, ~3.4M params) + Joint Seq & Loop Curriculum (L=1->2->3).",
            "2-layer shared recurrent core gives richer attention+MLP composition per loop iteration than 1-layer core.",
            "8 effective layers may be slower per step at L=3 than 6 effective layers.",
            ["T029_looped_d256_1x4_curr"],
            mcfg(
                arch_type="looped",
                d_model=256, n_head=4, n_kv_head=4,
                n_prelude=1, n_loop_layers=2, n_loops=3, n_coda=1,
            ),
            tcfg(
                loop_curriculum=[[0.0, 1], [0.18, 2], [0.40, 3]],
            ),
            "artifact",
        ),
        (
            "T031_looped_d320_1x4_curr",
            "looping-architectures",
            "Wider Looped Transformer (d=320, 5 heads, Prelude 1L conv + Core 1L x 4 + Coda 1L = 6 eff layers, ~4.0M params) + Joint Seq & Loop Curriculum.",
            "Extra width (d=320) improves final 60s enwik8 BPB while looped weight-sharing keeps parameters compact.",
            "d=320 may be slower than d=256 on M1 Pro.",
            ["T029_looped_d256_1x4_curr"],
            mcfg(
                arch_type="looped",
                d_model=320, n_head=5, n_kv_head=5,
                n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
            ),
            tcfg(
                lr_adam=3.5e-3, lr_muon=0.025,
                loop_curriculum=[[0.0, 1], [0.15, 2], [0.35, 4]],
            ),
            "artifact",
        ),
        (
            "T032_std_d192_6L_conv7",
            "architecture-inductive-bias",
            "Deep-narrow 6L/192d Standard (~2.9M params) + wider Causal Depthwise Conv1d (kernel=7) + ReLU^2 + ValueRes + U-Net + Muon(ns=3) + Seq Curriculum.",
            "kernel=7 captures full English words/XML tags directly in local conv; 192d runs very fast on M1 Pro.",
            "Narrow d=192 may bottleneck attention head capacity (head_dim=48).",
            ["T027_std_d256_4L_muon_curr"],
            mcfg(d_model=192, n_layer=6, n_head=4, n_kv_head=4, conv_kernel=7),
            tcfg(lr_adam=5e-3, lr_muon=0.035),
            "artifact",
        ),
        (
            "T033_looped_d256_adamw_conv7",
            "optimizer-dynamics",
            "Ablation of T021: replace Muon with pure tuned AdamW (lr=5e-3, zero NS overhead) + conv_kernel=7 on Looped 1x4.",
            "Eliminates Newton-Schulz overhead to test if pure high-LR AdamW + QK-Norm is faster in wall-clock for compact looped models.",
            "Pure AdamW may converge in more steps/tokens than Muon despite higher tok/s.",
            ["T029_looped_d256_1x4_curr"],
            mcfg(
                arch_type="looped",
                d_model=256, n_head=4, n_kv_head=4, conv_kernel=7,
                n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
            ),
            tcfg(
                use_muon=False, lr_adam=5e-3, weight_decay=0.05,
                loop_curriculum=[[0.0, 1], [0.15, 2], [0.35, 4]],
            ),
            "training_harness",
        ),
    ]

    for args in trials:
        execute_single_trial(camp, *args)

    print("\n=== STAGE 2 COMPLETE ===", flush=True)
    print(json.dumps(camp.load_state(), indent=2), flush=True)


if __name__ == "__main__":
    main()
