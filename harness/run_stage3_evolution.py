"""Stage 3: Deep SIM-Guided Evolution (Trials T034-T041).
Focuses on:
  - Native fused Metal mx.conv1d (gated vs lightweight SiLU)
  - Fixed Looped + Muon compile split (compile_split_opt=True) + conv_in_core=True
  - Progressive loop unrolling ablation (curriculum vs fixed L=4)
  - GQA + batch-size ramp + width scaling (d=256 vs d=320)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.evolve_campaign import execute_single_trial
from harness.sim_memory import SIMCampaign

EVAL_MARKS_60S = [1.0, 2.0, 3.0, 4.0, 5.0, 7.5, 10.0, 12.5, 15.0, 18.0, 25.0, 35.0, 45.0, 60.0]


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
        "tie_embeddings": False,
        "logit_cap": 30.0,
        "use_conv": True,
        "conv_kernel": 4,
        "conv_gated": False,
        "conv_in_core": False,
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
        "lr_muon": 0.035,
        "beta1": 0.9,
        "beta2": 0.95,
        "muon_momentum": 0.95,
        "ns_steps": 3,
        "weight_decay": 0.02,
        "grad_clip": 1.0,
        "z_loss_coef": 1e-4,
        "schedule": "wsd",
        "warmup_frac": 0.03,
        "cooldown_frac": 0.25,
        "min_lr_ratio": 0.05,
        "seq_curriculum": [[0.0, 128, 16], [0.10, 256, 16], [0.25, 512, 16]],
        "loop_curriculum": [],
        "use_compile": True,
        "compile_split_opt": False,
        "eval_marks": EVAL_MARKS_60S,
    }
    cfg.update(overrides)
    return cfg


def main():
    camp = SIMCampaign()

    trials = [
        (
            "T034_std_d256_4L_fusedconv_silu",
            "systems-throughput",
            "Replace Python-loop gated conv in T027 with native fused Metal mx.conv1d + SiLU (no extra dxd gate matmul).",
            "Eliminates 4 dxd gate matmuls and Python slice loops, boosting tok/s and step rate.",
            "Removing the linear gate may slightly reduce per-token expressiveness.",
            ["T027_std_d256_4L_muon_curr"],
            mcfg(conv_gated=False),
            tcfg(),
            "artifact",
        ),
        (
            "T035_std_d256_4L_fusedconv_gated",
            "architecture-inductive-bias",
            "Same fused Metal mx.conv1d as T034 but keeping the linear gate (conv_gated=True) to ablate gate value.",
            "Tests whether gated depthwise conv justifies its extra matmul FLOPs once conv itself is fused in Metal.",
            "Extra gate matmul may slow tok/s more than it improves BPB.",
            ["T034_std_d256_4L_fusedconv_silu"],
            mcfg(conv_gated=True),
            tcfg(),
            "artifact",
        ),
        (
            "T036_std_d256_4L_gqa_bsramp",
            "curriculum-scheduling",
            "Add GQA (8 Q heads, 2 KV heads) + batch-size ramp (128@16 -> 256@24 -> 512@32) + lr_muon=0.04 on top of T034.",
            "GQA reduces KV memory traffic; larger late-stage batch saturates M1 Pro GPU better during 512-seq phase.",
            "Larger batch in final phase reduces optimizer step count; may slow convergence.",
            ["T034_std_d256_4L_fusedconv_silu"],
            mcfg(n_head=8, n_kv_head=2, conv_gated=False),
            tcfg(
                lr_muon=0.04,
                seq_curriculum=[[0.0, 128, 16], [0.10, 256, 24], [0.25, 512, 32]],
            ),
            "training_harness",
        ),
        (
            "T037_std_d320_4L_fusedconv",
            "architecture-inductive-bias",
            "Scale width to d=320 (5 heads, 4L, ~5.1M params) with fused Metal SiLU conv + Muon + seq curriculum.",
            "Higher representational width should push 60s val_bpb well below 2.0 while staying >30x faster than GPT-2.",
            "Wider layers reduce tok/s vs d=256 on M1 Pro.",
            ["T034_std_d256_4L_fusedconv_silu"],
            mcfg(d_model=320, n_head=5, n_kv_head=5, conv_gated=False),
            tcfg(lr_adam=3.5e-3, lr_muon=0.03),
            "artifact",
        ),
        (
            "T038_looped_d256_1x4_splitopt",
            "looping-architectures",
            "FIXED Looped Transformer (d=256, Prelude 1L conv + Shared Core 1L conv x 4 + Coda 1L = 6 eff layers, ~2.4M params) with compile_split_opt=True + conv_in_core=True + Muon + Joint Seq & Loop Curriculum.",
            "Splitting compiled fwd+bwd from Muon fixes the 6.7x looped-Muon compile bottleneck; conv_in_core gives every loop local n-gram refinement.",
            "Weight-shared core may still have slightly slower bwd than 4L unrolled standard.",
            ["T029_looped_d256_1x4_curr", "T034_std_d256_4L_fusedconv_silu"],
            mcfg(
                arch_type="looped",
                d_model=256, n_head=4, n_kv_head=4,
                conv_gated=False, conv_in_core=True,
                n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
            ),
            tcfg(
                compile_split_opt=True,
                loop_curriculum=[[0.0, 1], [0.15, 2], [0.35, 4]],
            ),
            "artifact",
        ),
        (
            "T039_looped_d320_1x4_splitopt",
            "looping-architectures",
            "Wider FIXED Looped Transformer (d=320, 5 heads, Prelude 1L conv + Core 1L conv x 4 + Coda 1L = 6 eff layers, ~3.8M params) with compile_split_opt=True + Muon + Joint Curriculum.",
            "Combines wider d=320 capacity with parameter-efficient 1x4 recurrent depth and fixed fast Muon compilation.",
            "May be slightly slower in early crossing than d=256, testing quality vs speed Pareto frontier.",
            ["T038_looped_d256_1x4_splitopt", "T031_looped_d320_1x4_curr"],
            mcfg(
                arch_type="looped",
                d_model=320, n_head=5, n_kv_head=5,
                conv_gated=False, conv_in_core=True,
                n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
            ),
            tcfg(
                lr_adam=3.5e-3, lr_muon=0.03,
                compile_split_opt=True,
                loop_curriculum=[[0.0, 1], [0.15, 2], [0.35, 4]],
            ),
            "artifact",
        ),
        (
            "T040_looped_d256_2x3_splitopt",
            "looping-architectures",
            "2-Layer Shared Core Looped Transformer (d=256, Prelude 1L conv + Core 2L conv x 3 + Coda 1L = 8 eff layers, ~3.2M params) with compile_split_opt=True + Muon + Joint Curriculum (L=1->2->3).",
            "8 effective layers with only 4 unique layer weights tests deeper recurrent composition on enwik8.",
            "8 effective layers cost 2x FLOPs of 4L standard at L=3.",
            ["T038_looped_d256_1x4_splitopt"],
            mcfg(
                arch_type="looped",
                d_model=256, n_head=4, n_kv_head=4,
                conv_gated=False, conv_in_core=True,
                n_prelude=1, n_loop_layers=2, n_loops=3, n_coda=1,
            ),
            tcfg(
                compile_split_opt=True,
                loop_curriculum=[[0.0, 1], [0.18, 2], [0.40, 3]],
            ),
            "artifact",
        ),
        (
            "T041_looped_d256_1x4_fixedL",
            "looping-architectures",
            "Ablation of T038: fixed L=4 loops from step 0 (NO progressive loop curriculum) to isolate loop curriculum effect.",
            "Directly measures whether progressive loop unrolling (1->2->4) beats fixed L=4 in time-to-target and final BPB.",
            "Fixed L=4 avoids loop-transition distribution shift and re-compile overhead.",
            ["T038_looped_d256_1x4_splitopt"],
            mcfg(
                arch_type="looped",
                d_model=256, n_head=4, n_kv_head=4,
                conv_gated=False, conv_in_core=True,
                n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
            ),
            tcfg(
                compile_split_opt=True,
                loop_curriculum=[],
            ),
            "training_harness",
        ),
    ]

    for args in trials:
        execute_single_trial(camp, *args)

    print("\n=== STAGE 3 COMPLETE ===", flush=True)
    print(json.dumps(camp.load_state(), indent=2), flush=True)


if __name__ == "__main__":
    main()
