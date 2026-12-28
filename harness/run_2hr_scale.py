"""
2-Hour (2 x 3,600s = 1 hour per model) Scaled AutoLoom Harness v3 Verification on enwik8.
Compares scaled-up (~8.5M-13.8M param class) Standard Hybrid vs. Looped Recurrent-Depth
under lossless train-only BPE-4096, WSD 1-sqrt cooldown, Muon momentum warmup, and
async Metal pipelining. All 5 anti-cheat guards enforced; evaluated on sealed enwik8_test.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from candidates.mlx_architectures import ModelConfig
from candidates.run_mlx_trial import TrainConfig
from harness.run_bpe_horizon import run_bpe_trial

LH_DIR = ROOT / "research" / "enwik8-10x-campaign" / "long_horizon_1800s"
OUT_DIR = ROOT / "research" / "enwik8-10x-campaign" / "scale_3600s"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BUDGET_S = 3600.0
EVAL_MARKS = [30.0, 60.0, 120.0, 180.0, 300.0, 600.0, 900.0, 1200.0, 1800.0, 2400.0, 3000.0, 3600.0]


def main():
    gpt2_1800 = json.loads((LH_DIR / "LH01_gpt2_clean_1800s.json").read_text())
    target_val = gpt2_1800["final_val_bpb"]
    gpt2_t = gpt2_1800["train_seconds"]
    gpt2_bytes = gpt2_1800["tokens_seen"]

    runs = [
        (
            "v3_scaled_std_6L384_bpe4096_3600s",
            ModelConfig(
                arch_type="standard", vocab_size=4096, d_model=384, n_layer=6, n_head=6, n_kv_head=6,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=BUDGET_S, batch_size=16,
                use_muon=True, lr_adam=4e-3, lr_muon=0.035, ns_steps=2,
                muon_mom_warmup_steps=300, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.02, cooldown_frac=0.20, min_lr_ratio=0.0,
                swa_cooldown=False, async_pipeline=True,
                seq_curriculum=[[0.0, 128, 16], [0.01, 256, 16], [0.03, 512, 16]],
                use_compile=True, compile_split_opt=False, eval_marks=EVAL_MARKS,
            ),
        ),
        (
            "v3_scaled_looped_d384_1x4_bpe4096_3600s",
            ModelConfig(
                arch_type="looped", vocab_size=4096, d_model=384, n_head=6, n_kv_head=6,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                conv_in_core=True, value_residual=True, x0_residual=True,
                n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
                loop_input_inject=True, loop_step_emb=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=BUDGET_S, batch_size=16,
                use_muon=True, lr_adam=4e-3, lr_muon=0.035, ns_steps=2,
                muon_mom_warmup_steps=300, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.02, cooldown_frac=0.20, min_lr_ratio=0.0,
                swa_cooldown=False, async_pipeline=True,
                seq_curriculum=[[0.0, 128, 16], [0.01, 256, 16], [0.03, 512, 16]],
                use_compile=True, compile_split_opt=True, eval_marks=EVAL_MARKS,
            ),
        ),
    ]

    summary = {"budget_seconds_per_model": BUDGET_S, "models": {}}
    for label, mc, tc in runs:
        out_path = OUT_DIR / f"{label}.json"
        if out_path.exists():
            res = json.loads(out_path.read_text())
            print(f"[{label}] Loaded cached result", flush=True)
        else:
            res = run_bpe_trial(
                mc, tc,
                target_bpb_1800s=target_val,
                baseline_1800s_time=gpt2_t,
                baseline_1800s_bytes=gpt2_bytes,
                confirm_sealed_test=True,
                label=label,
            )
            out_path.write_text(json.dumps(res, indent=2) + "\n")

        summary["models"][label] = {
            "feasible": res["feasible"],
            "params": res["params"],
            "tokens_seen": res["tokens_seen"],
            "raw_bytes_seen_est": res["raw_bytes_seen_est"],
            "raw_bytes_per_sec": res["raw_bytes_per_sec"],
            "val_bpb_3600s": res["final_val_bpb"],
            "sealed_test_bpb_3600s": res["sealed_test_eval"]["bpb"],
            "sealed_test_ci95": res["sealed_test_eval"]["bpb_ci95"],
            "sealed_test_ppl": res["sealed_test_eval"]["perplexity_byte"],
            "speedup_vs_1800s_gpt2_cons": res["speedup_vs_gpt2_1800s_cons"],
            "speedup_vs_1800s_gpt2_incl_tok": res["speedup_vs_gpt2_1800s_incl_tok"],
            "byte_eff_vs_1800s_gpt2": res["byte_efficiency_vs_gpt2_1800s"],
        }
        print(f"[2HR-SCALE] {label} | val={res['final_val_bpb']:.4f} | "
              f"sealed_test={res['sealed_test_eval']['bpb']:.4f} (PPL {res['sealed_test_eval']['perplexity_byte']:.2f}) | "
              f"raw_B={res['raw_bytes_seen_est']:,}", flush=True)

    (OUT_DIR / "scale_3600s_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== 2-HOUR SCALING SUITE COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
