"""
Stage 7: Harness v2.3 Evolution (H16-H20, 180s each) to break <= 1.6739 BPB in 180s
(>= 10.0x faster than 30-min 10.94M Clean GPT-2!).
  - H16: noclip (Muon spectral norm suffices!) + lr_muon=0.05 + lr_adam=6e-3 + tail-5% SWA
  - H17: Dilated multi-scale causal depthwise conv (d=[1,2,4,8], k=4 -> 46-byte receptive field, 0 extra FLOPs!)
  - H18: Multi-Token Prediction (MTP-2, weight=0.25, training-only auxiliary head)
  - H19: Crossover (H16 + H17 dilated conv + H18 MTP-2 + fused QKV)
  - H20: SwiGLU + dilated conv + fused QKV + noclip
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
OUT_DIR = ROOT / "research" / "enwik8-10x-campaign" / "stage7_harness_v23"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    gpt2_1800 = json.loads((LH_DIR / "LH01_gpt2_clean_1800s.json").read_text())
    target_val = gpt2_1800["final_val_bpb"]
    gpt2_t = gpt2_1800["train_seconds"]
    gpt2_tok = gpt2_1800["tokens_seen"]
    eval_marks = [30.0, 60.0, 90.0, 120.0, 150.0, 180.0]

    def base_m(**kw):
        d = dict(
            arch_type="standard", d_model=256, n_layer=4, n_head=4, n_kv_head=4,
            mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
            tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
            value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
        )
        d.update(kw)
        return ModelConfig(**d)

    def base_t(**kw):
        d = dict(
            seed=1337, budget_seconds=180.0, batch_size=16,
            use_muon=True, lr_adam=6e-3, lr_muon=0.05, ns_steps=2,
            muon_mom_warmup_steps=200, weight_decay=0.02, grad_clip=0.0, z_loss_coef=1e-4,
            schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.35, min_lr_ratio=0.0,
            swa_cooldown=True, swa_every=4, swa_start_frac=0.95, async_pipeline=True,
            seq_curriculum=[[0.0, 128, 16], [0.04, 256, 16], [0.10, 512, 16]],
            use_compile=True, compile_split_opt=False, eval_marks=eval_marks,
        )
        d.update(kw)
        return TrainConfig(**d)

    trials = [
        ("H16_std_4L256_noclip_tailSWA", base_m(), base_t()),
        ("H17_std_4L256_dilated_conv", base_m(conv_dilated=True), base_t()),
        ("H18_std_4L256_mtp2_aux", base_m(mtp_head=True), base_t(mtp_weight=0.25)),
        ("H19_std_4L256_fusedqkv_dilated_mtp2", base_m(fused_qkv=True, conv_dilated=True, mtp_head=True), base_t(mtp_weight=0.25)),
        ("H20_std_4L256_swiglu_dilated_fusedqkv", base_m(mlp_act="swiglu", fused_qkv=True, conv_dilated=True), base_t()),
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
        print(f"[STAGE7] {label} | val_bpb={res['final_val_bpb']:.4f} (target {target_val:.4f}) | "
              f"10x_BEAT={beat_10x} | tok/s={res['tokens_per_sec']:,.0f}", flush=True)

    (OUT_DIR / "stage7_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== STAGE 7 COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
