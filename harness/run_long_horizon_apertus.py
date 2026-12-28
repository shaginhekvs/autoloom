"""
Long-Horizon (1,800s = 30-minute per run) Apertus-Style Pretraining Verification Suite.
Compares 4 models serially on Apple M1 Pro (~2.1 hours total, well within the 3-day budget),
reaching ~40M-55M tokens (Chinchilla / D/N ~ 16x-20x regime for 2.5M-3.3M models):
  1. LH01_gpt2_clean_1800s:     Clean GPT-2 Baseline (10.94M, PyTorch MPS fp32, cosine)
  2. LH02_apertus_dense_1800s:  Apertus-Style Dense (2.89M, MLX bf16, GQA 8:2, RoPE 500k, xIELU, AdEMAMix, WSD)
  3. LH03_std_hybrid_1800s:     AutoLoom Standard Hybrid (3.29M, 4L/256d, Conv+ReLU2+Muon+WSD+SeqCurr)
  4. LH04_looped_plc_1800s:     AutoLoom Looped Recurrent-Depth (2.50M, 1+1x4+1=6 eff L, Muon+WSD+SeqCurr)
All 4 runs enforce step-0 random-init check, pre/post causality check, and evaluate on
sealed enwik8_test.bin (1,024 windows = 524,288 bytes) with 95% bootstrap CIs.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines.run_gpt2_clean_baseline import CleanGPT2
from candidates.mlx_architectures import ModelConfig
from candidates.run_mlx_trial import TrainConfig, compute_crossing_time, run_trial
from evaluator.eval_frozen import (
    CONFIRM_NUM_WINDOWS,
    DEFAULT_EVAL_SEQ_LEN,
    DEV_NUM_WINDOWS,
    evaluate_logits_fn,
    load_verified_split,
    verify_causality,
    verify_random_init_bpb,
)

OUT_DIR = ROOT / "research" / "enwik8-10x-campaign" / "long_horizon_1800s"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BUDGET_S = 1800.0
EVAL_MARKS = [10.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0, 150.0, 180.0, 240.0, 300.0, 450.0, 600.0, 900.0, 1200.0, 1500.0, 1800.0]


def run_gpt2_1800s(seed: int = 1337) -> dict:
    out_path = OUT_DIR / "LH01_gpt2_clean_1800s.json"
    if out_path.exists():
        print("[LH01] Loaded cached LH01_gpt2_clean_1800s.json", flush=True)
        return json.loads(out_path.read_text())

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    train_data = load_verified_split("train")
    seq_len = DEFAULT_EVAL_SEQ_LEN
    batch_size = 16

    model = CleanGPT2(vocab_size=256, d_model=384, n_layer=6, n_head=6, max_len=seq_len).to(device)
    params = sum(p.numel() for p in model.parameters())
    base_lr, min_lr = 3e-4, 3e-5
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.1)

    def logits_fn(x_np: np.ndarray) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            return model(torch.from_numpy(x_np.astype(np.int64)).to(device)).float().cpu().numpy()

    init_eval = evaluate_logits_fn(logits_fn, split="val", seq_len=seq_len, num_windows=DEV_NUM_WINDOWS)
    guard_init = verify_random_init_bpb(init_eval["bpb"])
    guard_causal_pre = verify_causality(logits_fn, seq_len=seq_len, tol=1e-4)
    print(f"[LH01_gpt2_1800s] params={params:,} step0_bpb={init_eval['bpb']:.4f} "
          f"init_ok={guard_init['passed']} causal_ok={guard_causal_pre['passed']}", flush=True)
    assert guard_init["passed"] and guard_causal_pre["passed"]

    rng = np.random.default_rng(seed)
    max_start = len(train_data) - seq_len - 1
    offsets = np.arange(seq_len + 1)[None, :]
    curve = [{"train_seconds": 0.0, "step": 0, "tokens_seen": 0, "val_bpb": init_eval["bpb"]}]
    next_mark_idx = 0
    train_elapsed, step, tokens_seen = 0.0, 0, 0

    while train_elapsed < BUDGET_S:
        model.train()
        frac = min(1.0, train_elapsed / BUDGET_S)
        if frac < 0.03:
            lr = base_lr * max(0.01, frac / 0.03)
        else:
            p = (frac - 0.03) / 0.97
            lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * p))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        t0 = time.perf_counter()
        starts = rng.integers(0, max_start, size=batch_size)[:, None]
        b = train_data[starts + offsets]
        x = torch.from_numpy(b[:, :-1].astype(np.int64)).to(device)
        y = torch.from_numpy(b[:, 1:].astype(np.int64)).to(device)
        loss = F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if device.type == "mps":
            torch.mps.synchronize()
        train_elapsed += time.perf_counter() - t0
        step += 1
        tokens_seen += batch_size * seq_len

        if next_mark_idx < len(EVAL_MARKS) and train_elapsed >= EVAL_MARKS[next_mark_idx]:
            ev = evaluate_logits_fn(logits_fn, split="val", seq_len=seq_len, num_windows=DEV_NUM_WINDOWS)
            curve.append({
                "train_seconds": round(train_elapsed, 3),
                "step": step,
                "tokens_seen": tokens_seen,
                "val_bpb": ev["bpb"],
                "val_bpb_ci95": ev["bpb_ci95"],
            })
            print(f"[LH01_gpt2_1800s] t={train_elapsed:6.1f}s step={step:5d} tok={tokens_seen:10,d} "
                  f"val_bpb={ev['bpb']:.4f} tok/s={tokens_seen/train_elapsed:,.0f}", flush=True)
            while next_mark_idx < len(EVAL_MARKS) and train_elapsed >= EVAL_MARKS[next_mark_idx]:
                next_mark_idx += 1

    final_val = evaluate_logits_fn(logits_fn, split="val", seq_len=seq_len, num_windows=CONFIRM_NUM_WINDOWS)
    guard_causal_post = verify_causality(logits_fn, seq_len=seq_len, tol=1e-4)
    sealed_test = evaluate_logits_fn(
        logits_fn, split="test", seq_len=seq_len, num_windows=CONFIRM_NUM_WINDOWS, allow_sealed_test=True
    )
    res = {
        "label": "LH01_gpt2_clean_1800s",
        "feasible": guard_init["passed"] and guard_causal_pre["passed"] and guard_causal_post["passed"] and final_val["finite"],
        "backend": f"pytorch-{torch.__version__}-{device}",
        "seed": seed,
        "params": params,
        "train_seconds": round(train_elapsed, 3),
        "steps": step,
        "tokens_seen": tokens_seen,
        "tokens_per_param": round(tokens_seen / params, 2),
        "tokens_per_sec": round(tokens_seen / max(train_elapsed, 1e-6), 1),
        "guards": {"random_init": guard_init, "causality_pre": guard_causal_pre, "causality_post": guard_causal_post},
        "final_val_bpb": final_val["bpb"],
        "final_val_bpb_ci95": final_val["bpb_ci95"],
        "sealed_test_eval": sealed_test,
        "evaluator_sha256": final_val["evaluator_sha256"],
        "curve": curve,
    }
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"[LH01_gpt2_1800s] DONE val_bpb={final_val['bpb']:.4f} sealed_test={sealed_test['bpb']:.4f} "
          f"tok={tokens_seen:,} (D/N={tokens_seen/params:.1f}x)", flush=True)
    return res


def main():
    gpt2_res = run_gpt2_1800s(seed=1337)
    target_1800s = gpt2_res["final_val_bpb"]
    gpt2_t = gpt2_res["train_seconds"]
    gpt2_tok = gpt2_res["tokens_seen"]

    runs = [
        (
            "LH02_apertus_dense_1800s",
            ModelConfig(
                arch_type="standard", d_model=256, n_layer=4, n_head=8, n_kv_head=2,
                mlp_ratio=4.0, mlp_act="xielu", qk_norm=True, rope_theta=500000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=False,
                value_residual=False, x0_residual=False, unet_skips=False, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=BUDGET_S, batch_size=16,
                use_muon=False, use_ademamix=True, lr_adam=5e-4,
                weight_decay=0.05, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd", warmup_frac=0.03, cooldown_frac=0.20, min_lr_ratio=0.05,
                seq_curriculum=[[0.0, 512, 16]],
                use_compile=True, compile_split_opt=False, eval_marks=EVAL_MARKS,
            ),
        ),
        (
            "LH03_std_hybrid_1800s",
            ModelConfig(
                arch_type="standard", d_model=256, n_layer=4, n_head=4, n_kv_head=4,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=BUDGET_S, batch_size=16,
                use_muon=True, use_ademamix=False, lr_adam=4e-3, lr_muon=0.035, ns_steps=3,
                weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd", warmup_frac=0.02, cooldown_frac=0.20, min_lr_ratio=0.05,
                seq_curriculum=[[0.0, 128, 16], [0.02, 256, 16], [0.05, 512, 16]],
                use_compile=True, compile_split_opt=False, eval_marks=EVAL_MARKS,
            ),
        ),
        (
            "LH04_looped_plc_1800s",
            ModelConfig(
                arch_type="looped", d_model=256, n_head=4, n_kv_head=4,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                conv_in_core=True, value_residual=True, x0_residual=True,
                n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
                loop_input_inject=True, loop_step_emb=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=BUDGET_S, batch_size=16,
                use_muon=True, use_ademamix=False, lr_adam=4e-3, lr_muon=0.035, ns_steps=3,
                weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd", warmup_frac=0.02, cooldown_frac=0.20, min_lr_ratio=0.05,
                seq_curriculum=[[0.0, 128, 16], [0.02, 256, 16], [0.05, 512, 16]],
                use_compile=True, compile_split_opt=True, eval_marks=EVAL_MARKS,
            ),
        ),
    ]

    all_res = {"LH01_gpt2_clean_1800s": gpt2_res}
    for label, m_cfg, t_cfg in runs:
        out_path = OUT_DIR / f"{label}.json"
        if out_path.exists():
            print(f"[{label}] Loaded cached {out_path.name}", flush=True)
            all_res[label] = json.loads(out_path.read_text())
            continue
        res = run_trial(
            model_cfg=m_cfg,
            train_cfg=t_cfg,
            target_bpb_gpt2=target_1800s,
            baseline_gpt2_time=gpt2_t,
            confirm_sealed_test=True,
            label=label,
        )
        res["tokens_per_param"] = round(res["tokens_seen"] / res["params"], 2)
        if res.get("tokens_to_gpt2_bpb"):
            res["token_efficiency_vs_gpt2_1800s"] = round(gpt2_tok / res["tokens_to_gpt2_bpb"], 2)
        out_path.write_text(json.dumps(res, indent=2) + "\n")
        all_res[label] = res
        print(f"[{label}] DONE val_bpb={res['final_val_bpb']:.4f} "
              f"sealed_test={res['sealed_test_eval']['bpb']:.4f} "
              f"speedup_vs_gpt2_1800s={res.get('speedup_vs_gpt2')}x "
              f"(interp={res.get('speedup_vs_gpt2_interp')}x) "
              f"D/N={res['tokens_per_param']}x", flush=True)

    # Also compute crossing times vs Apertus-style dense baseline
    apertus_bpb = all_res["LH02_apertus_dense_1800s"]["final_val_bpb"]
    apertus_t = all_res["LH02_apertus_dense_1800s"]["train_seconds"]
    apertus_tok = all_res["LH02_apertus_dense_1800s"]["tokens_seen"]
    summary = {"budget_seconds": BUDGET_S, "models": {}}
    for k, r in all_res.items():
        t_ap_c, t_ap_i, tok_ap = compute_crossing_time(r["curve"], apertus_bpb)
        summary["models"][k] = {
            "params": r["params"],
            "feasible": r["feasible"],
            "tokens_seen": r["tokens_seen"],
            "tokens_per_param": r["tokens_per_param"],
            "tokens_per_sec": r["tokens_per_sec"],
            "val_bpb_1800s": r["final_val_bpb"],
            "sealed_test_bpb_1800s": r["sealed_test_eval"]["bpb"],
            "sealed_test_ci95": r["sealed_test_eval"]["bpb_ci95"],
            "sealed_test_ppl": r["sealed_test_eval"]["perplexity"],
            "time_to_gpt2_1800s_s": r.get("time_to_gpt2_bpb_s"),
            "speedup_vs_gpt2_1800s_cons": r.get("speedup_vs_gpt2"),
            "speedup_vs_gpt2_1800s_interp": r.get("speedup_vs_gpt2_interp"),
            "token_eff_vs_gpt2_1800s": r.get("token_efficiency_vs_gpt2_1800s"),
            "time_to_apertus_1800s_s": t_ap_c,
            "speedup_vs_apertus_1800s_cons": round(apertus_t / t_ap_c, 2) if t_ap_c else None,
            "token_eff_vs_apertus_1800s": round(apertus_tok / tok_ap, 2) if tok_ap else None,
        }
    (OUT_DIR / "long_horizon_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== LONG-HORIZON 1800s SUITE COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
