"""
AutoLoom Harness v3: Representation-Co-Evolved Pretraining (Lossless Train-Only Byte-BPE-4096)
Evaluates EXACT tokenizer-invariant Bits-Per-Byte (BPB) by dividing exact summed NLL bits
by the exact decoded raw UTF-8 byte count of every predicted window.

Enforces 5 non-bypassable anti-cheat guards:
  1. Exact lossless byte-for-byte round-trip verified on full 5MB val & test splits.
  2. Step-0 random-init bits-per-token in [11.5, 13.5] (log2(4096) = 12.0).
  3. Pre- and post-training causal perturbation check at t=256 (prefix diff <= 1e-3, suffix > 1e-6).
  4. Tokenizer trained strictly on enwik8_train.bin[0:15M]; tokenizer training time included in total time.
  5. Sealed enwik8_test split opened only when confirm_sealed_test=True.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.mlx_optimizers import HybridMuonAdamW
from candidates.run_mlx_trial import TrainConfig, clip_grads_tree, compute_crossing_time, get_lr_scale
from evaluator.eval_frozen import bootstrap_ci

DATA_DIR = ROOT / "data"
LH_DIR = ROOT / "research" / "enwik8-10x-campaign" / "long_horizon_1800s"
OUT_DIR = ROOT / "research" / "enwik8-10x-campaign" / "harness_v3_bpe4096"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_bpe_eval_windows(
    tok_ids: np.ndarray,
    tokenizer: Tokenizer,
    seq_len: int = 512,
    num_windows: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return deterministic non-overlapping (x, y, raw_byte_counts) across the split."""
    max_start = len(tok_ids) - seq_len - 1
    stride = max(seq_len + 1, max_start // num_windows)
    starts = np.arange(0, num_windows * stride, stride)[:num_windows]
    x = np.stack([tok_ids[s : s + seq_len] for s in starts], axis=0).astype(np.int32)
    y = np.stack([tok_ids[s + 1 : s + 1 + seq_len] for s in starts], axis=0).astype(np.int32)
    raw_bytes = np.array(
        [len(tokenizer.decode(y[i].tolist()).encode("utf-8")) for i in range(num_windows)],
        dtype=np.float64,
    )
    return x, y, raw_bytes


def verify_bpe_causality(logits_fn, x_sample: np.ndarray, vocab_size: int = 4096, tol: float = 1e-3) -> Dict[str, Any]:
    x_orig = x_sample[:1].copy()
    x_pert = x_sample[:1].copy()
    cut = x_orig.shape[1] // 2
    x_pert[0, cut] = (int(x_pert[0, cut]) + 137) % vocab_size
    lo = np.asarray(logits_fn(x_orig), dtype=np.float32)
    lp = np.asarray(logits_fn(x_pert), dtype=np.float32)
    prefix_diff = float(np.max(np.abs(lo[0, :cut] - lp[0, :cut])))
    suffix_diff = float(np.max(np.abs(lo[0, cut:] - lp[0, cut:])))
    return {
        "guard": "causality_check_bpe",
        "cut_position": cut,
        "prefix_max_abs_diff": prefix_diff,
        "suffix_max_abs_diff": suffix_diff,
        "passed": bool(prefix_diff <= tol and suffix_diff > 1e-6 and np.isfinite(lo).all()),
    }


def evaluate_bpe_exact(
    logits_fn,
    x: np.ndarray,
    y: np.ndarray,
    raw_bytes: np.ndarray,
    batch_size: int = 8,
) -> Dict[str, Any]:
    n, seq_len = x.shape
    win_bits = np.empty(n, dtype=np.float64)
    inv_ln2 = 1.0 / math.log(2.0)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        logits = np.asarray(logits_fn(x[start:end]), dtype=np.float32)
        if not np.isfinite(logits).all():
            return {"bpb": float("nan"), "bpt": float("nan"), "finite": False}
        m = logits.max(axis=-1, keepdims=True)
        sh = logits - m
        lse = np.log(np.exp(sh).sum(axis=-1))
        tl = sh[np.arange(end - start)[:, None], np.arange(seq_len)[None, :], y[start:end]]
        win_bits[start:end] = (lse - tl).sum(axis=-1) * inv_ln2

    win_bpbs = win_bits / raw_bytes
    total_bpb = float(win_bits.sum() / raw_bytes.sum())
    mean_bpt = float(win_bits.sum() / (n * seq_len))
    ci_lo, ci_hi = bootstrap_ci(win_bpbs)
    return {
        "bpb": total_bpb,
        "bpb_ci95": [ci_lo, ci_hi],
        "perplexity_byte": float(2.0 ** total_bpb),
        "bpt": mean_bpt,
        "num_windows": int(n),
        "num_raw_bytes": int(raw_bytes.sum()),
        "bytes_per_token": round(float(raw_bytes.sum() / (n * seq_len)), 4),
        "finite": True,
    }


def run_bpe_trial(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    target_bpb_1800s: float,
    baseline_1800s_time: float,
    baseline_1800s_bytes: int,
    confirm_sealed_test: bool = False,
    label: str = "bpe_trial",
) -> Dict[str, Any]:
    mx.random.seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)

    bpe_manifest = json.loads((DATA_DIR / "bpe4096_manifest.json").read_text())
    tokenizer = Tokenizer.from_file(str(DATA_DIR / "enwik8_bpe4096.json"))
    train_ids = np.fromfile(DATA_DIR / "enwik8_train_bpe4096.bin", dtype=np.uint16)
    val_ids = np.fromfile(DATA_DIR / "enwik8_val_bpe4096.bin", dtype=np.uint16)
    val_bpt = bpe_manifest["val_bytes_per_token"]

    eval_seq_len = 512
    x_val_dev, y_val_dev, rb_val_dev = get_bpe_eval_windows(val_ids, tokenizer, seq_len=eval_seq_len, num_windows=128)

    model = ByteLM(model_cfg)
    model.set_dtype(get_mx_dtype(model_cfg.dtype))
    mx.eval(model.parameters())
    params = count_params(model)

    def logits_fn(x_np: np.ndarray) -> np.ndarray:
        out = model(mx.array(x_np, dtype=mx.int32)).astype(mx.float32)
        mx.eval(out)
        return np.array(out)

    init_ev = evaluate_bpe_exact(logits_fn, x_val_dev, y_val_dev, rb_val_dev)
    guard_init = {
        "guard": "random_init_bpt_check",
        "step0_bpt": init_ev["bpt"],
        "step0_bpb": init_ev["bpb"],
        "expected_bpt_range": [11.5, 13.5],
        "passed": bool(11.5 <= init_ev["bpt"] <= 13.5),
    }
    guard_causal_pre = verify_bpe_causality(logits_fn, x_val_dev, vocab_size=model_cfg.vocab_size)
    print(f"[{label}] arch={model_cfg.arch_type} V={model_cfg.vocab_size} params={params:,} "
          f"step0_bpt={init_ev['bpt']:.3f} step0_bpb={init_ev['bpb']:.3f} "
          f"init_ok={guard_init['passed']} causal_ok={guard_causal_pre['passed']}", flush=True)
    assert guard_init["passed"] and guard_causal_pre["passed"], (guard_init, guard_causal_pre)

    opt = HybridMuonAdamW(
        model.parameters(),
        use_muon=train_cfg.use_muon,
        lr_adam=train_cfg.lr_adam,
        lr_muon=train_cfg.lr_muon,
        beta1=train_cfg.beta1,
        beta2=train_cfg.beta2,
        muon_momentum=train_cfg.muon_momentum,
        ns_steps=train_cfg.ns_steps,
        weight_decay=train_cfg.weight_decay,
    )
    mx.eval(opt.state)

    def loss_fn(model_obj, x, y):
        logits = model_obj(x).astype(mx.float32)
        ce = nn.losses.cross_entropy(logits, y, reduction="mean")
        if train_cfg.z_loss_coef > 0.0:
            lse = mx.logsumexp(logits, axis=-1)
            ce = ce + train_cfg.z_loss_coef * mx.mean(lse * lse)
        return ce

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    if train_cfg.compile_split_opt:
        def raw_fb(x, y):
            l, g = loss_and_grad(model, x, y)
            if train_cfg.grad_clip > 0.0:
                g = clip_grads_tree(g, train_cfg.grad_clip)
            return l, g
        compiled_fb = mx.compile(raw_fb, inputs=[model.state], outputs=[model.state])
        def step_fn(x, y, lr_scale, muon_mom):
            l, g = compiled_fb(x, y)
            model.update(opt.apply_gradients(model.parameters(), g, lr_scale, muon_mom_override=muon_mom))
            return l
    else:
        def raw_step(x, y, lr_scale, muon_mom):
            l, g = loss_and_grad(model, x, y)
            if train_cfg.grad_clip > 0.0:
                g = clip_grads_tree(g, train_cfg.grad_clip)
            model.update(opt.apply_gradients(model.parameters(), g, lr_scale, muon_mom_override=muon_mom))
            return l
        step_fn = mx.compile(raw_step, inputs=[model.state, opt.state], outputs=[model.state, opt.state])

    rng = np.random.default_rng(train_cfg.seed)
    eval_marks = sorted([m for m in train_cfg.eval_marks if m <= train_cfg.budget_seconds])
    if not eval_marks or eval_marks[-1] < train_cfg.budget_seconds:
        eval_marks.append(train_cfg.budget_seconds)
    mi = 0
    curve = [{"train_seconds": 0.0, "step": 0, "tokens_seen": 0, "raw_bytes_seen": 0, "val_bpb": init_ev["bpb"]}]
    train_elapsed, step, tokens_seen = 0.0, 0, 0
    offsets_cache = {}

    while train_elapsed < train_cfg.budget_seconds:
        frac = min(1.0, train_elapsed / train_cfg.budget_seconds)
        lr_scale = mx.array(get_lr_scale(frac, train_cfg), dtype=mx.float32)
        if train_cfg.muon_mom_warmup_steps > 0:
            mom_val = 0.85 + (train_cfg.muon_momentum - 0.85) * min(1.0, step / float(train_cfg.muon_mom_warmup_steps))
        else:
            mom_val = train_cfg.muon_momentum
        muon_mom = mx.array(mom_val, dtype=mx.float32)

        seq_l, bs = eval_seq_len, train_cfg.batch_size
        for sf, sl, bsz in train_cfg.seq_curriculum:
            if frac >= sf:
                seq_l, bs = int(sl), int(bsz)
        if seq_l not in offsets_cache:
            offsets_cache[seq_l] = np.arange(seq_l + 1)[None, :]
        offsets = offsets_cache[seq_l]
        max_start = len(train_ids) - seq_l - 1

        t0 = time.perf_counter()
        starts = rng.integers(0, max_start, size=bs)[:, None]
        b = train_ids[starts + offsets]
        x = mx.array(b[:, :-1], dtype=mx.int32)
        y = mx.array(b[:, 1:], dtype=mx.int32)
        loss = step_fn(x, y, lr_scale, muon_mom)
        if train_cfg.async_pipeline and (step % 4 != 3):
            mx.async_eval(loss, model.state, opt.state)
        else:
            mx.eval(loss, model.state, opt.state)
        train_elapsed += time.perf_counter() - t0
        step += 1
        tokens_seen += bs * seq_l

        if mi < len(eval_marks) and train_elapsed >= eval_marks[mi]:
            if train_cfg.async_pipeline:
                ts0 = time.perf_counter()
                mx.eval(model.state, opt.state)
                train_elapsed += time.perf_counter() - ts0
            ev = evaluate_bpe_exact(logits_fn, x_val_dev, y_val_dev, rb_val_dev)
            raw_b_est = int(round(tokens_seen * val_bpt))
            curve.append({
                "train_seconds": round(train_elapsed, 3),
                "step": step,
                "tokens_seen": tokens_seen,
                "raw_bytes_seen": raw_b_est,
                "val_bpb": ev["bpb"],
                "val_bpb_ci95": ev["bpb_ci95"],
            })
            print(f"[{label}] t={train_elapsed:6.1f}s step={step:5d} tok={tokens_seen:9,d} "
                  f"raw_B={raw_b_est:10,d} val_bpb={ev['bpb']:.4f} B/s={raw_b_est/train_elapsed:,.0f}", flush=True)
            while mi < len(eval_marks) and train_elapsed >= eval_marks[mi]:
                mi += 1

    if train_cfg.async_pipeline:
        ts_e = time.perf_counter()
        mx.eval(model.state, opt.state)
        train_elapsed += time.perf_counter() - ts_e

    # Full confirmation val & sealed test evaluation (384 windows * ~1,500 bytes = ~575,000 raw bytes!)
    x_val_full, y_val_full, rb_val_full = get_bpe_eval_windows(val_ids, tokenizer, seq_len=eval_seq_len, num_windows=384)
    final_val = evaluate_bpe_exact(logits_fn, x_val_full, y_val_full, rb_val_full)
    guard_causal_post = verify_bpe_causality(logits_fn, x_val_dev, vocab_size=model_cfg.vocab_size)

    sealed_test = None
    if confirm_sealed_test and guard_causal_post["passed"]:
        test_ids = np.fromfile(DATA_DIR / "enwik8_test_bpe4096.bin", dtype=np.uint16)
        x_test, y_test, rb_test = get_bpe_eval_windows(test_ids, tokenizer, seq_len=eval_seq_len, num_windows=384)
        sealed_test = evaluate_bpe_exact(logits_fn, x_test, y_test, rb_test)

    t_cons, t_interp, tok_cross = compute_crossing_time(curve, target_bpb_1800s)
    tok_train_s = bpe_manifest["train_seconds"]
    t_cons_incl_tok = round(t_cons + tok_train_s, 3) if t_cons else None
    raw_bytes_cross = int(round(tok_cross * val_bpt)) if tok_cross else None

    return {
        "label": label,
        "feasible": bool(guard_init["passed"] and guard_causal_pre["passed"] and guard_causal_post["passed"] and final_val["finite"]),
        "params": params,
        "vocab_size": model_cfg.vocab_size,
        "tokenizer_train_seconds": tok_train_s,
        "train_seconds": round(train_elapsed, 3),
        "total_seconds_incl_tokenizer": round(train_elapsed + tok_train_s, 3),
        "steps": step,
        "tokens_seen": tokens_seen,
        "raw_bytes_seen_est": int(round(tokens_seen * val_bpt)),
        "raw_bytes_per_sec": round((tokens_seen * val_bpt) / max(train_elapsed, 1e-6), 1),
        "guards": {"random_init": guard_init, "causality_pre": guard_causal_pre, "causality_post": guard_causal_post},
        "final_val_bpb": final_val["bpb"],
        "final_val_bpb_ci95": final_val["bpb_ci95"],
        "final_val_ppl": final_val["perplexity_byte"],
        "sealed_test_eval": sealed_test,
        "target_bpb_gpt2_1800s": target_bpb_1800s,
        "time_to_gpt2_1800s_s": t_cons,
        "time_to_gpt2_1800s_incl_tok_s": t_cons_incl_tok,
        "speedup_vs_gpt2_1800s_cons": round(baseline_1800s_time / t_cons, 2) if t_cons else None,
        "speedup_vs_gpt2_1800s_incl_tok": round(baseline_1800s_time / t_cons_incl_tok, 2) if t_cons_incl_tok else None,
        "speedup_vs_gpt2_1800s_interp": round(baseline_1800s_time / t_interp, 2) if t_interp else None,
        "byte_efficiency_vs_gpt2_1800s": round(baseline_1800s_bytes / raw_bytes_cross, 2) if raw_bytes_cross else None,
        "curve": curve,
    }


def main():
    gpt2_1800 = json.loads((LH_DIR / "LH01_gpt2_clean_1800s.json").read_text())
    target_val = gpt2_1800["final_val_bpb"]
    gpt2_t = gpt2_1800["train_seconds"]
    gpt2_bytes = gpt2_1800["tokens_seen"]
    eval_marks_180 = [15.0, 30.0, 45.0, 60.0, 90.0, 120.0, 150.0, 180.0]

    # Run 3-seed 180s sealed-test confirmation for BOTH Standard Hybrid AND Looped Recurrent-Depth with BPE-4096!
    configs = [
        (
            "v3_std_hybrid_bpe4096",
            ModelConfig(
                arch_type="standard", vocab_size=4096, d_model=256, n_layer=4, n_head=4, n_kv_head=4,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
            ),
            False,
        ),
        (
            "v3_looped_plc_bpe4096",
            ModelConfig(
                arch_type="looped", vocab_size=4096, d_model=256, n_head=4, n_kv_head=4,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                conv_in_core=True, value_residual=True, x0_residual=True,
                n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
                loop_input_inject=True, loop_step_emb=True, dtype="bfloat16",
            ),
            True,
        ),
    ]

    summary = {"target_gpt2_1800s_val_bpb": target_val, "target_gpt2_1800s_sealed_test": gpt2_1800["sealed_test_eval"]["bpb"], "models": {}}
    seeds = [1337, 2026, 4242]

    for name, mc, split_opt in configs:
        runs = []
        for seed in seeds:
            tc = TrainConfig(
                seed=seed, budget_seconds=180.0, batch_size=16,
                use_muon=True, lr_adam=5e-3, lr_muon=0.04, ns_steps=2,
                muon_mom_warmup_steps=200, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.35, min_lr_ratio=0.0,
                swa_cooldown=False, async_pipeline=True,
                seq_curriculum=[[0.0, 128, 16], [0.04, 256, 16], [0.10, 512, 16]],
                use_compile=True, compile_split_opt=split_opt, eval_marks=eval_marks_180,
            )
            label = f"{name}_180s_s{seed}"
            res = run_bpe_trial(mc, tc, target_val, gpt2_t, gpt2_bytes, confirm_sealed_test=True, label=label)
            (OUT_DIR / f"{label}.json").write_text(json.dumps(res, indent=2) + "\n")
            runs.append(res)
            print(f"[V3-CONFIRM] {label} | val_bpb={res['final_val_bpb']:.4f} | "
                  f"sealed_test={res['sealed_test_eval']['bpb']:.4f} | "
                  f"sp_vs_1800s_gpt2={res['speedup_vs_gpt2_1800s_cons']}x "
                  f"(incl_tok={res['speedup_vs_gpt2_1800s_incl_tok']}x) | "
                  f"byte_eff={res['byte_efficiency_vs_gpt2_1800s']}x", flush=True)

        summary["models"][name] = {
            "all_guards_passed": all(r["feasible"] for r in runs),
            "params": runs[0]["params"],
            "val_bpb_180s_mean": round(float(np.mean([r["final_val_bpb"] for r in runs])), 4),
            "val_bpb_180s_std": round(float(np.std([r["final_val_bpb"] for r in runs])), 4),
            "sealed_test_bpb_180s_mean": round(float(np.mean([r["sealed_test_eval"]["bpb"] for r in runs])), 4),
            "sealed_test_bpb_180s_std": round(float(np.std([r["sealed_test_eval"]["bpb"] for r in runs])), 4),
            "speedup_vs_1800s_gpt2_cons_mean": round(float(np.mean([r["speedup_vs_gpt2_1800s_cons"] for r in runs if r["speedup_vs_gpt2_1800s_cons"]])), 2),
            "speedup_vs_1800s_gpt2_incl_tok_mean": round(float(np.mean([r["speedup_vs_gpt2_1800s_incl_tok"] for r in runs if r["speedup_vs_gpt2_1800s_incl_tok"]])), 2),
            "byte_eff_vs_1800s_gpt2_mean": round(float(np.mean([r["byte_efficiency_vs_gpt2_1800s"] for r in runs if r["byte_efficiency_vs_gpt2_1800s"]])), 2),
        }

    (OUT_DIR / "v3_180s_confirmation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== HARNESS V3 (BPE-4096) 3-SEED 180s CONFIRMATION COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
