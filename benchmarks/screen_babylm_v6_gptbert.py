"""
AutoLoom v6 BabyLM Breakthrough Screen (12 minutes total):
Tests TWO structural hypotheses for breaking the ~64.7% causal BLiMP ceiling on BabyLM-10M:
  A. Removing 4-word local Conv1d shortcut (`use_conv=False`) + SwiGLU (pure attention for
     long-range syntax without 4-word distractor attraction).
  B. GPT-BERT Hybrid Pretraining (Charpentier & Samuel 2024 — BabyLM 2024 #1 Winner):
     Trains a single shared Looped Recurrent-Depth model with 50% Causal LM + 50% Masked LM
     (15% masking) strictly on `BabyLM-community/BabyLM-2026-Strict-Small` (10M words),
     then evaluates BOTH:
       - Strict Causal NLL (`causal=True`, `prefix_max_abs_diff = 0.0`, identical to GPT-2)
       - Standard BabyLM Pseudo-Log-Likelihood (PLL, `causal=False`, identical to LTG-BERT/GPT-BERT)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.bench_babylm_strict_small import (
    OUT_DIR,
    eval_autoloom_blimp,
    eval_hf_babylm_blimp,
    load_blimp_pairs,
)
from benchmarks.evolve_babylm_v5_20pct import prepare_aligned_babylm_v5
from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.mlx_optimizers import HybridMuonAdamW
from candidates.run_mlx_trial import TrainConfig, clip_grads_tree, get_lr_scale
from harness.run_bpe_horizon import verify_bpe_causality


def eval_blimp_pll(model: ByteLM, tok: Tokenizer, blimp: Dict[str, List[Tuple[str, str]]], mask_id: int) -> Dict[str, Any]:
    """Standard BabyLM Pseudo-Log-Likelihood (PLL) for bidirectional/hybrid GPT-BERT models."""
    model.eval()

    def score_pll(s: str) -> float:
        ids = tok.encode(s).ids
        L = len(ids)
        if L < 2:
            return -1e9
        # Batched single-forward PLL: create (L, L) matrix with diagonal replaced by mask_id!
        mat = np.tile(np.array(ids, dtype=np.int32)[None, :], (L, 1))
        np.fill_diagonal(mat, mask_id)
        lg = model(mx.array(mat, dtype=mx.int32), causal=False).astype(mx.float32)
        # Extract diagonal logits: lg[i, i, :] for i = 0..L-1
        idx = mx.arange(L)
        diag_lg = lg[idx, idx, :]  # (L, V)
        targets = mx.array(ids, dtype=mx.int32)
        nll = nn.losses.cross_entropy(diag_lg, targets, reduction="sum")
        mx.eval(nll)
        return -float(nll.item())

    per_task = {}
    total_c, total_n = 0, 0
    for task, pairs in blimp.items():
        c = 0
        for good, bad in pairs:
            if score_pll(good) > score_pll(bad):
                c += 1
        per_task[task] = round(c / len(pairs), 4)
        total_c += c
        total_n += len(pairs)
    return {
        "num_subtasks": len(per_task),
        "total_pairs": total_n,
        "macro_accuracy": round(float(np.mean(list(per_task.values()))), 4),
        "micro_accuracy": round(total_c / total_n, 4),
        "per_task": per_task,
    }


def run_v6_gptbert(
    label: str,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    tok: Tokenizer,
    full_ids: np.ndarray,
    full_starts: np.ndarray,
    clean_ids: np.ndarray,
    clean_starts: np.ndarray,
    blimp_full: Dict[str, List[Tuple[str, str]]],
    target_acc: float,
    mlm_prob: float = 0.5,  # fraction of steps that are MLM (0.0 = pure causal)
    mask_rate: float = 0.15,
    probe_marks: List[float] | None = None,
) -> Dict[str, Any]:
    mx.random.seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    blimp_probe = {k: v[:40] for k, v in blimp_full.items()}

    # Reserve token ID `vocab_size - 1` as [MASK] (base vocab is 16,384 -> model vocab 16,385)
    mask_id = model_cfg.vocab_size - 1

    model = ByteLM(model_cfg)
    model.set_dtype(get_mx_dtype(model_cfg.dtype))
    model.eval()
    mx.eval(model.parameters())
    params = count_params(model)

    def logits_fn_causal(x_np: np.ndarray) -> np.ndarray:
        model.eval()
        out = model(mx.array(x_np, dtype=mx.int32), causal=True).astype(mx.float32)
        mx.eval(out)
        return np.array(out)

    sample = np.array([full_ids[:256]], dtype=np.int32)
    guard_pre = verify_bpe_causality(logits_fn_causal, sample, vocab_size=model_cfg.vocab_size - 1)
    x0 = mx.array(sample[:, :-1], dtype=mx.int32)
    y0 = mx.array(sample[:, 1:], dtype=mx.int32)
    init_nll = float(nn.losses.cross_entropy(model(x0, causal=True).astype(mx.float32), y0, reduction="mean").item())
    guard_init = {"step0_nll_nats": round(init_nll, 4), "passed": bool(init_nll >= 7.5)}
    assert guard_pre["passed"] and guard_init["passed"]
    print(f"[{label}] params={params:,} mlm_prob={mlm_prob} use_conv={model_cfg.use_conv} "
          f"step0_nll={init_nll:.3f} causal_pre=True", flush=True)

    opt = HybridMuonAdamW(
        model.parameters(), use_muon=True, lr_adam=train_cfg.lr_adam, lr_muon=train_cfg.lr_muon,
        ns_steps=train_cfg.ns_steps, weight_decay=train_cfg.weight_decay,
    )
    mx.eval(opt.state)

    def causal_loss_fn(m, x, y):
        lg = m(x, causal=True).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, y, reduction="mean")
        lse = mx.logsumexp(lg, axis=-1)
        return ce + train_cfg.z_loss_coef * mx.mean(lse * lse)

    def mlm_loss_fn(m, x_masked, y_orig, mask_bool):
        lg = m(x_masked, causal=False).astype(mx.float32)
        ce_per = nn.losses.cross_entropy(lg, y_orig, reduction="none")
        denom = mx.maximum(mx.sum(mask_bool), mx.array(1.0, dtype=mx.float32))
        ce = mx.sum(ce_per * mask_bool) / denom
        lse = mx.logsumexp(lg, axis=-1)
        return ce + train_cfg.z_loss_coef * mx.mean(lse * lse)

    c_vg = nn.value_and_grad(model, causal_loss_fn)
    m_vg = nn.value_and_grad(model, mlm_loss_fn)

    def raw_c_fb(x, y):
        l, g = c_vg(model, x, y)
        return l, clip_grads_tree(g, train_cfg.grad_clip)

    def raw_m_fb(xm, yo, mb):
        l, g = m_vg(model, xm, yo, mb)
        return l, clip_grads_tree(g, train_cfg.grad_clip)

    cfb = mx.compile(raw_c_fb, inputs=[model.state, mx.random.state], outputs=[model.state, mx.random.state])
    mfb = mx.compile(raw_m_fb, inputs=[model.state, mx.random.state], outputs=[model.state, mx.random.state])

    sl, bs = 128, train_cfg.batch_size
    off = np.arange(sl + 1)[None, :]
    valid_full = full_starts[full_starts < (len(full_ids) - sl - 1)]
    valid_clean = clean_starts[clean_starts < (len(clean_ids) - sl - 1)]
    anneal_start_frac = 1.0 - train_cfg.cooldown_frac

    rng = np.random.default_rng(train_cfg.seed)
    elapsed, step, toks = 0.0, 0, 0
    marks = probe_marks or [180.0, 360.0]
    mi = 0
    curve = []
    model.train()
    while elapsed < train_cfg.budget_seconds:
        frac = min(1.0, elapsed / train_cfg.budget_seconds)
        lr_s = mx.array(get_lr_scale(frac, train_cfg), dtype=mx.float32)
        mom = mx.array(0.85 + 0.10 * min(1.0, step / 200.0), dtype=mx.float32)
        t0 = time.perf_counter()
        if frac >= anneal_start_frac:
            idx = rng.integers(0, len(valid_clean), size=bs)
            b = clean_ids[valid_clean[idx][:, None] + off]
        else:
            idx = rng.integers(0, len(valid_full), size=bs)
            b = full_ids[valid_full[idx][:, None] + off]

        if mlm_prob > 0.0 and (step % 2 == 1):
            seq = b[:, :-1].astype(np.int32)
            mb = (rng.random(seq.shape) < mask_rate)
            # 80% [MASK], 10% random token, 10% unchanged (standard BERT/GPT-BERT)
            r = rng.random(seq.shape)
            xm = seq.copy()
            xm[mb & (r < 0.8)] = mask_id
            rand_sel = mb & (r >= 0.8) & (r < 0.9)
            xm[rand_sel] = rng.integers(0, mask_id, size=int(rand_sel.sum()), dtype=np.int32)
            l, g = mfb(mx.array(xm, dtype=mx.int32), mx.array(seq, dtype=mx.int32), mx.array(mb.astype(np.float32)))
        else:
            l, g = cfb(mx.array(b[:, :-1], dtype=mx.int32), mx.array(b[:, 1:], dtype=mx.int32))
        model.update(opt.apply_gradients(model.parameters(), g, lr_s, muon_mom_override=mom))
        if step % 4 != 3:
            mx.async_eval(l, model.state, opt.state)
        else:
            mx.eval(l, model.state, opt.state)
        elapsed += time.perf_counter() - t0
        step += 1
        toks += bs * sl

        if mi < len(marks) and elapsed >= marks[mi]:
            mx.eval(model.state, opt.state)
            model.eval()
            ev_c = eval_autoloom_blimp(model, tok, blimp_probe)
            msg = f"[{label}] t={elapsed:5.1f}s ep={toks/len(full_ids):.2f} tok/s={toks/elapsed:6.0f} causal_BLiMP40={ev_c['macro_accuracy']*100:.2f}%"
            rec = {"t": round(elapsed, 1), "ep": round(toks / len(full_ids), 2), "causal_blimp40": ev_c["macro_accuracy"]}
            if mlm_prob > 0.0:
                ev_p = eval_blimp_pll(model, tok, blimp_probe, mask_id)
                msg += f" | PLL_BLiMP40={ev_p['macro_accuracy']*100:.2f}%"
                rec["pll_blimp40"] = ev_p["macro_accuracy"]
            print(msg, flush=True)
            curve.append(rec)
            model.train()
            while mi < len(marks) and elapsed >= marks[mi]:
                mi += 1

    mx.eval(model.state, opt.state)
    model.eval()
    guard_post = verify_bpe_causality(logits_fn_causal, sample, vocab_size=model_cfg.vocab_size - 1)
    blimp_c = eval_autoloom_blimp(model, tok, blimp_full)
    blimp_p = eval_blimp_pll(model, tok, blimp_full, mask_id) if mlm_prob > 0.0 else None
    res = {
        "label": label,
        "params": params,
        "mlm_prob": mlm_prob,
        "train_seconds": round(elapsed, 2),
        "tokens_seen": toks,
        "epochs": round(toks / len(full_ids), 2),
        "guards": {"init": guard_init, "causal_pre": guard_pre, "causal_post": guard_post},
        "blimp_causal": blimp_c,
        "blimp_pll": blimp_p,
        "hf_target_macro_acc": target_acc,
        "curve": curve,
    }
    (OUT_DIR / f"{label}.json").write_text(json.dumps(res, indent=2) + "\n")
    pll_str = f" | PLL_BLiMP={blimp_p['macro_accuracy']*100:.2f}%" if blimp_p else ""
    print(f"[{label}] DONE causal_BLiMP={blimp_c['macro_accuracy']*100:.2f}%{pll_str} (HF={target_acc*100:.2f}%)", flush=True)
    return res


def main():
    blimp = load_blimp_pairs(pairs_per_task=200)
    hf_res = eval_hf_babylm_blimp(blimp)
    target_acc = hf_res["macro_accuracy"]
    tok, full_ids, full_starts, clean_ids, clean_starts = prepare_aligned_babylm_v5(vocab_size=16384)

    # Test A (5 min): Pure Causal without 4-word Conv1d shortcut + SwiGLU
    mc_a = ModelConfig(
        arch_type="looped", vocab_size=16385, d_model=384, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="swiglu", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=False, conv_in_core=False,
        value_residual=True, x0_residual=True,
        n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
        loop_input_inject=True, loop_step_emb=True, dropout=0.10, dtype="bfloat16",
    )
    tc_a = TrainConfig(
        seed=1337, budget_seconds=300.0, batch_size=64,
        use_muon=True, lr_adam=3e-3, lr_muon=0.025, ns_steps=2,
        muon_mom_warmup_steps=150, weight_decay=0.10, grad_clip=1.0, z_loss_coef=1e-4,
        schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.30, min_lr_ratio=0.0,
        use_compile=True, compile_split_opt=True,
    )
    run_v6_gptbert("v6_screen_causal_noconv_300s", mc_a, tc_a, tok, full_ids, full_starts, clean_ids, clean_starts,
                   blimp, target_acc, mlm_prob=0.0, probe_marks=[150.0, 300.0])

    # Test B (7 min): AutoLoom GPT-BERT Hybrid (50% Causal + 50% MLM, Looped 1+1x4+1, no Conv1d)
    tc_b = TrainConfig(
        seed=1337, budget_seconds=420.0, batch_size=64,
        use_muon=True, lr_adam=3e-3, lr_muon=0.025, ns_steps=2,
        muon_mom_warmup_steps=150, weight_decay=0.10, grad_clip=1.0, z_loss_coef=1e-4,
        schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.30, min_lr_ratio=0.0,
        use_compile=True, compile_split_opt=True,
    )
    run_v6_gptbert("v6_screen_gptbert_looped_420s", mc_a, tc_b, tok, full_ids, full_starts, clean_ids, clean_starts,
                   blimp, target_acc, mlm_prob=0.5, probe_marks=[210.0, 420.0])


if __name__ == "__main__":
    main()
