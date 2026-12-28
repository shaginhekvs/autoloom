"""
AutoLoom v9 BabyLM Strict-Small 20%-Better Campaign (Sentence-Level [PAD]-Masked MLM):
Fixes the diagnosed 128-vs-10 bidirectional sequence-length mismatch from v7/v8:
  - Trains on single sentences (length 3..48 tokens) strictly from `BabyLM-community/BabyLM-2026-Strict-Small`
    (10M words, zero external data), padded to `seq_len=48` with an EXACT `[PAD]` attention mask so
    every token attends ONLY to its own sentence — matching `eval_blimp_pll` 100%!
  - `6L/384d` (`16.9M` params — 5.8x smaller than HF GPT-2's 98.43M), `V=8,194` (8,192 BPE + [MASK] + [PAD]),
    `AdamW(lr=1.5e-3, betas=(0.9, 0.98), wd=0.05)`, cosine decay, `mask_rate=0.20`, `batch_size=128`, 2h.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import List, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.bench_babylm_strict_small import DATA_DIR, OUT_DIR, eval_hf_babylm_blimp, load_blimp_pairs, prepare_babylm_10m
from benchmarks.screen_babylm_v6_gptbert import eval_blimp_pll
from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.run_mlx_trial import clip_grads_tree


def prepare_sent_dataset(vocab_size: int = 8192, max_len: int = 48) -> Tuple[Tokenizer, np.ndarray, np.ndarray]:
    man = prepare_babylm_10m(vocab_size=vocab_size)
    tok = Tokenizer.from_file(man["tokenizer_path"])
    pad_id = vocab_size + 1  # mask_id = vocab_size, pad_id = vocab_size + 1

    sent_npy = DATA_DIR / f"babylm_v9_sents_bpe{vocab_size}_L{max_len}.npy"
    len_npy = DATA_DIR / f"babylm_v9_lens_bpe{vocab_size}_L{max_len}.npy"
    if sent_npy.exists() and len_npy.exists():
        return tok, np.load(sent_npy), np.load(len_npy)

    ds = load_dataset("BabyLM-community/BabyLM-2026-Strict-Small", split="train")
    lines = [str(x).strip() for x in ds["text"] if x and str(x).strip()]
    # Keep real sentences (>= 3 tokens, <= max_len; truncate longer ones to max_len)
    rows: List[np.ndarray] = []
    lens: List[int] = []
    for i in range(0, len(lines), 20_000):
        encs = tok.encode_batch(lines[i : i + 20_000])
        for e in encs:
            ids = e.ids[:max_len]
            if len(ids) < 4:
                continue
            arr = np.full(max_len, pad_id, dtype=np.uint16)
            arr[: len(ids)] = ids
            rows.append(arr)
            lens.append(len(ids))
    mat = np.stack(rows, axis=0)
    lens_arr = np.array(lens, dtype=np.int16)
    np.save(sent_npy, mat)
    np.save(len_npy, lens_arr)
    print(f"[BabyLM-v9] Cached {len(mat):,} padded sentences (avg len {lens_arr.mean():.1f} toks, max {max_len})", flush=True)
    return tok, mat, lens_arr


def main():
    blimp = load_blimp_pairs(pairs_per_task=200)
    hf_res = eval_hf_babylm_blimp(blimp)
    target_acc = hf_res["macro_accuracy"]
    tok, sent_mat, sent_lens = prepare_sent_dataset(vocab_size=8192, max_len=48)
    blimp_probe = {k: v[:40] for k, v in blimp.items()}

    label = "v9_sent_mlm_6L384_V8k_7200s"
    vocab_size = 8192
    mask_id = vocab_size
    pad_id = vocab_size + 1
    mc = ModelConfig(
        arch_type="standard", vocab_size=vocab_size + 2, d_model=384, n_layer=6, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="swiglu", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=False,
        value_residual=False, x0_residual=False, unet_skips=False, dropout=0.10, dtype="bfloat16",
    )

    budget_seconds = 7200.0
    batch_size = 128
    seq_len = 48
    peak_lr = 1.5e-3
    mask_rate = 0.20
    seed = 1337

    mx.random.seed(seed)
    np.random.seed(seed)

    model = ByteLM(mc)
    model.set_dtype(get_mx_dtype(mc.dtype))
    model.eval()
    mx.eval(model.parameters())
    params = count_params(model)

    # Step-0 random-init guard
    sample = mx.array(sent_mat[:4, :32].astype(np.int32), dtype=mx.int32)
    init_nll = float(nn.losses.cross_entropy(model(sample[:, :-1], causal=False).astype(mx.float32), sample[:, 1:], reduction="mean").item())
    assert init_nll >= 7.0
    print(f"[{label}] params={params:,} 6L/384d sents={len(sent_mat):,} lr={peak_lr} mask={mask_rate} step0_nll={init_nll:.3f}", flush=True)

    opt = optim.AdamW(learning_rate=peak_lr, betas=[0.9, 0.98], eps=1e-6, weight_decay=0.05)

    def mlm_loss_fn(m, xm, yo, mb, attn_mask):
        lg = m(xm, causal=False, attn_mask=attn_mask).astype(mx.float32)
        ce_per = nn.losses.cross_entropy(lg, yo, reduction="none")
        denom = mx.maximum(mx.sum(mb), mx.array(1.0, dtype=mx.float32))
        return mx.sum(ce_per * mb) / denom

    vg = nn.value_and_grad(model, mlm_loss_fn)

    def raw_step(xm, yo, mb, attn_mask):
        l, g = vg(model, xm, yo, mb, attn_mask)
        g = clip_grads_tree(g, 1.0)
        opt.update(model, g)
        return l

    step_fn = mx.compile(
        raw_step,
        inputs=[model.state, opt.state, mx.random.state],
        outputs=[model.state, opt.state, mx.random.state],
    )

    rng = np.random.default_rng(seed)
    elapsed, step, sents_seen = 0.0, 0, 0
    probe_marks = [600.0, 1200.0, 2400.0, 3600.0, 5400.0, 7200.0]
    mi = 0
    curve = []
    model.train()
    while elapsed < budget_seconds:
        frac = min(1.0, elapsed / budget_seconds)
        if frac < 0.05:
            lr = peak_lr * (frac / 0.05)
        else:
            p = (frac - 0.05) / 0.95
            lr = peak_lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * p)))
        opt.learning_rate = lr

        t0 = time.perf_counter()
        idx = rng.integers(0, len(sent_mat), size=batch_size)
        seq = sent_mat[idx].astype(np.int32)
        non_pad = (seq != pad_id)  # (B, L)

        # Exact additive attention mask: 0.0 for valid keys, -1e4 for [PAD] keys -> shape (B, 1, 1, L)
        attn_m = np.where(non_pad[:, None, None, :], 0.0, -1e4).astype(np.float32)

        mb = (rng.random(seq.shape) < mask_rate) & non_pad
        r = rng.random(seq.shape)
        xm = seq.copy()
        xm[mb & (r < 0.8)] = mask_id
        rand_sel = mb & (r >= 0.8) & (r < 0.9)
        xm[rand_sel] = rng.integers(0, mask_id, size=int(rand_sel.sum()), dtype=np.int32)

        l = step_fn(
            mx.array(xm, dtype=mx.int32),
            mx.array(seq, dtype=mx.int32),
            mx.array(mb.astype(np.float32)),
            mx.array(attn_m, dtype=mx.bfloat16),
        )
        mx.eval(l, model.state, opt.state)
        elapsed += time.perf_counter() - t0
        step += 1
        sents_seen += batch_size

        if mi < len(probe_marks) and elapsed >= probe_marks[mi]:
            model.eval()
            ev_p = eval_blimp_pll(model, tok, blimp_probe, mask_id)
            ep = sents_seen / len(sent_mat)
            curve.append({"t": round(elapsed, 1), "ep": round(ep, 2), "loss": round(float(l.item()), 3), "pll_blimp40": ev_p["macro_accuracy"]})
            print(f"[{label}] t={elapsed:6.1f}s step={step:6d} ep={ep:5.2f} sent/s={sents_seen/elapsed:6.0f} "
                  f"loss={float(l.item()):.3f} PLL_BLiMP40={ev_p['macro_accuracy']*100:.2f}% (target >= 75.77%)", flush=True)
            model.train()
            while mi < len(probe_marks) and elapsed >= probe_marks[mi]:
                mi += 1

    model.eval()
    ckpt = OUT_DIR / "checkpoints_v9" / f"{label}.safetensors"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(ckpt))

    blimp_p = eval_blimp_pll(model, tok, blimp, mask_id)
    acc = blimp_p["macro_accuracy"]
    rel_gain = (acc / target_acc - 1.0) * 100.0
    err_red = ((1.0 - target_acc) - (1.0 - acc)) / (1.0 - target_acc) * 100.0
    res = {
        "label": label, "params": params, "vocab_size": mc.vocab_size,
        "objective": "Sentence_Padded_MLM_20pct_AdamW_cosine",
        "train_seconds": round(elapsed, 2), "sents_seen": sents_seen, "epochs": round(sents_seen / len(sent_mat), 2),
        "guards": {"init": {"step0_nll_nats": round(init_nll, 4), "passed": True}},
        "blimp_pll": blimp_p, "hf_target_macro_acc": target_acc,
        "rel_acc_gain_pct": round(rel_gain, 2), "rel_err_reduction_pct": round(err_red, 2),
        "beat_20pct_rel_acc": bool(acc >= target_acc * 1.20), "curve": curve,
    }
    (OUT_DIR / f"{label}.json").write_text(json.dumps(res, indent=2) + "\n")
    (OUT_DIR / "summary_v9.json").write_text(json.dumps({"hf_baseline": hf_res, "v9_sent_mlm": res}, indent=2) + "\n")
    print(f"[{label}] DONE PLL_BLiMP={acc*100:.2f}% (HF={target_acc*100:.2f}%, rel_gain={rel_gain:+.2f}%, "
          f"err_red={err_red:+.2f}%) | BEAT_20PCT={res['beat_20pct_rel_acc']}", flush=True)


if __name__ == "__main__":
    main()
