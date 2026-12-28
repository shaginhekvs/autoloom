"""
15-minute Fast BabyLM v8 MLM Probe:
Tests fast `6L/256d` (8.9M params — 11x smaller than HF GPT-2) at `V=8,193`, `mask_rate=0.30`,
`AdamW(lr=2e-3, betas=(0.9, 0.98), wd=0.05)` with synchronous `mx.eval` (zero swap!),
measuring `PLL_BLiMP40` every 3 minutes to verify steep MLM convergence before scaling to 25+ epochs.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.bench_babylm_strict_small import OUT_DIR, eval_hf_babylm_blimp, load_blimp_pairs
from benchmarks.evolve_babylm_v5_20pct import prepare_aligned_babylm_v5
from benchmarks.screen_babylm_v6_gptbert import eval_blimp_pll
from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.run_mlx_trial import clip_grads_tree


def run_fast_mlm(label: str, budget_seconds: float, n_layer: int = 6, d_model: int = 256, n_head: int = 4,
                 peak_lr: float = 2e-3, mask_rate: float = 0.30, batch_size: int = 64, seq_len: int = 128,
                 probe_interval: float = 180.0, full_eval: bool = False):
    blimp = load_blimp_pairs(pairs_per_task=200)
    hf_res = eval_hf_babylm_blimp(blimp)
    target_acc = hf_res["macro_accuracy"]
    tok, full_ids, full_starts, clean_ids, clean_starts = prepare_aligned_babylm_v5(vocab_size=8192)
    blimp_probe = {k: v[:40] for k, v in blimp.items()}

    mc = ModelConfig(
        arch_type="standard", vocab_size=8193, d_model=d_model, n_layer=n_layer, n_head=n_head, n_kv_head=n_head,
        mlp_ratio=4.0, mlp_act="swiglu", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=False,
        value_residual=False, x0_residual=False, unet_skips=False, dropout=0.10, dtype="bfloat16",
    )
    mask_id = mc.vocab_size - 1
    seed = 1337
    mx.random.seed(seed)
    np.random.seed(seed)

    model = ByteLM(mc)
    model.set_dtype(get_mx_dtype(mc.dtype))
    model.eval()
    mx.eval(model.parameters())
    params = count_params(model)

    sample = mx.array(full_ids[:256][None, :], dtype=mx.int32)
    init_nll = float(nn.losses.cross_entropy(model(sample[:, :-1], causal=False).astype(mx.float32), sample[:, 1:], reduction="mean").item())
    assert init_nll >= 7.0
    print(f"[{label}] params={params:,} {n_layer}L/{d_model}d V=8193 lr={peak_lr} mask={mask_rate} step0_nll={init_nll:.3f}", flush=True)

    opt = optim.AdamW(learning_rate=peak_lr, betas=[0.9, 0.98], eps=1e-6, weight_decay=0.05)

    def mlm_loss_fn(m, xm, yo, mb):
        lg = m(xm, causal=False).astype(mx.float32)
        ce_per = nn.losses.cross_entropy(lg, yo, reduction="none")
        denom = mx.maximum(mx.sum(mb), mx.array(1.0, dtype=mx.float32))
        return mx.sum(ce_per * mb) / denom

    vg = nn.value_and_grad(model, mlm_loss_fn)

    def raw_step(xm, yo, mb):
        l, g = vg(model, xm, yo, mb)
        g = clip_grads_tree(g, 1.0)
        opt.update(model, g)
        return l

    step_fn = mx.compile(
        raw_step,
        inputs=[model.state, opt.state, mx.random.state],
        outputs=[model.state, opt.state, mx.random.state],
    )

    off = np.arange(seq_len)[None, :]
    valid_full = full_starts[full_starts < (len(full_ids) - seq_len)]
    valid_clean = clean_starts[clean_starts < (len(clean_ids) - seq_len)]

    rng = np.random.default_rng(seed)
    elapsed, step, toks = 0.0, 0, 0
    next_probe = probe_interval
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
        if frac >= 0.85:
            idx = rng.integers(0, len(valid_clean), size=batch_size)
            seq = clean_ids[valid_clean[idx][:, None] + off].astype(np.int32)
        else:
            idx = rng.integers(0, len(valid_full), size=batch_size)
            seq = full_ids[valid_full[idx][:, None] + off].astype(np.int32)

        mb = (rng.random(seq.shape) < mask_rate)
        r = rng.random(seq.shape)
        xm = seq.copy()
        xm[mb & (r < 0.8)] = mask_id
        rand_sel = mb & (r >= 0.8) & (r < 0.9)
        xm[rand_sel] = rng.integers(0, mask_id, size=int(rand_sel.sum()), dtype=np.int32)

        l = step_fn(mx.array(xm, dtype=mx.int32), mx.array(seq, dtype=mx.int32), mx.array(mb.astype(np.float32)))
        mx.eval(l, model.state, opt.state)
        elapsed += time.perf_counter() - t0
        step += 1
        toks += batch_size * seq_len

        if elapsed >= next_probe or elapsed >= budget_seconds:
            model.eval()
            ev_p = eval_blimp_pll(model, tok, blimp_probe, mask_id)
            ep = toks / len(full_ids)
            curve.append({"t": round(elapsed, 1), "ep": round(ep, 2), "loss": round(float(l.item()), 3), "pll_blimp40": ev_p["macro_accuracy"]})
            print(f"[{label}] t={elapsed:6.1f}s step={step:6d} ep={ep:5.2f} tok/s={toks/elapsed:6.0f} "
                  f"loss={float(l.item()):.3f} PLL_BLiMP40={ev_p['macro_accuracy']*100:.2f}% (target >= 75.77%)", flush=True)
            model.train()
            next_probe += probe_interval

    if full_eval:
        model.eval()
        blimp_p = eval_blimp_pll(model, tok, blimp, mask_id)
        acc = blimp_p["macro_accuracy"]
        rel_gain = (acc / target_acc - 1.0) * 100.0
        err_red = ((1.0 - target_acc) - (1.0 - acc)) / (1.0 - target_acc) * 100.0
        res = {
            "label": label, "params": params, "vocab_size": mc.vocab_size,
            "train_seconds": round(elapsed, 2), "tokens_seen": toks, "epochs": round(toks / len(full_ids), 2),
            "guards": {"init": {"step0_nll_nats": round(init_nll, 4), "passed": True}},
            "blimp_pll": blimp_p, "hf_target_macro_acc": target_acc,
            "rel_acc_gain_pct": round(rel_gain, 2), "rel_err_reduction_pct": round(err_red, 2),
            "beat_20pct_rel_acc": bool(acc >= target_acc * 1.20), "curve": curve,
        }
        (OUT_DIR / f"{label}.json").write_text(json.dumps(res, indent=2) + "\n")
        print(f"[{label}] FULL DONE PLL_BLiMP={acc*100:.2f}% (HF={target_acc*100:.2f}%, rel_gain={rel_gain:+.2f}%, "
              f"err_red={err_red:+.2f}%) | BEAT_20PCT={res['beat_20pct_rel_acc']}", flush=True)


if __name__ == "__main__":
    run_fast_mlm("v8_probe_mlm_6L256_V8k_900s", budget_seconds=900.0, n_layer=6, d_model=256, n_head=4,
                 peak_lr=2e-3, mask_rate=0.30, batch_size=64, seq_len=128, probe_interval=180.0, full_eval=True)
