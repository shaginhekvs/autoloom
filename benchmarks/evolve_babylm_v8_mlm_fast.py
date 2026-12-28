"""
AutoLoom v8 BabyLM Strict-Small 20%-Better Campaign (Fast High-Epoch RoPE MLM):
Fixes the 0.74-effective-epoch bottleneck of v7 (8,909 tok/s x 15% mask = under-trained):
  - Compact fast backbone: 8L / 256d (`V=8,193`, 10.5M params — 9.4x smaller than HF GPT-2's 98.43M!)
  - Synchronous `mx.eval` every step (zero 4x async_eval RAM blowup on 16GB M1 Pro)
  - 30% masking (80/10/10) + AdamW(lr=2e-3, betas=(0.9, 0.98), wd=0.05) + smooth cosine decay
  - Uniform sampling over full 10M-word `BabyLM-2026-Strict-Small` (no late distribution jump)
  - ~35k-45k tok/s -> ~20+ full epochs (~6+ effective masked epochs) in 9,000s (2.5h)!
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


def main():
    blimp = load_blimp_pairs(pairs_per_task=200)
    hf_res = eval_hf_babylm_blimp(blimp)
    target_acc = hf_res["macro_accuracy"]
    tok, full_ids, full_starts, _, _ = prepare_aligned_babylm_v5(vocab_size=8192)
    blimp_probe = {k: v[:40] for k, v in blimp.items()}

    label = "v8_mlm_fast_8L256_V8k_9000s"
    mc = ModelConfig(
        arch_type="standard", vocab_size=8193, d_model=256, n_layer=8, n_head=4, n_kv_head=4,
        mlp_ratio=4.0, mlp_act="swiglu", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=False,
        value_residual=False, x0_residual=False, unet_skips=False, dropout=0.10, dtype="bfloat16",
    )
    budget_seconds = 9000.0
    batch_size = 64
    seq_len = 128
    peak_lr = 2.0e-3
    mask_rate = 0.30
    mask_id = mc.vocab_size - 1
    seed = 1337

    mx.random.seed(seed)
    np.random.seed(seed)

    model = ByteLM(mc)
    model.set_dtype(get_mx_dtype(mc.dtype))
    model.eval()
    mx.eval(model.parameters())
    params = count_params(model)

    sample = mx.array([full_ids[:256]], dtype=mx.int32)
    init_nll = float(nn.losses.cross_entropy(model(sample[:, :-1], causal=False).astype(mx.float32), sample[:, 1:], reduction="mean").item())
    guard_init = {"step0_nll_nats": round(init_nll, 4), "expected_uniform_nats": round(float(np.log(mc.vocab_size)), 4), "passed": bool(init_nll >= 7.0)}
    assert guard_init["passed"]
    print(f"[{label}] params={params:,} V={mc.vocab_size} AdamW lr={peak_lr} mask_rate={mask_rate} step0_nll={init_nll:.3f}", flush=True)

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

    rng = np.random.default_rng(seed)
    elapsed, step, toks = 0.0, 0, 0
    probe_marks = [300.0, 900.0, 1800.0, 3600.0, 5400.0, 7200.0, 9000.0]
    mi = 0
    curve = []
    model.train()
    while elapsed < budget_seconds:
        frac = min(1.0, elapsed / budget_seconds)
        if frac < 0.04:
            lr = peak_lr * (frac / 0.04)
        else:
            p = (frac - 0.04) / 0.96
            lr = peak_lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * p)))
        opt.learning_rate = lr

        t0 = time.perf_counter()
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

        if mi < len(probe_marks) and elapsed >= probe_marks[mi]:
            model.eval()
            ev_p = eval_blimp_pll(model, tok, blimp_probe, mask_id)
            ep = toks / len(full_ids)
            curve.append({"t": round(elapsed, 1), "ep": round(ep, 2), "loss": round(float(l.item()), 3), "pll_blimp40": ev_p["macro_accuracy"]})
            print(f"[{label}] t={elapsed:6.1f}s step={step:6d} ep={ep:5.2f} tok/s={toks/elapsed:6.0f} "
                  f"loss={float(l.item()):.3f} PLL_BLiMP40={ev_p['macro_accuracy']*100:.2f}% (target >= 75.77%)", flush=True)
            model.train()
            while mi < len(probe_marks) and elapsed >= probe_marks[mi]:
                mi += 1

    model.eval()
    ckpt = OUT_DIR / "checkpoints_v8" / f"{label}.safetensors"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(ckpt))

    blimp_p = eval_blimp_pll(model, tok, blimp, mask_id)
    acc = blimp_p["macro_accuracy"]
    rel_gain = (acc / target_acc - 1.0) * 100.0
    err_red = ((1.0 - target_acc) - (1.0 - acc)) / (1.0 - target_acc) * 100.0
    res = {
        "label": label,
        "params": params,
        "vocab_size": mc.vocab_size,
        "objective": "MLM_30pct_AdamW_cosine",
        "train_seconds": round(elapsed, 2),
        "tokens_seen": toks,
        "epochs": round(toks / len(full_ids), 2),
        "guards": {"init": guard_init},
        "blimp_pll": blimp_p,
        "hf_target_macro_acc": target_acc,
        "rel_acc_gain_pct": round(rel_gain, 2),
        "rel_err_reduction_pct": round(err_red, 2),
        "beat_20pct_rel_acc": bool(acc >= target_acc * 1.20),
        "curve": curve,
    }
    (OUT_DIR / f"{label}.json").write_text(json.dumps(res, indent=2) + "\n")
    (OUT_DIR / "summary_v8.json").write_text(json.dumps({"hf_baseline": hf_res, "v8_mlm": res}, indent=2) + "\n")
    print(f"[{label}] DONE PLL_BLiMP={acc*100:.2f}% (HF={target_acc*100:.2f}%, rel_gain={rel_gain:+.2f}%, "
          f"err_red={err_red:+.2f}%) | BEAT_20PCT={res['beat_20pct_rel_acc']}", flush=True)


if __name__ == "__main__":
    main()
