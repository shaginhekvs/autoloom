"""
AutoLoom v8 TinyStories 20%-Better Push (4L/512d, eff_bs=64 via grad_accum=2, Cosine LR, 4.5h solo):
Target: <= 0.4853 BPB (-20% vs roneneldan/TinyStories-3M 0.6066 BPB) on 512 official val stories.

Key Fixes from v6 (0.5353 BPB, -11.75%) and v7 (0.5603 BPB, diagnosed bs=16 noise):
  1. Wide 4L/512d (20.99M params, 3.26x smaller than TinyStories-33M, 4.40 GB RAM, ~17.5k tok/s).
  2. Effective batch size 64 (16,384 tok/step via 2x grad accumulation on micro_bs=32, sl=256)
     for 2x lower gradient variance without exceeding 4.5 GB RAM.
  3. Smooth cosine decay (lr_muon 0.02 -> 0.0005, lr_adam 2e-3 -> 5e-5, 2% warmup) instead of
     holding noisy peak LR for 75% of training.
  4. Synchronous mx.eval per optimizer step + SOLO GPU execution (zero swap, zero contention).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.utils as mx_utils
import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.bench_tinystories3m import (
    DATA_DIR,
    OUT_DIR,
    eval_autoloom_on_stories,
    eval_hf_tinystories3m,
    get_official_val_stories,
)
from benchmarks.evolve_tinystories_v5_20pct import prepare_ts_v5_bpe8192
from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.mlx_optimizers import HybridMuonAdamW
from candidates.run_mlx_trial import clip_grads_tree
from harness.run_bpe_horizon import verify_bpe_causality


def main():
    stories = get_official_val_stories()
    hf_res = eval_hf_tinystories3m(stories)
    hf_bpb = hf_res["bpb"]
    target_20pct = hf_bpb * 0.80

    man = prepare_ts_v5_bpe8192(stories)
    tok = Tokenizer.from_file(man["tokenizer_path"])
    train_ids = np.fromfile(DATA_DIR / "ts_v5_train_1m_bpe8192.bin", dtype=np.uint16)

    label = "autoloom_v8_std_4L512_effbs64_cos_16200s"
    mc = ModelConfig(
        arch_type="standard", vocab_size=8192, d_model=512, n_layer=4, n_head=8, n_kv_head=8,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
    )
    budget_seconds = 16200.0  # 4.5 hours solo (~280M tokens)
    micro_bs = 32
    grad_accum = 2  # eff_bs = 64 -> 16,384 tok/step
    seq_len = 256
    seed = 1337
    mx.random.seed(seed)
    np.random.seed(seed)

    model = ByteLM(mc)
    model.set_dtype(get_mx_dtype(mc.dtype))
    model.eval()
    mx.eval(model.parameters())
    params = count_params(model)

    def logits_fn(x_np: np.ndarray) -> np.ndarray:
        model.eval()
        out = model(mx.array(x_np, dtype=mx.int32)).astype(mx.float32)
        mx.eval(out)
        return np.array(out)

    sample_ids = np.array([tok.encode(stories[0]).ids[:256]], dtype=np.int32)
    guard_pre = verify_bpe_causality(logits_fn, sample_ids, vocab_size=mc.vocab_size)
    init_ev = eval_autoloom_on_stories(model, tok, stories[:64])
    guard_init = {"step0_bpb": round(init_ev["bpb"], 4), "passed": bool(init_ev["bpb"] >= 2.5)}
    assert guard_pre["passed"] and guard_init["passed"]
    print(f"[{label}] params={params:,} eff_bs={micro_bs*grad_accum} sl={seq_len} "
          f"step0_bpb={init_ev['bpb']:.3f} causal_pre=True | 20% target <= {target_20pct:.4f}", flush=True)

    opt = HybridMuonAdamW(
        model.parameters(), use_muon=True, lr_adam=2.0e-3, lr_muon=0.02,
        ns_steps=2, weight_decay=0.02,
    )
    mx.eval(opt.state)

    def loss_fn(m, x, y):
        lg = m(x).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, y, reduction="mean")
        lse = mx.logsumexp(lg, axis=-1)
        return ce + 1e-4 * mx.mean(lse * lse)

    vg = nn.value_and_grad(model, loss_fn)

    def raw_fb(x, y):
        return vg(model, x, y)

    cfb = mx.compile(raw_fb, inputs=[model.state], outputs=[model.state])

    def apply_step(g_sum, lr_s, mom):
        g_avg = mx_utils.tree_map(lambda a: a * (1.0 / grad_accum), g_sum)
        g_clip = clip_grads_tree(g_avg, 1.0)
        model.update(opt.apply_gradients(model.parameters(), g_clip, lr_s, muon_mom_override=mom))

    rng = np.random.default_rng(seed)
    off = np.arange(seq_len + 1)[None, :]
    elapsed, step, toks = 0.0, 0, 0
    next_mark = 600.0
    curve = []
    model.train()

    while elapsed < budget_seconds:
        frac = min(1.0, elapsed / budget_seconds)
        if frac < 0.02:
            lr_scale = frac / 0.02
        else:
            p = (frac - 0.02) / 0.98
            lr_scale = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * p))
        lr_s = mx.array(lr_scale, dtype=mx.float32)
        mom = mx.array(0.85 + 0.10 * min(1.0, step / 200.0), dtype=mx.float32)

        t0 = time.perf_counter()
        g_acc = None
        l_val = None
        for _ in range(grad_accum):
            starts = rng.integers(0, len(train_ids) - seq_len - 1, size=micro_bs)[:, None]
            b = train_ids[starts + off]
            l, g = cfb(mx.array(b[:, :-1], dtype=mx.int32), mx.array(b[:, 1:], dtype=mx.int32))
            mx.eval(l, g)
            g_acc = g if g_acc is None else mx_utils.tree_map(lambda a, c: a + c, g_acc, g)
            l_val = l
        apply_step(g_acc, lr_s, mom)
        mx.eval(model.state, opt.state)
        elapsed += time.perf_counter() - t0
        step += 1
        toks += micro_bs * grad_accum * seq_len

        if elapsed >= next_mark or elapsed >= budget_seconds:
            model.eval()
            ev = eval_autoloom_on_stories(model, tok, stories[:128])
            curve.append({"t": round(elapsed, 1), "tokens_seen": toks, "val128_bpb": ev["bpb"]})
            print(f"[{label}] t={elapsed:7.1f}s step={step:5d} tok={toks:11,d} tok/s={toks/elapsed:6.0f} "
                  f"val128_bpb={ev['bpb']:.4f} (20% target <= {target_20pct:.4f})", flush=True)
            model.train()
            next_mark += 1800.0 if next_mark >= 1800.0 else 600.0

    model.eval()
    guard_post = verify_bpe_causality(logits_fn, sample_ids, vocab_size=mc.vocab_size)
    final_ev = eval_autoloom_on_stories(model, tok, stories)
    bpb = final_ev["bpb"]
    pct_better = (1.0 - bpb / hf_bpb) * 100.0
    beat_20pct = bool(guard_post["passed"] and bpb <= target_20pct)
    res = {
        "label": label, "params": params, "vocab_size": mc.vocab_size,
        "train_seconds": round(elapsed, 2), "tokens_seen": toks,
        "guards": {"init": guard_init, "causal_pre": guard_pre, "causal_post": guard_post},
        "eval_512_official_val": final_ev, "hf_target_bpb": hf_bpb,
        "target_20pct_bpb": round(target_20pct, 4), "pct_lower_bpb_vs_hf": round(pct_better, 2),
        "beat_20pct_hf_tinystories_3m": beat_20pct, "curve": curve,
    }
    (OUT_DIR / f"{label}.json").write_text(json.dumps(res, indent=2) + "\n")
    (OUT_DIR / "summary_v8.json").write_text(json.dumps({"hf_baseline": hf_res, "v8_run": res}, indent=2) + "\n")
    print(f"[{label}] DONE bpb={bpb:.4f} vs HF={hf_bpb:.4f} ({pct_better:+.2f}% lower) | BEAT_20PCT={beat_20pct}", flush=True)


if __name__ == "__main__":
    main()
