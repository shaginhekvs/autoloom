"""
AutoLoom v7 BabyLM Strict-Small Screen (10 minutes):
Diagnosed why v6 GPT-BERT plateaued at 61%: Muon lr=0.025 + alternating causal/MLM without mode
tokens caused severe oscillation (54-56% for 3.5 epochs).
v7 tests clean Pure MLM (15% masking, 80/10/10) with AdamW (lr=1e-3, beta2=0.98, wd=0.05, cosine)
and a clean Pre-RMSNorm + RoPE + SwiGLU Transformer (6L/384d, dropout=0.10, V=16,385) on the
exact 10M-word `BabyLM-community/BabyLM-2026-Strict-Small` corpus.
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


def run_mlm_babylm(
    label: str,
    mc: ModelConfig,
    budget_s: float = 600.0,
    lr: float = 1.5e-3,
    wd: float = 0.05,
    batch_size: int = 32,
    seq_len: int = 128,
    mask_rate: float = 0.15,
    seed: int = 1337,
    probe_marks: list[float] | None = None,
    save_ckpt: bool = False,
):
    blimp = load_blimp_pairs(pairs_per_task=200)
    hf_res = eval_hf_babylm_blimp(blimp)
    target_acc = hf_res["macro_accuracy"]
    tok, full_ids, full_starts, clean_ids, clean_starts = prepare_aligned_babylm_v5(vocab_size=16384)
    blimp_probe = {k: v[:40] for k, v in blimp.items()}

    mx.random.seed(seed)
    np.random.seed(seed)
    mask_id = mc.vocab_size - 1

    model = ByteLM(mc)
    model.set_dtype(get_mx_dtype(mc.dtype))
    model.eval()
    mx.eval(model.parameters())
    params = count_params(model)

    # Step-0 random-init guard (untrained MLM must have NLL ~ ln(16385) = 9.70)
    sample = np.array([full_ids[:128]], dtype=np.int32)
    init_nll = float(
        nn.losses.cross_entropy(
            model(mx.array(sample, dtype=mx.int32), causal=False).astype(mx.float32),
            mx.array(sample, dtype=mx.int32),
            reduction="mean",
        ).item()
    )
    guard_init = {"step0_nll_nats": round(init_nll, 4), "passed": bool(init_nll >= 7.5)}
    assert guard_init["passed"]
    print(f"[{label}] PURE-MLM params={params:,} lr={lr} mask={mask_rate} step0_nll={init_nll:.3f}", flush=True)

    opt = optim.AdamW(learning_rate=lr, betas=[0.9, 0.98], eps=1e-6, weight_decay=wd)
    mx.eval(opt.state)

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
    marks = probe_marks or [180.0, 360.0, 600.0]
    mi = 0
    curve = []
    model.train()
    while elapsed < budget_s:
        frac = min(1.0, elapsed / budget_s)
        # Cosine schedule with 5% linear warmup
        if frac < 0.05:
            lr_now = lr * (frac / 0.05)
        else:
            p = (frac - 0.05) / 0.95
            lr_now = lr * 0.5 * (1.0 + math.cos(math.pi * p))
        opt.learning_rate = lr_now

        t0 = time.perf_counter()
        if frac >= 0.80:
            idx = rng.integers(0, len(valid_clean), size=batch_size)
            seq = clean_ids[valid_clean[idx][:, None] + off].astype(np.int32)
        else:
            idx = rng.integers(0, len(valid_full), size=batch_size)
            seq = full_ids[valid_full[idx][:, None] + off].astype(np.int32)

        mb = rng.random(seq.shape) < mask_rate
        r = rng.random(seq.shape)
        xm = seq.copy()
        xm[mb & (r < 0.8)] = mask_id
        rand_sel = mb & (r >= 0.8) & (r < 0.9)
        xm[rand_sel] = rng.integers(0, mask_id, size=int(rand_sel.sum()), dtype=np.int32)

        l = step_fn(mx.array(xm, dtype=mx.int32), mx.array(seq, dtype=mx.int32), mx.array(mb.astype(np.float32)))
        if step % 4 != 3:
            mx.async_eval(l, model.state, opt.state)
        else:
            mx.eval(l, model.state, opt.state)
        elapsed += time.perf_counter() - t0
        step += 1
        toks += batch_size * seq_len

        if mi < len(marks) and elapsed >= marks[mi]:
            mx.eval(l, model.state, opt.state)
            model.eval()
            ev_p = eval_blimp_pll(model, tok, blimp_probe, mask_id)
            ep = toks / len(full_ids)
            curve.append({"t": round(elapsed, 1), "ep": round(ep, 2), "loss": round(float(l.item()), 3), "pll_blimp40": ev_p["macro_accuracy"]})
            print(f"[{label}] t={elapsed:6.1f}s step={step:5d} ep={ep:5.2f} tok/s={toks/elapsed:6.0f} "
                  f"mlm_loss={float(l.item()):.3f} PLL_BLiMP40={ev_p['macro_accuracy']*100:.2f}% (target 75.8%)", flush=True)
            model.train()
            while mi < len(marks) and elapsed >= marks[mi]:
                mi += 1

    mx.eval(model.state, opt.state)
    model.eval()
    if save_ckpt:
        ckpt = OUT_DIR / "checkpoints_v7" / f"{label}.safetensors"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        model.save_weights(str(ckpt))

    blimp_p = eval_blimp_pll(model, tok, blimp, mask_id)
    acc = blimp_p["macro_accuracy"]
    rel_gain = (acc / target_acc - 1.0) * 100.0
    err_red = ((1.0 - target_acc) - (1.0 - acc)) / (1.0 - target_acc) * 100.0
    res = {
        "label": label,
        "params": params,
        "objective": "pure_mlm_15pct_adamw_cosine",
        "train_seconds": round(elapsed, 2),
        "tokens_seen": toks,
        "epochs": round(toks / len(full_ids), 2),
        "guards": {"init": guard_init},
        "blimp_pll": blimp_p,
        "hf_target_macro_acc": target_acc,
        "pll_rel_acc_gain_pct": round(rel_gain, 2),
        "pll_err_reduction_pct": round(err_red, 2),
        "beat_20pct_rel_acc": bool(acc >= target_acc * 1.20),
        "curve": curve,
    }
    (OUT_DIR / f"{label}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[{label}] DONE PLL_BLiMP={acc*100:.2f}% (HF={target_acc*100:.2f}%, rel_gain={rel_gain:+.2f}%, "
          f"err_red={err_red:+.2f}%) | BEAT_20PCT={res['beat_20pct_rel_acc']}", flush=True)
    return res


def main():
    mc = ModelConfig(
        arch_type="standard", vocab_size=16385, d_model=384, n_layer=6, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="swiglu", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=False,
        value_residual=False, x0_residual=False, unet_skips=False, dropout=0.10, dtype="bfloat16",
    )
    run_mlm_babylm("v7_screen_mlm_6L384_adamw_600s", mc, budget_s=600.0, lr=1.5e-3, wd=0.05)


if __name__ == "__main__":
    main()
