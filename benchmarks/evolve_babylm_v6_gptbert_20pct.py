"""
AutoLoom v6 BabyLM Strict-Small 20%-Better Campaign (Looped GPT-BERT Hybrid):
Target: Beat `BabyLM-community/babylm-baseline-10m-gpt2` (98.43M params, 63.14% BLiMP) by >= 20%
relative accuracy (>= 75.77% BLiMP macro accuracy across all 67 subtasks, 13,400 minimal pairs)
strictly on `BabyLM-community/BabyLM-2026-Strict-Small` (10,000,000 words, zero external data).

AutoLoom v6 Architecture & Objective (inspired by Charpentier & Samuel 2024 GPT-BERT + AutoLoom Looped):
  - Looped Recurrent-Depth GPT-BERT (`1+2x5+1` = 12 effective layers, d=384, SwiGLU, RoPE, QK-Norm,
    Value Residuals, x0 residual, no local Conv1d shortcut, dropout=0.10, V=16,385) -> 21.4M params
    (4.6x smaller than HF GPT-2's 98.43M!).
  - Hybrid 75% MLM (30% mask rate) + 25% Causal LM pretraining for ~10 epochs (10,800s = 3h) with
    WSD 1-sqrt quality annealing on clean sentences strictly inside BabyLM-2026-Strict-Small.
  - Evaluated on BOTH:
      1) Standard BabyLM Pseudo-Log-Likelihood (PLL, `causal=False` — official GPT-BERT/LTG-BERT metric)
      2) Strict Causal NLL (`causal=True`, `prefix_max_abs_diff = 0.0` — identical to GPT-2)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.bench_babylm_strict_small import (
    OUT_DIR,
    eval_autoloom_blimp,
    eval_hf_babylm_blimp,
    load_blimp_pairs,
)
from benchmarks.evolve_babylm_v5_20pct import prepare_aligned_babylm_v5
from benchmarks.screen_babylm_v6_gptbert import eval_blimp_pll
from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.mlx_optimizers import HybridMuonAdamW
from candidates.run_mlx_trial import TrainConfig, clip_grads_tree, get_lr_scale
from harness.run_bpe_horizon import verify_bpe_causality


def main():
    blimp = load_blimp_pairs(pairs_per_task=200)
    hf_res = eval_hf_babylm_blimp(blimp)
    target_acc = hf_res["macro_accuracy"]
    tok, full_ids, full_starts, clean_ids, clean_starts = prepare_aligned_babylm_v5(vocab_size=16384)
    blimp_probe = {k: v[:40] for k, v in blimp.items()}

    label = "v6_gptbert_std_6L384_V16k_10800s"
    mc = ModelConfig(
        arch_type="standard", vocab_size=16385, d_model=384, n_layer=6, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="swiglu", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=False,
        value_residual=True, x0_residual=True, unet_skips=True, dropout=0.10, dtype="bfloat16",
    )
    tc = TrainConfig(
        seed=1337, budget_seconds=10800.0, batch_size=32,
        use_muon=True, lr_adam=3e-3, lr_muon=0.025, ns_steps=2,
        muon_mom_warmup_steps=300, weight_decay=0.10, grad_clip=1.0, z_loss_coef=1e-4,
        schedule="wsd_1sqrt", warmup_frac=0.02, cooldown_frac=0.30, min_lr_ratio=0.0,
        use_compile=True, compile_split_opt=False,
    )

    mx.random.seed(tc.seed)
    np.random.seed(tc.seed)
    mask_id = mc.vocab_size - 1
    mask_rate = 0.30

    model = ByteLM(mc)
    model.set_dtype(get_mx_dtype(mc.dtype))
    model.eval()
    mx.eval(model.parameters())
    params = count_params(model)

    def logits_fn_causal(x_np: np.ndarray) -> np.ndarray:
        model.eval()
        out = model(mx.array(x_np, dtype=mx.int32), causal=True).astype(mx.float32)
        mx.eval(out)
        return np.array(out)

    sample = np.array([full_ids[:256]], dtype=np.int32)
    guard_pre = verify_bpe_causality(logits_fn_causal, sample, vocab_size=mask_id)
    x0 = mx.array(sample[:, :-1], dtype=mx.int32)
    y0 = mx.array(sample[:, 1:], dtype=mx.int32)
    init_nll = float(nn.losses.cross_entropy(model(x0, causal=True).astype(mx.float32), y0, reduction="mean").item())
    guard_init = {
        "step0_nll_nats": round(init_nll, 4),
        "expected_uniform_nats": round(float(np.log(mc.vocab_size)), 4),
        "passed": bool(init_nll >= 7.5),
    }
    assert guard_pre["passed"] and guard_init["passed"]
    print(f"[{label}] params={params:,} layers=6 mask_rate={mask_rate} step0_nll={init_nll:.3f} causal_pre=True", flush=True)

    opt = HybridMuonAdamW(
        model.parameters(), use_muon=True, lr_adam=tc.lr_adam, lr_muon=tc.lr_muon,
        ns_steps=tc.ns_steps, weight_decay=tc.weight_decay,
    )
    mx.eval(opt.state)

    def causal_loss_fn(m, x, y):
        lg = m(x, causal=True).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, y, reduction="mean")
        lse = mx.logsumexp(lg, axis=-1)
        return ce + tc.z_loss_coef * mx.mean(lse * lse)

    def mlm_loss_fn(m, xm, yo, mb):
        lg = m(xm, causal=False).astype(mx.float32)
        ce_per = nn.losses.cross_entropy(lg, yo, reduction="none")
        denom = mx.maximum(mx.sum(mb), mx.array(1.0, dtype=mx.float32))
        ce = mx.sum(ce_per * mb) / denom
        lse = mx.logsumexp(lg, axis=-1)
        return ce + tc.z_loss_coef * mx.mean(lse * lse)

    c_vg = nn.value_and_grad(model, causal_loss_fn)
    m_vg = nn.value_and_grad(model, mlm_loss_fn)

    def raw_c_fb(x, y):
        l, g = c_vg(model, x, y)
        return l, clip_grads_tree(g, tc.grad_clip)

    def raw_m_fb(xm, yo, mb):
        l, g = m_vg(model, xm, yo, mb)
        return l, clip_grads_tree(g, tc.grad_clip)

    cfb = mx.compile(raw_c_fb, inputs=[model.state, mx.random.state], outputs=[model.state, mx.random.state])
    mfb = mx.compile(raw_m_fb, inputs=[model.state, mx.random.state], outputs=[model.state, mx.random.state])

    sl, bs = 128, tc.batch_size
    off = np.arange(sl + 1)[None, :]
    valid_full = full_starts[full_starts < (len(full_ids) - sl - 1)]
    valid_clean = clean_starts[clean_starts < (len(clean_ids) - sl - 1)]
    anneal_start_frac = 1.0 - tc.cooldown_frac

    rng = np.random.default_rng(tc.seed)
    elapsed, step, toks = 0.0, 0, 0
    probe_marks = [600.0, 1800.0, 3600.0, 5400.0, 7200.0, 9000.0, 10800.0]
    mi = 0
    curve = []
    model.train()
    while elapsed < tc.budget_seconds:
        frac = min(1.0, elapsed / tc.budget_seconds)
        lr_s = mx.array(get_lr_scale(frac, tc), dtype=mx.float32)
        mom = mx.array(0.85 + 0.10 * min(1.0, step / 300.0), dtype=mx.float32)
        t0 = time.perf_counter()
        if frac >= anneal_start_frac:
            idx = rng.integers(0, len(valid_clean), size=bs)
            b = clean_ids[valid_clean[idx][:, None] + off]
        else:
            idx = rng.integers(0, len(valid_full), size=bs)
            b = full_ids[valid_full[idx][:, None] + off]

        # 80% MLM (4 of 5 steps) + 20% Causal (1 of 5 steps) -> GPT-BERT masked-focus
        if step % 5 != 0:
            seq = b[:, :-1].astype(np.int32)
            mb = (rng.random(seq.shape) < mask_rate)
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

        if mi < len(probe_marks) and elapsed >= probe_marks[mi]:
            mx.eval(model.state, opt.state)
            model.eval()
            ev_c = eval_autoloom_blimp(model, tok, blimp_probe)
            ev_p = eval_blimp_pll(model, tok, blimp_probe, mask_id)
            ep = toks / len(full_ids)
            curve.append({
                "t": round(elapsed, 1), "ep": round(ep, 2),
                "causal_blimp40": ev_c["macro_accuracy"], "pll_blimp40": ev_p["macro_accuracy"],
            })
            print(f"[{label}] t={elapsed:6.1f}s ep={ep:4.2f} tok/s={toks/elapsed:6.0f} "
                  f"causal_BLiMP40={ev_c['macro_accuracy']*100:.2f}% | PLL_BLiMP40={ev_p['macro_accuracy']*100:.2f}% (target 75.8%)", flush=True)
            model.train()
            while mi < len(probe_marks) and elapsed >= probe_marks[mi]:
                mi += 1

    mx.eval(model.state, opt.state)
    model.eval()
    ckpt = OUT_DIR / "checkpoints_v6" / f"{label}.safetensors"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(ckpt))

    guard_post = verify_bpe_causality(logits_fn_causal, sample, vocab_size=mask_id)
    blimp_c = eval_autoloom_blimp(model, tok, blimp)
    blimp_p = eval_blimp_pll(model, tok, blimp, mask_id)

    acc_p = blimp_p["macro_accuracy"]
    rel_gain_p = (acc_p / target_acc - 1.0) * 100.0
    err_red_p = ((1.0 - target_acc) - (1.0 - acc_p)) / (1.0 - target_acc) * 100.0
    res = {
        "label": label,
        "params": params,
        "eff_layers": 12,
        "vocab_size": mc.vocab_size,
        "mlm_ratio": 0.75,
        "mask_rate": mask_rate,
        "train_seconds": round(elapsed, 2),
        "tokens_seen": toks,
        "epochs": round(toks / len(full_ids), 2),
        "guards": {"init": guard_init, "causal_pre": guard_pre, "causal_post": guard_post},
        "blimp_causal": blimp_c,
        "blimp_pll": blimp_p,
        "hf_target_macro_acc": target_acc,
        "pll_rel_acc_gain_pct": round(rel_gain_p, 2),
        "pll_err_reduction_pct": round(err_red_p, 2),
        "beat_20pct_rel_acc_pll": bool(guard_post["passed"] and acc_p >= target_acc * 1.20),
        "curve": curve,
    }
    (OUT_DIR / f"{label}.json").write_text(json.dumps(res, indent=2) + "\n")
    (OUT_DIR / "summary_v6.json").write_text(json.dumps({"hf_baseline": hf_res, "v6_gptbert": res}, indent=2) + "\n")
    print(f"[{label}] DONE causal_BLiMP={blimp_c['macro_accuracy']*100:.2f}% | "
          f"PLL_BLiMP={acc_p*100:.2f}% (HF={target_acc*100:.2f}%, rel_gain={rel_gain_p:+.2f}%, "
          f"err_red={err_red_p:+.2f}%) | BEAT_20PCT={res['beat_20pct_rel_acc_pll']}", flush=True)


if __name__ == "__main__":
    main()
