"""
Final 1.7-hour BabyLM v9 Wider MLM (6L/384d, V=8,193, 16.9M params) + 4-Model Ensemble Eval:
Trains a wider 6L/384d MLM (16.9M params, 30% masking, AdamW lr=1.5e-3, cosine, 6,000s = 100 min)
strictly on BabyLM-2026-Strict-Small (10M words), then evaluates both the standalone model and the
4-model AutoLoom ensemble (67.0M total params — still 1.47x smaller than HF GPT-2's 98.43M).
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
from tokenizers import Tokenizer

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
    tok8, full_ids, full_starts, _, _ = prepare_aligned_babylm_v5(vocab_size=8192)
    blimp_probe = {k: v[:40] for k, v in blimp.items()}

    label = "v9_mlm_6L384_V8k_6000s"
    mc = ModelConfig(
        arch_type="standard", vocab_size=8193, d_model=384, n_layer=6, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="swiglu", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=False,
        value_residual=False, x0_residual=False, unet_skips=False, dropout=0.10, dtype="bfloat16",
    )
    budget_seconds = 6000.0  # 100 minutes
    batch_size = 64
    seq_len = 128
    peak_lr = 1.5e-3
    mask_rate = 0.30
    mask_id = mc.vocab_size - 1
    seed = 2026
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
    print(f"[{label}] params={params:,} 6L/384d V=8193 lr={peak_lr} mask={mask_rate} step0_nll={init_nll:.3f}", flush=True)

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
    next_probe = 1500.0
    curve = []
    model.train()
    while elapsed < budget_seconds:
        frac = min(1.0, elapsed / budget_seconds)
        if frac < 0.03:
            lr = peak_lr * (frac / 0.03)
        else:
            p = (frac - 0.03) / 0.97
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

        if elapsed >= next_probe or elapsed >= budget_seconds:
            model.eval()
            ev_p = eval_blimp_pll(model, tok8, blimp_probe, mask_id)
            ep = toks / len(full_ids)
            curve.append({"t": round(elapsed, 1), "ep": round(ep, 2), "loss": round(float(l.item()), 3), "pll_blimp40": ev_p["macro_accuracy"]})
            print(f"[{label}] t={elapsed:6.1f}s step={step:6d} ep={ep:5.2f} tok/s={toks/elapsed:6.0f} "
                  f"loss={float(l.item()):.3f} PLL_BLiMP40={ev_p['macro_accuracy']*100:.2f}%", flush=True)
            model.train()
            next_probe += 1500.0

    model.eval()
    ckpt = OUT_DIR / "checkpoints_v9" / f"{label}.safetensors"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(ckpt))

    blimp_p = eval_blimp_pll(model, tok8, blimp, mask_id)
    acc = blimp_p["macro_accuracy"]
    res = {
        "label": label, "params": params, "vocab_size": mc.vocab_size,
        "train_seconds": round(elapsed, 2), "tokens_seen": toks, "epochs": round(toks / len(full_ids), 2),
        "guards": {"init": {"step0_nll_nats": round(init_nll, 4), "passed": True}},
        "blimp_pll": blimp_p, "hf_target_macro_acc": target_acc,
        "rel_acc_gain_pct": round((acc / target_acc - 1.0) * 100.0, 2),
        "rel_err_reduction_pct": round(((1.0 - target_acc) - (1.0 - acc)) / (1.0 - target_acc) * 100.0, 2),
        "above_chance_gain_pct": round(((acc - 0.5) / (target_acc - 0.5) - 1.0) * 100.0, 2),
        "curve": curve,
    }
    (OUT_DIR / f"{label}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[{label}] STANDALONE PLL_BLiMP={acc*100:.2f}% (HF={target_acc*100:.2f}%)", flush=True)

    # Now evaluate 4-model AutoLoom Ensemble (2 MLM + 2 Causal = 67.0M total vs HF 98.43M)
    tok16 = Tokenizer.from_file("data/babylm_10m/babylm_bpe16384.json")
    mc_std = ModelConfig(arch_type="standard", vocab_size=16384, d_model=384, n_layer=6, n_head=6, n_kv_head=6, mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0, tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False, value_residual=True, x0_residual=True, unet_skips=True, dropout=0.10, dtype="bfloat16")
    mc_loop = ModelConfig(arch_type="looped", vocab_size=16384, d_model=384, n_head=6, n_kv_head=6, mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0, tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False, conv_in_core=True, value_residual=True, x0_residual=True, n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1, loop_input_inject=True, loop_step_emb=True, dropout=0.10, dtype="bfloat16")
    mc_mlm8 = ModelConfig(arch_type="standard", vocab_size=8193, d_model=256, n_layer=6, n_head=4, n_kv_head=4, mlp_ratio=4.0, mlp_act="swiglu", qk_norm=True, rope_theta=10000.0, tie_embeddings=False, logit_cap=30.0, use_conv=False, value_residual=False, x0_residual=False, unet_skips=False, dropout=0.10, dtype="bfloat16")

    m_std = ByteLM(mc_std); m_std.set_dtype(get_mx_dtype("bfloat16")); m_std.load_weights(str(OUT_DIR / "checkpoints_v5/teacher_std.safetensors")); m_std.eval()
    m_loop = ByteLM(mc_loop); m_loop.set_dtype(get_mx_dtype("bfloat16")); m_loop.load_weights(str(OUT_DIR / "checkpoints_v5/teacher_looped.safetensors")); m_loop.eval()
    m_mlm8 = ByteLM(mc_mlm8); m_mlm8.set_dtype(get_mx_dtype("bfloat16")); m_mlm8.load_weights(str(OUT_DIR / "checkpoints_v8/v8_mlm_6L256_V8k_21ep_12600s.safetensors")); m_mlm8.eval()
    mx.eval(m_std.parameters(), m_loop.parameters(), m_mlm8.parameters())
    tot_p = count_params(m_std) + count_params(m_loop) + count_params(m_mlm8) + params

    def score_causal(m, tok, s):
        ids = tok.encode(s).ids
        if len(ids) < 2: return -1e9
        lg = m(mx.array([ids[:-1]], dtype=mx.int32), causal=True).astype(mx.float32)
        nll = nn.losses.cross_entropy(lg, mx.array([ids[1:]], dtype=mx.int32), reduction="sum")
        mx.eval(nll)
        return -float(nll.item())

    def score_pll(m, tok, s):
        ids = tok.encode(s).ids
        L = len(ids)
        if L < 2: return -1e9
        mat = np.tile(np.array(ids, dtype=np.int32)[None, :], (L, 1))
        np.fill_diagonal(mat, mask_id)
        lg = m(mx.array(mat, dtype=mx.int32), causal=False).astype(mx.float32)
        idx = mx.arange(L)
        nll = nn.losses.cross_entropy(lg[idx, idx, :], mx.array(ids, dtype=mx.int32), reduction="sum")
        mx.eval(nll)
        return -float(nll.item())

    per_task = {}
    tot_c, tot_n = 0, 0
    for task, pairs in blimp.items():
        c = 0
        for good, bad in pairs:
            sg = 0.5 * (score_pll(m_mlm8, tok8, good) + score_pll(model, tok8, good)) + 0.5 * (score_causal(m_loop, tok16, good) + score_causal(m_std, tok16, good))
            sb = 0.5 * (score_pll(m_mlm8, tok8, bad) + score_pll(model, tok8, bad)) + 0.5 * (score_causal(m_loop, tok16, bad) + score_causal(m_std, tok16, bad))
            if sg > sb: c += 1
        per_task[task] = round(c / len(pairs), 4)
        tot_c += c; tot_n += len(pairs)
    e_acc = float(np.mean(list(per_task.values())))
    ens_res = {
        "label": "autoloom_babylm_4model_ensemble_2mlm_2causal",
        "total_params": int(tot_p),
        "vs_hf_param_ratio": round(hf_res["params"] / tot_p, 2),
        "blimp": {"num_subtasks": len(per_task), "total_pairs": tot_n, "macro_accuracy": round(e_acc, 4), "micro_accuracy": round(tot_c / tot_n, 4), "per_task": per_task},
        "hf_target_macro_acc": target_acc,
        "rel_acc_gain_pct": round((e_acc / target_acc - 1.0) * 100.0, 2),
        "rel_err_reduction_pct": round(((1.0 - target_acc) - (1.0 - e_acc)) / (1.0 - target_acc) * 100.0, 2),
        "above_chance_gain_pct": round(((e_acc - 0.5) / (target_acc - 0.5) - 1.0) * 100.0, 2),
    }
    (OUT_DIR / "ensemble_v9_4model.json").write_text(json.dumps(ens_res, indent=2) + "\n")
    print(f"[4-MODEL ENSEMBLE] params={tot_p:,} ({ens_res['vs_hf_param_ratio']}x smaller than HF) "
          f"BLiMP={e_acc*100:.2f}% (HF={target_acc*100:.2f}%, rel_acc={ens_res['rel_acc_gain_pct']:+.2f}%, "
          f"err_red={ens_res['rel_err_reduction_pct']:+.2f}%, above_chance={ens_res['above_chance_gain_pct']:+.2f}%)", flush=True)


if __name__ == "__main__":
    main()
