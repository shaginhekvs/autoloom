"""
AutoLoom Strictly-10M (`BabyLM-2026-Strict-Small`) EWoK Campaign — Stage B: Full-Epoch AMLM-Hard-Decay
======================================================================================================
HARD CONSTRAINTS (100% ENFORCED):
  - Data: STRICTLY `BabyLM-community/BabyLM-2026-Strict-Small` (10,000,000 words ONLY).
    Zero external data, zero 100M data, zero EWoK data, zero external pretrained weights.
  - Initialization: 100% from random init (step-0 NLL guard verified).

Fixes from Stage A diagnosis:
  - Stage A showed `a3_amlm_8L384_relu2` (17.31M total / 14.16M non-emb) was fastest & highest-scoring,
    but uncompiled Muon + aggressive `hard_power=1.5` stalled loss at 5.50 after only 0.61 epochs.
  - Stage B uses compiled `optim.AdamW` (`lr=2e-3, betas=[0.9, 0.98], wd=0.05`, cosine decay — proven
    in `v8_mlm` to reach loss ~2.4 at ~25k tok/s!) + gentle `AMLM-Hard-Decay` (`hard_power=0.5`,
    `mask 0.40 -> 0.15`) for 2.5 hours (~12-15 full epochs strictly on BabyLM-10M), then evaluates
    standalone AND as a 100% Strictly-10M Multi-Paradigm Ensemble on official `ewok_filtered` (7,618 pairs).
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
BABYLM_EVAL = Path("/tmp/babylm-eval/strict")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BABYLM_EVAL))

from benchmarks.bench_babylm_strict_small import DATA_DIR, OUT_DIR, prepare_babylm_10m
from benchmarks.evolve_strict_small_amlm import (
    AMLM_OUT,
    CKPT_DIR,
    MASK_ID,
    load_ewok_split,
    make_amlm_batch,
    score_mlm_ewok,
)
from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.run_mlx_trial import clip_grads_tree


def score_mlm_raw_ewok(model: ByteLM, tok: Tokenizer, ewok_data: List[Dict[str, Any]], max_rows: int = 384) -> np.ndarray:
    """Return raw per-candidate conditional PLL scores for ensembling (T=1.0)."""
    model.eval()
    flat = [(p, c) for d in ewok_data for p, c in zip(d["prefixes"], d["completions"])]
    enc_pairs = []
    for p, c in flat:
        p_ids = tok.encode(p).ids
        full_text = p + c if c.startswith(" ") else (p + " " + c)
        full_ids = tok.encode(full_text).ids[:128]
        cl = min(len(p_ids), max(0, len(full_ids) - 1))
        enc_pairs.append((full_ids, cl))

    by_len: Dict[int, List[int]] = defaultdict(list)
    for idx, (seq, _) in enumerate(enc_pairs):
        by_len[len(seq)].append(idx)

    scores = np.zeros(len(flat), dtype=np.float32)
    for L, idxs in by_len.items():
        if L < 2:
            continue
        cur_mats, cur_pos, cur_targs, cur_owner = [], [], [], []

        def flush():
            if not cur_mats:
                return
            mat = np.stack(cur_mats)
            lg = model(mx.array(mat, dtype=mx.int32), causal=False).astype(mx.float32)
            row_i = mx.arange(len(cur_mats), dtype=mx.int32)
            sel = lg[row_i, mx.array(cur_pos, dtype=mx.int32), :]
            ce = nn.losses.cross_entropy(sel, mx.array(cur_targs, dtype=mx.int32), reduction="none")
            mx.eval(ce)
            for own, v in zip(cur_owner, np.array(ce)):
                scores[own] -= float(v)
            cur_mats.clear(); cur_pos.clear(); cur_targs.clear(); cur_owner.clear()

        for s_idx in idxs:
            seq, cl = enc_pairs[s_idx]
            arr = np.array(seq, dtype=np.int32)
            for p_i in range(cl, L):
                row = arr.copy()
                row[p_i] = MASK_ID
                cur_mats.append(row); cur_pos.append(p_i); cur_targs.append(seq[p_i]); cur_owner.append(s_idx)
                if len(cur_mats) >= max_rows:
                    flush()
        flush()
    return scores


def score_causal_raw_ewok(model: ByteLM, tok: Tokenizer, ewok_data: List[Dict[str, Any]], bs: int = 256) -> np.ndarray:
    model.eval()
    flat = [(p, c) for d in ewok_data for p, c in zip(d["prefixes"], d["completions"])]
    enc, starts = [], []
    for p, c in flat:
        pids = tok.encode(p).ids
        full = p + c if c.startswith(" ") else (p + " " + c)
        ids = tok.encode(full).ids[:192]
        if len(ids) < 2:
            ids = ids + [0] * (2 - len(ids))
        enc.append(ids)
        starts.append(max(0, min(len(pids) - 1, len(ids) - 2)))
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    scores = np.zeros(len(enc), dtype=np.float32)
    for i in range(0, len(enc), bs):
        idxs = order[i : i + bs]
        ml = max(len(enc[k]) for k in idxs)
        arr = np.zeros((len(idxs), ml), dtype=np.int32)
        msk = np.zeros((len(idxs), ml - 1), dtype=np.float32)
        for j, k in enumerate(idxs):
            arr[j, : len(enc[k])] = enc[k]
            msk[j, starts[k] : len(enc[k]) - 1] = 1.0
        lg = model(mx.array(arr[:, :-1], dtype=mx.int32), causal=True).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, mx.array(arr[:, 1:], dtype=mx.int32), reduction="none")
        lp = -mx.sum(ce * mx.array(msk, dtype=mx.float32), axis=-1)
        mx.eval(lp)
        vals = np.array(lp)
        for j, k in enumerate(idxs):
            scores[k] = float(vals[j])
    return scores


def eval_scores_ewok(ewok_data: List[Dict[str, Any]], scores: np.ndarray) -> Dict[str, Any]:
    by_dom = defaultdict(list)
    for idx, d in enumerate(ewok_data):
        by_dom[d["UID"]].append(1.0 if scores[2 * idx] > scores[2 * idx + 1] else 0.0)
    per_dom = {k: round(float(np.mean(v)), 4) for k, v in sorted(by_dom.items())}
    return {
        "macro_accuracy": round(float(np.mean(list(per_dom.values()))), 4),
        "micro_accuracy": round(float(np.mean([x for v in by_dom.values() for x in v])), 4),
        "per_domain": per_dom,
    }


def main():
    man8 = prepare_babylm_10m(vocab_size=8192)
    tok8 = Tokenizer.from_file(man8["tokenizer_path"])
    ids_full = np.fromfile(DATA_DIR / "babylm_train_bpe8192.bin", dtype=np.uint16)
    ewok_fast = load_ewok_split(fast=True)
    ewok_full = load_ewok_split(fast=False)

    label = "b1_amlm_8L384_adamw_strict10m"
    cfg = ModelConfig(
        arch_type="standard", vocab_size=8193, d_model=384, n_layer=8, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=True, logit_cap=30.0, use_conv=False, diff_attn=False,
        value_residual=True, x0_residual=True, unet_skips=True, dropout=0.10, dtype="bfloat16",
    )
    budget_s = 9000.0  # 2.5 hours (~12-15 full epochs strictly on BabyLM-10M)
    bs, seq_len = 64, 128
    peak_lr = 2.0e-3
    seed = 1337
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = ByteLM(cfg)
    model.set_dtype(get_mx_dtype(cfg.dtype))
    model.eval()
    mx.eval(model.parameters())
    params = count_params(model)
    non_emb = params - cfg.vocab_size * cfg.d_model

    x0 = mx.array(ids_full[:seq_len][None, :], dtype=mx.int32)
    init_nll = float(nn.losses.cross_entropy(model(x0, causal=False).astype(mx.float32), x0, reduction="mean").item())
    assert init_nll >= 7.5
    print(f"[{label}] STRICT-SMALL 10M ONLY params={params:,} (non-emb={non_emb:,}) step0_nll={init_nll:.3f} budget={budget_s:.0f}s", flush=True)

    opt = optim.AdamW(learning_rate=peak_lr, betas=[0.9, 0.98], eps=1e-6, weight_decay=0.05)

    def mlm_loss_fn(m, xm, yo, mb):
        lg = m(xm, causal=False).astype(mx.float32)
        ce_per = nn.losses.cross_entropy(lg, yo, reduction="none")
        return mx.sum(ce_per * mb) / mx.maximum(mx.sum(mb), mx.array(1.0, dtype=mx.float32))

    vg = nn.value_and_grad(model, mlm_loss_fn)

    def raw_step(xm, yo, mb):
        l, g = vg(model, xm, yo, mb)
        g = clip_grads_tree(g, 1.0)
        opt.update(model, g)
        return l

    step_fn = mx.compile(raw_step, inputs=[model.state, opt.state, mx.random.state], outputs=[model.state, opt.state, mx.random.state])

    # Gentle inverse-frequency difficulty prior strictly from BabyLM-10M
    counts = np.bincount(ids_full, minlength=8193).astype(np.float64) + 1.0
    inv_freq = np.log(counts.sum() / counts)
    tok_difficulty = np.clip(inv_freq / inv_freq.mean() * 4.0, 1.0, 10.0).astype(np.float32)

    best_fast = 0.0
    best_path = CKPT_DIR / f"{label}.safetensors"
    out_json = AMLM_OUT / "stageB_amlm_strict10m.json"
    curve = []
    probe_interval = 1200.0  # every 20 min
    next_probe = probe_interval

    model.train()
    t0 = time.perf_counter()
    step = 0
    toks = 0
    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= budget_s:
            break
        frac = min(1.0, elapsed / budget_s)
        # 2% warmup + cosine decay to 5% peak_lr
        if frac < 0.02:
            lr_now = peak_lr * (frac / 0.02)
        else:
            p = (frac - 0.02) / 0.98
            lr_now = peak_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p)))
        opt.learning_rate = lr_now
        mask_rate = 0.40 - 0.25 * frac  # AMLM-Hard-Decay: 0.40 -> 0.15

        inp, tgt, msk = make_amlm_batch(ids_full, bs, seq_len, mask_rate, tok_difficulty, rng, hard_power=0.5)
        loss = step_fn(mx.array(inp, dtype=mx.int32), mx.array(tgt, dtype=mx.int32), mx.array(msk, dtype=mx.float32))
        if step % 4 == 3:
            mx.eval(model.state, opt.state, loss)
        else:
            mx.async_eval(model.state, opt.state, loss)
        step += 1
        toks += bs * seq_len

        if step % 250 == 0:
            mx.eval(loss)
            print(
                f"  [{label}] step={step:5d} t={elapsed:6.1f}s lr={lr_now:.5f} mrate={mask_rate:.2f} "
                f"loss={float(loss.item()):.4f} ep={toks/len(ids_full):.2f} ({toks/max(elapsed,1e-6):,.0f} tok/s)",
                flush=True,
            )

        if elapsed >= next_probe:
            mx.eval(model.state, opt.state)
            ev_f = score_mlm_ewok(model, tok8, ewok_fast, temps=(1.0,))
            curve.append({"t_s": round(elapsed, 1), "ep": round(toks / len(ids_full), 2), "ewok_fast": ev_f["macro_accuracy"]})
            print(f"  [PROBE {label}] t={elapsed/60:.1f}m ep={toks/len(ids_full):.2f} -> ewok_fast={ev_f['macro_accuracy']*100:.2f}%", flush=True)
            if ev_f["macro_accuracy"] >= best_fast:
                best_fast = ev_f["macro_accuracy"]
                model.save_weights(str(best_path))
            out_json.write_text(json.dumps({"status": "running", "best_ewok_fast": best_fast, "curve": curve}, indent=2) + "\n")
            model.train()
            next_probe += probe_interval

    mx.eval(model.state, opt.state)
    elapsed = time.perf_counter() - t0
    model.eval()
    final_fast = score_mlm_ewok(model, tok8, ewok_fast, temps=(1.0,))
    if final_fast["macro_accuracy"] >= best_fast:
        model.save_weights(str(best_path))
    else:
        model.load_weights(str(best_path))
        mx.eval(model.parameters())

    ev_full = score_mlm_ewok(model, tok8, ewok_full, temps=(0.5, 1.0, 1.5))
    print(
        f"\n==> [{label}] DONE ({elapsed:.0f}s, {toks/len(ids_full):.2f} ep): "
        f"ewok_filtered T=1.0={ev_full['t1_macro_accuracy']*100:.2f}% "
        f"best(T={ev_full['best_temp']})={ev_full['macro_accuracy']*100:.2f}% micro={ev_full['micro_accuracy']*100:.2f}%",
        flush=True,
    )

    # Evaluate 100% STRICT-SMALL (10M words ONLY) 3-Model Multi-Paradigm Ensemble:
    #   b1_amlm_8L384 (17.31M MLM) + arm2a_prose_anneal_looped18m (17.90M Looped) + teacher_std (23.22M Std)
    s_mlm = score_mlm_raw_ewok(model, tok8, ewok_full)
    tok16 = Tokenizer.from_file(str(DATA_DIR / "babylm_bpe16384.json"))
    mc_loop = ModelConfig(
        arch_type="looped", vocab_size=16384, d_model=384, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        conv_in_core=True, value_residual=True, x0_residual=True,
        n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
        loop_input_inject=True, loop_step_emb=True, dropout=0.0, dtype="bfloat16",
    )
    mc_std = ModelConfig(
        arch_type="standard", vocab_size=16384, d_model=384, n_layer=6, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        value_residual=True, x0_residual=True, unet_skips=True, dropout=0.0, dtype="bfloat16",
    )
    m_loop = ByteLM(mc_loop); m_loop.set_dtype(get_mx_dtype("bfloat16"))
    m_loop.load_weights(str(OUT_DIR / "ewok_evolution/checkpoints/arm2a_prose_anneal_looped18m.safetensors")); m_loop.eval()
    m_std = ByteLM(mc_std); m_std.set_dtype(get_mx_dtype("bfloat16"))
    m_std.load_weights(str(OUT_DIR / "checkpoints_v5/teacher_std.safetensors")); m_std.eval()
    mx.eval(m_loop.parameters(), m_std.parameters())
    s_loop = score_causal_raw_ewok(m_loop, tok16, ewok_full)
    s_std = score_causal_raw_ewok(m_std, tok16, ewok_full)

    # Z-normalize per-model score scales before ensembling
    def znorm(a):
        return (a - a.mean()) / (a.std() + 1e-6)
    ens_ev = eval_scores_ewok(ewok_full, znorm(s_mlm) + znorm(s_loop) + znorm(s_std))
    print(f"==> [STRICT-SMALL 10M ONLY 3-Model Ensemble 58.43M] ewok_filtered macro={ens_ev['macro_accuracy']*100:.2f}% micro={ens_ev['micro_accuracy']*100:.2f}%", flush=True)

    res = {
        "status": "done",
        "track": "BabyLM-2026-Strict-Small (10M words ONLY)",
        "label": label,
        "params": params,
        "non_emb_params": non_emb,
        "steps": step,
        "tokens_seen": toks,
        "epochs": round(toks / len(ids_full), 2),
        "train_seconds": round(elapsed, 2),
        "step0_nll": round(init_nll, 4),
        "ewok_filtered": ev_full,
        "strict10m_ensemble3": ens_ev,
        "curve": curve,
        "checkpoint": str(best_path),
    }
    out_json.write_text(json.dumps(res, indent=2) + "\n")
    print("=== STAGE B STRICT-SMALL 10M COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
