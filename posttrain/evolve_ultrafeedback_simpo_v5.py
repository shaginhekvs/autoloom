"""
Track 2 (v5) — Margin-Filtered Full-Context (L=512) LS-SimPO + Weight EMA
Starting from our `v4_looped_18M_L384_ema_1200s_best.safetensors` checkpoint
(17.90M params — 7.5x smaller than SmolLM2-135M-Instruct, 100% from-scratch AutoLoom lineage).

Key Data-Centric Discovery:
  - Inspecting `HuggingFaceH4/ultrafeedback_binarized` (`train_prefs`) reveals thousands of
    zero-margin ties (e.g., row 0 has `score_chosen=8.5, score_rejected=8.5`) that inject
    pure label noise into preference gradients.
  - v5 filters `train_prefs` (excluding the 500 `dev_prefs` tail) strictly to high-signal
    pairs (`score_chosen - score_rejected >= 1.0`), weights each pair by normalized score gap
    `w = clip((score_chosen - score_rejected) / 2.0, 0.5, 2.0)`, and matches the exact
    evaluation context length (`L=512`).
  - Strict leak-free model selection on `dev_prefs` (500 pairs); sealed `test_prefs` (500 pairs)
    evaluated ONCE at the end.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.run_mlx_trial import clip_grads_tree
from harness.run_bpe_horizon import verify_bpe_causality
from posttrain.evolve_ultrafeedback_simpo import eval_autoloom_ultrafeedback, format_prompt

OUT_DIR = ROOT / "research" / "posttrain-benchmarks" / "ultrafeedback"
DATA_DIR = ROOT / "data" / "posttrain"
TOK_PATH = ROOT / "data" / "babylm_10m" / "babylm_bpe16384.json"


def prepare_uf_filtered_L512(tok: Tokenizer, max_len: int = 512, min_gap: float = 1.0) -> Tuple[Dict[str, np.ndarray], List[Dict[str, str]], Dict[str, int]]:
    dev_pairs = json.loads((DATA_DIR / "uf_dev_500.json").read_text())
    cache = DATA_DIR / f"uf_train_gap{min_gap}_L{max_len}.npz"
    meta_cache = DATA_DIR / f"uf_train_gap{min_gap}_L{max_len}_meta.json"
    if cache.exists() and meta_cache.exists():
        d = np.load(cache)
        return {k: d[k] for k in d.files}, dev_pairs, json.loads(meta_cache.read_text())

    ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")
    raw_rows = []
    for row in ds:
        cm, rm = row["chosen"], row["rejected"]
        if len(cm) < 2 or len(rm) < 2:
            continue
        p = cm[0]["content"].strip()
        c = cm[-1]["content"].strip()
        r = rm[-1]["content"].strip()
        if len(p) >= 5 and len(c) >= 5 and len(r) >= 5:
            sc = float(row.get("score_chosen", 0.0) or 0.0)
            sr = float(row.get("score_rejected", 0.0) or 0.0)
            raw_rows.append({"prompt": p, "chosen": c, "rejected": r, "gap": sc - sr})

    train_rows = raw_rows[:-500]  # strictly exclude dev_prefs tail
    n_ties = sum(1 for x in train_rows if x["gap"] <= 0.0)
    n_low = sum(1 for x in train_rows if 0.0 < x["gap"] < min_gap)

    c_ids_l, c_m_l, r_ids_l, r_m_l, w_l = [], [], [], [], []
    for row in train_rows:
        if row["gap"] < min_gap:
            continue
        p_ids = tok.encode(format_prompt(row["prompt"])).ids
        if len(p_ids) > max_len // 2:
            p_ids = p_ids[: max_len // 2]
        c_r = tok.encode(row["chosen"] + "\n").ids[: max_len - len(p_ids)]
        r_r = tok.encode(row["rejected"] + "\n").ids[: max_len - len(p_ids)]
        if len(c_r) < 4 or len(r_r) < 4:
            continue

        def pad_one(p, r):
            seq = (p + r)[:max_len]
            n = len(seq)
            arr = np.zeros(max_len, dtype=np.int32)
            arr[:n] = seq
            m = np.zeros(max_len - 1, dtype=np.float32)
            m[len(p) - 1 : n - 1] = 1.0
            return arr, m

        ca, cm = pad_one(p_ids, c_r)
        ra, rm = pad_one(p_ids, r_r)
        c_ids_l.append(ca); c_m_l.append(cm)
        r_ids_l.append(ra); r_m_l.append(rm)
        w_l.append(min(2.0, max(0.5, row["gap"] / 2.0)))

    out = {
        "c_ids": np.stack(c_ids_l),
        "c_mask": np.stack(c_m_l),
        "r_ids": np.stack(r_ids_l),
        "r_mask": np.stack(r_m_l),
        "weights": np.array(w_l, dtype=np.float32),
    }
    meta = {
        "total_train_rows": len(train_rows),
        "zero_or_neg_ties": n_ties,
        "low_gap_below_1": n_low,
        "kept_high_signal_pairs": len(c_ids_l),
    }
    np.savez(cache, **out)
    meta_cache.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[UF-Filtered L={max_len}] total={meta['total_train_rows']:,} | ties={n_ties:,} | low_gap={n_low:,} | kept={meta['kept_high_signal_pairs']:,}", flush=True)
    return out, dev_pairs, meta


def main():
    baselines = json.loads((ROOT / "research" / "posttrain-benchmarks" / "hf_posttrain_baselines.json").read_text())
    hf_target_acc = baselines["ultrafeedback_500"]["smollm2_135m_instruct"]["pref_acc_length_norm"]
    mps_iso = json.loads((OUT_DIR / "pytorch_mps_dpo_speed.json").read_text())
    mps_135m = json.loads((OUT_DIR / "smollm2_135m_mps_dpo_speed.json").read_text())
    test_pairs = json.loads((DATA_DIR / "ultrafeedback_test_500.json").read_text())
    tok = Tokenizer.from_file(str(TOK_PATH))

    train_data, dev_pairs, filter_meta = prepare_uf_filtered_L512(tok, max_len=512, min_gap=1.0)

    mc_looped = ModelConfig(
        arch_type="looped", vocab_size=16384, d_model=384, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        conv_in_core=True, value_residual=True, x0_residual=True,
        n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
        loop_input_inject=True, loop_step_emb=True, dropout=0.15, dtype="bfloat16",
    )

    init_ckpt = OUT_DIR / "v4_looped_18M_L384_ema_1200s_best.safetensors"
    label = "v5_looped_18M_filtered_L512_ema_600s"

    mx.random.seed(777)
    np.random.seed(777)
    model = ByteLM(mc_looped)
    model.set_dtype(get_mx_dtype("bfloat16"))
    model.load_weights(str(init_ckpt))
    model.eval()
    mx.eval(model.parameters())
    params = count_params(model)

    ema_params = tree_map(lambda x: mx.array(x), model.parameters())
    mx.eval(ema_params)

    def logits_fn(x_np: np.ndarray) -> np.ndarray:
        model.eval()
        out = model(mx.array(x_np, dtype=mx.int32), causal=True).astype(mx.float32)
        mx.eval(out)
        return np.array(out)

    sample = train_data["c_ids"][:1, :128]
    guard_pre = verify_bpe_causality(logits_fn, sample, vocab_size=mc_looped.vocab_size)
    assert guard_pre["passed"]
    init_dev = eval_autoloom_ultrafeedback(model, tok, dev_pairs)
    print(f"\n[{label}] Resumed {init_ckpt.name} ({params:,} params, 7.5x smaller than SmolLM2-135M) | Init DevPrefAcc={init_dev['pref_acc_length_norm']*100:.2f}%", flush=True)

    lr = 4e-5
    beta, gamma, label_smooth = 3.0, 0.6, 0.03
    batch_size = 8
    ema_decay = 0.995
    budget_s = 600.0

    opt = optim.AdamW(learning_rate=lr, betas=[0.9, 0.95], weight_decay=0.10)
    opt.init(model.trainable_parameters())
    mx.eval(opt.state)

    def w_simpo_loss_fn(m, c_ids, c_mask, r_ids, r_mask, w):
        both = mx.concatenate([c_ids[:, :-1], r_ids[:, :-1]], axis=0)
        targets = mx.concatenate([c_ids[:, 1:], r_ids[:, 1:]], axis=0)
        masks = mx.concatenate([c_mask, r_mask], axis=0)
        lg = m(both, causal=True)
        ce = nn.losses.cross_entropy(lg, targets, reduction="none").astype(mx.float32)
        avg_nll = mx.sum(ce * masks, axis=-1) / mx.maximum(mx.sum(masks, axis=-1), mx.array(1.0, dtype=mx.float32))
        B = c_ids.shape[0]
        margin = beta * (avg_nll[B:] - avg_nll[:B]) - gamma
        per_pair = (1.0 - label_smooth) * nn.softplus(-margin) + label_smooth * nn.softplus(margin)
        return mx.sum(per_pair * w) / mx.maximum(mx.sum(w), mx.array(1.0, dtype=mx.float32))

    vg = nn.value_and_grad(model, w_simpo_loss_fn)

    def raw_fb(c_ids, c_mask, r_ids, r_mask, w):
        l, g = vg(model, c_ids, c_mask, r_ids, r_mask, w)
        return l, clip_grads_tree(g, 1.0)

    cfb = mx.compile(raw_fb, inputs=[model.state, mx.random.state], outputs=[model.state, mx.random.state])

    N = len(train_data["c_ids"])
    rng = np.random.default_rng(777)
    perm = rng.permutation(N)
    cursor = 0
    elapsed, step, pairs_seen = 0.0, 0, 0
    probe_marks = [120.0, 240.0, 360.0, 480.0, 600.0]
    mi = 0
    curve = []
    best_dev_acc = init_dev["pref_acc_length_norm"]
    best_ckpt = OUT_DIR / f"{label}_best.safetensors"
    model.save_weights(str(best_ckpt))

    model.train()
    while elapsed < budget_s:
        frac = min(1.0, elapsed / budget_s)
        opt.learning_rate = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        if cursor + batch_size > N:
            perm = rng.permutation(N)
            cursor = 0
        idx = perm[cursor : cursor + batch_size]
        cursor += batch_size

        t0 = time.perf_counter()
        l, g = cfb(
            mx.array(train_data["c_ids"][idx], dtype=mx.int32),
            mx.array(train_data["c_mask"][idx], dtype=mx.float32),
            mx.array(train_data["r_ids"][idx], dtype=mx.int32),
            mx.array(train_data["r_mask"][idx], dtype=mx.float32),
            mx.array(train_data["weights"][idx], dtype=mx.float32),
        )
        opt.update(model, g)
        ema_params = tree_map(lambda e, p: ema_decay * e + (1.0 - ema_decay) * p, ema_params, model.parameters())
        mx.eval(l, model.state, opt.state, ema_params)
        elapsed += time.perf_counter() - t0
        step += 1
        pairs_seen += batch_size

        if mi < len(probe_marks) and elapsed >= probe_marks[mi]:
            live_params = tree_map(lambda x: mx.array(x), model.parameters())
            model.update(ema_params)
            model.eval()
            ev_dev = eval_autoloom_ultrafeedback(model, tok, dev_pairs)
            pps = pairs_seen / elapsed
            curve.append({
                "t": round(elapsed, 1), "pairs_seen": pairs_seen, "pairs_per_sec": round(pps, 1),
                "loss": round(float(l.item()), 4), "dev_pref_acc": ev_dev["pref_acc_length_norm"],
                "dev_margin": ev_dev["mean_logp_margin"],
            })
            marker = ""
            if ev_dev["pref_acc_length_norm"] >= best_dev_acc:
                best_dev_acc = ev_dev["pref_acc_length_norm"]
                model.save_weights(str(best_ckpt))
                marker = " *BEST_DEV*"
            print(f"[{label}] t={elapsed:5.1f}s step={step:4d} pairs={pairs_seen:5,d} ({pps:5.1f} p/s = {pps/mps_135m['pairs_per_sec']:.1f}x 135M) "
                  f"loss={float(l.item()):.3f} EMA-DevPrefAcc={ev_dev['pref_acc_length_norm']*100:.2f}% margin={ev_dev['mean_logp_margin']:+.3f}{marker}", flush=True)
            model.update(live_params)
            mx.clear_cache()
            model.train()
            while mi < len(probe_marks) and elapsed >= probe_marks[mi]:
                mi += 1

    model.load_weights(str(best_ckpt))
    model.eval()
    mx.eval(model.parameters())
    guard_post = verify_bpe_causality(logits_fn, sample, vocab_size=mc_looped.vocab_size)
    sealed_test = eval_autoloom_ultrafeedback(model, tok, test_pairs)
    acc = sealed_test["pref_acc_length_norm"]
    pps = pairs_seen / elapsed
    rel_gain = (acc / hf_target_acc - 1.0) * 100.0
    err_red = ((1.0 - hf_target_acc) - (1.0 - acc)) / (1.0 - hf_target_acc) * 100.0
    res = {
        "label": label,
        "filter_meta": filter_meta,
        "params": params,
        "train_seconds_v5": round(elapsed, 2),
        "pairs_seen_v5": pairs_seen,
        "pairs_per_sec_L512": round(pps, 2),
        "speedup_vs_smollm2_135m_mps_dpo": round(pps / mps_135m["pairs_per_sec"], 2),
        "guards": {"causal_pre": guard_pre, "causal_post": guard_post},
        "best_dev_pref_acc": round(best_dev_acc, 4),
        "sealed_test_eval": sealed_test,
        "hf_smollm2_instruct_acc": hf_target_acc,
        "rel_acc_gain_pct": round(rel_gain, 2),
        "rel_err_reduction_pct": round(err_red, 2),
        "beat_20pct_rel_acc": bool(guard_post["passed"] and acc >= hf_target_acc * 1.20),
        "curve": curve,
    }
    (OUT_DIR / f"{label}.json").write_text(json.dumps(res, indent=2) + "\n")
    (OUT_DIR / "summary_track2_v5.json").write_text(json.dumps({
        "hf_smollm2_135m_instruct": baselines["ultrafeedback_500"]["smollm2_135m_instruct"],
        "pytorch_mps_iso_dpo_speed": mps_iso,
        "pytorch_mps_smollm2_135m_dpo_speed": mps_135m,
        "v5_looped_18M": res,
    }, indent=2) + "\n")
    print(f"\n[{label}] SEALED TEST PrefAcc={acc*100:.2f}% vs SmolLM2-135M-Instruct={hf_target_acc*100:.2f}% "
          f"(rel_gain={rel_gain:+.2f}%, err_red={err_red:+.2f}%) | BEAT_20PCT={res['beat_20pct_rel_acc']}", flush=True)


if __name__ == "__main__":
    main()
