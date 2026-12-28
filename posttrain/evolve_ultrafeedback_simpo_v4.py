"""
Track 2 (v4) — Full-Epoch Long-Context (L=384) LS-SimPO Continuation + Weight EMA
Starting strictly from our v3 checkpoints (which started from our from-scratch AutoLoom BabyLM bases):
  - `v3_looped_18M_ls_simpo_600s_best.safetensors` (17.90M params — 7.5x smaller than SmolLM2-135M-Instruct)
  - `v3_std_23M_ls_simpo_600s_best.safetensors`    (23.22M params — 5.8x smaller than SmolLM2-135M-Instruct)

Why v4?
  - In v3 (600s), both models saw only ~0.34 epochs at L=256 and were still climbing steeply
    (v3_std reached 64.60% DevPrefAcc at t=540s and 61.00% sealed test — just 2.84 pp shy of >=63.84%).
  - v4 extends context to L=384 (matching the L=512 eval distribution), runs 1,200s (~1 full epoch total),
    adds Exponential Moving Average (EMA, decay=0.995) over weights to eliminate preference-step noise,
    and evaluates strictly once on the sealed 500 test_prefs pairs using dev_prefs-selected checkpoints.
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
from posttrain.evolve_ultrafeedback_simpo_v3 import eval_ensemble_ultrafeedback

OUT_DIR = ROOT / "research" / "posttrain-benchmarks" / "ultrafeedback"
DATA_DIR = ROOT / "data" / "posttrain"
TOK_PATH = ROOT / "data" / "babylm_10m" / "babylm_bpe16384.json"


def prepare_uf_train_L384(tok: Tokenizer, max_len: int = 384) -> Tuple[Dict[str, np.ndarray], List[Dict[str, str]]]:
    dev_pairs = json.loads((DATA_DIR / "uf_dev_500.json").read_text())
    cache = DATA_DIR / f"uf_train_L{max_len}.npz"
    if cache.exists():
        d = np.load(cache)
        return {k: d[k] for k in d.files}, dev_pairs

    ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")
    raw_pairs = []
    for row in ds:
        cm, rm = row["chosen"], row["rejected"]
        if len(cm) < 2 or len(rm) < 2:
            continue
        p = cm[0]["content"].strip()
        c = cm[-1]["content"].strip()
        r = rm[-1]["content"].strip()
        if len(p) >= 5 and len(c) >= 5 and len(r) >= 5:
            raw_pairs.append({"prompt": p, "chosen": c, "rejected": r})

    train_pairs = raw_pairs[:-500]  # strictly exclude the 500 dev_pairs tail
    c_ids_l, c_m_l, r_ids_l, r_m_l = [], [], [], []
    for pair in train_pairs:
        p_ids = tok.encode(format_prompt(pair["prompt"])).ids
        if len(p_ids) > max_len // 2:
            p_ids = p_ids[: max_len // 2]
        c_r = tok.encode(pair["chosen"] + "\n").ids[: max_len - len(p_ids)]
        r_r = tok.encode(pair["rejected"] + "\n").ids[: max_len - len(p_ids)]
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

    out = {
        "c_ids": np.stack(c_ids_l),
        "c_mask": np.stack(c_m_l),
        "r_ids": np.stack(r_ids_l),
        "r_mask": np.stack(r_m_l),
    }
    np.savez(cache, **out)
    print(f"[UF-L384] Cached {len(c_ids_l):,} pairs at L={max_len}", flush=True)
    return out, dev_pairs


def run_v4_ema_simpo(
    label: str,
    mc: ModelConfig,
    init_ckpt: Path,
    train_data: Dict[str, np.ndarray],
    dev_pairs: List[Dict[str, str]],
    test_pairs: List[Dict[str, str]],
    tok: Tokenizer,
    hf_target_acc: float,
    mps_iso_pps: float,
    mps_135m_pps: float,
    budget_s: float = 1200.0,
    beta: float = 3.0,
    gamma: float = 0.6,
    label_smooth: float = 0.05,
    lr: float = 8e-5,
    batch_size: int = 12,
    ema_decay: float = 0.995,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Path]:
    mx.random.seed(seed)
    np.random.seed(seed)

    model = ByteLM(mc)
    model.set_dtype(get_mx_dtype(mc.dtype))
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
    guard_pre = verify_bpe_causality(logits_fn, sample, vocab_size=mc.vocab_size)
    assert guard_pre["passed"]
    init_dev = eval_autoloom_ultrafeedback(model, tok, dev_pairs)
    print(f"\n[{label}] Resumed {init_ckpt.name} ({params:,} params) | Init DevPrefAcc={init_dev['pref_acc_length_norm']*100:.2f}%", flush=True)

    opt = optim.AdamW(learning_rate=lr, betas=[0.9, 0.95], weight_decay=0.10)
    opt.init(model.trainable_parameters())
    mx.eval(opt.state)

    def ls_simpo_loss_fn(m, c_ids, c_mask, r_ids, r_mask):
        both = mx.concatenate([c_ids[:, :-1], r_ids[:, :-1]], axis=0)
        targets = mx.concatenate([c_ids[:, 1:], r_ids[:, 1:]], axis=0)
        masks = mx.concatenate([c_mask, r_mask], axis=0)
        lg = m(both, causal=True)
        ce = nn.losses.cross_entropy(lg, targets, reduction="none").astype(mx.float32)
        avg_nll = mx.sum(ce * masks, axis=-1) / mx.maximum(mx.sum(masks, axis=-1), mx.array(1.0, dtype=mx.float32))
        B = c_ids.shape[0]
        margin = beta * (avg_nll[B:] - avg_nll[:B]) - gamma
        return mx.mean((1.0 - label_smooth) * nn.softplus(-margin) + label_smooth * nn.softplus(margin))

    vg = nn.value_and_grad(model, ls_simpo_loss_fn)

    def raw_fb(c_ids, c_mask, r_ids, r_mask):
        l, g = vg(model, c_ids, c_mask, r_ids, r_mask)
        return l, clip_grads_tree(g, 1.0)

    cfb = mx.compile(raw_fb, inputs=[model.state, mx.random.state], outputs=[model.state, mx.random.state])

    N = len(train_data["c_ids"])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    cursor = 0

    elapsed, step, pairs_seen = 0.0, 0, 0
    probe_marks = [150.0, 300.0, 450.0, 600.0, 750.0, 900.0, 1050.0, 1200.0]
    mi = 0
    curve = []
    best_dev_acc = init_dev["pref_acc_length_norm"]
    best_ckpt = OUT_DIR / f"{label}_best.safetensors"
    model.save_weights(str(best_ckpt))

    model.train()
    while elapsed < budget_s:
        frac = min(1.0, elapsed / budget_s)
        lr_s = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = lr * lr_s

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
        )
        opt.update(model, g)
        ema_params = tree_map(lambda e, p: ema_decay * e + (1.0 - ema_decay) * p, ema_params, model.parameters())
        mx.eval(l, model.state, opt.state, ema_params)
        elapsed += time.perf_counter() - t0
        step += 1
        pairs_seen += batch_size

        if mi < len(probe_marks) and elapsed >= probe_marks[mi]:
            # Evaluate EMA weights on dev_prefs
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
            print(f"[{label}] t={elapsed:6.1f}s step={step:4d} pairs={pairs_seen:6,d} ({pps:5.1f} p/s = {pps/mps_135m_pps:.1f}x 135M) "
                  f"loss={float(l.item()):.3f} EMA-DevPrefAcc={ev_dev['pref_acc_length_norm']*100:.2f}% margin={ev_dev['mean_logp_margin']:+.3f}{marker}", flush=True)
            model.update(live_params)
            mx.clear_cache()
            model.train()
            while mi < len(probe_marks) and elapsed >= probe_marks[mi]:
                mi += 1

    model.load_weights(str(best_ckpt))
    model.eval()
    mx.eval(model.parameters())
    guard_post = verify_bpe_causality(logits_fn, sample, vocab_size=mc.vocab_size)
    sealed_test = eval_autoloom_ultrafeedback(model, tok, test_pairs)
    acc = sealed_test["pref_acc_length_norm"]
    pps = pairs_seen / elapsed
    rel_gain = (acc / hf_target_acc - 1.0) * 100.0
    err_red = ((1.0 - hf_target_acc) - (1.0 - acc)) / (1.0 - hf_target_acc) * 100.0
    res = {
        "label": label,
        "init_checkpoint": str(init_ckpt.relative_to(ROOT)),
        "params": params,
        "train_seconds_v4": round(elapsed, 2),
        "pairs_seen_v4": pairs_seen,
        "pairs_per_sec_L384": round(pps, 2),
        "speedup_vs_smollm2_135m_mps_dpo": round(pps / mps_135m_pps, 2),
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
    print(f"[{label}] SEALED TEST PrefAcc={acc*100:.2f}% vs SmolLM2-135M-Instruct={hf_target_acc*100:.2f}% "
          f"(rel_gain={rel_gain:+.2f}%, err_red={err_red:+.2f}%) | BEAT_20PCT={res['beat_20pct_rel_acc']}", flush=True)
    return res, best_ckpt


def main():
    baselines = json.loads((ROOT / "research" / "posttrain-benchmarks" / "hf_posttrain_baselines.json").read_text())
    hf_target_acc = baselines["ultrafeedback_500"]["smollm2_135m_instruct"]["pref_acc_length_norm"]
    mps_iso = json.loads((OUT_DIR / "pytorch_mps_dpo_speed.json").read_text())
    mps_135m = json.loads((OUT_DIR / "smollm2_135m_mps_dpo_speed.json").read_text())
    test_pairs = json.loads((DATA_DIR / "ultrafeedback_test_500.json").read_text())
    tok = Tokenizer.from_file(str(TOK_PATH))

    train_data, dev_pairs = prepare_uf_train_L384(tok, max_len=384)

    mc_looped = ModelConfig(
        arch_type="looped", vocab_size=16384, d_model=384, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        conv_in_core=True, value_residual=True, x0_residual=True,
        n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
        loop_input_inject=True, loop_step_emb=True, dropout=0.15, dtype="bfloat16",
    )
    mc_std = ModelConfig(
        arch_type="standard", vocab_size=16384, d_model=384, n_layer=6, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        value_residual=True, x0_residual=True, unet_skips=True, dropout=0.15, dtype="bfloat16",
    )

    r_loop, ckpt_loop = run_v4_ema_simpo(
        "v4_looped_18M_L384_ema_1200s", mc_looped, OUT_DIR / "v3_looped_18M_ls_simpo_600s_best.safetensors",
        train_data, dev_pairs, test_pairs, tok, hf_target_acc,
        mps_iso["pairs_per_sec"], mps_135m["pairs_per_sec"],
        budget_s=1200.0, lr=8e-5, batch_size=12, seed=42,
    )
    r_std, ckpt_std = run_v4_ema_simpo(
        "v4_std_23M_L384_ema_1200s", mc_std, OUT_DIR / "v3_std_23M_ls_simpo_600s_best.safetensors",
        train_data, dev_pairs, test_pairs, tok, hf_target_acc,
        mps_iso["pairs_per_sec"], mps_135m["pairs_per_sec"],
        budget_s=1200.0, lr=8e-5, batch_size=12, seed=99,
    )

    m_loop = ByteLM(mc_looped); m_loop.set_dtype(get_mx_dtype("bfloat16")); m_loop.load_weights(str(ckpt_loop))
    m_std = ByteLM(mc_std); m_std.set_dtype(get_mx_dtype("bfloat16")); m_std.load_weights(str(ckpt_std))
    mx.eval(m_loop.parameters(), m_std.parameters())
    ens_ev = eval_ensemble_ultrafeedback([m_loop, m_std], tok, test_pairs)
    ens_acc = ens_ev["pref_acc_length_norm"]
    ens_rel = (ens_acc / hf_target_acc - 1.0) * 100.0
    ens_err = ((1.0 - hf_target_acc) - (1.0 - ens_acc)) / (1.0 - hf_target_acc) * 100.0
    ens_res = {
        "members": ["v4_looped_18M_L384_ema_1200s", "v4_std_23M_L384_ema_1200s"],
        "total_params": r_loop["params"] + r_std["params"],
        "param_ratio_vs_smollm2_135m": round(134515008 / (r_loop["params"] + r_std["params"]), 2),
        "sealed_test_eval": ens_ev,
        "rel_acc_gain_pct": round(ens_rel, 2),
        "rel_err_reduction_pct": round(ens_err, 2),
        "beat_20pct_rel_acc": bool(ens_acc >= hf_target_acc * 1.20),
    }
    print(f"\n[v4 2-MODEL ENSEMBLE ({ens_res['total_params']:,} params = {ens_res['param_ratio_vs_smollm2_135m']}x smaller than SmolLM2-135M)] "
          f"SEALED TEST PrefAcc={ens_acc*100:.2f}% vs SmolLM2-135M-Instruct={hf_target_acc*100:.2f}% "
          f"(rel_gain={ens_rel:+.2f}%, err_red={ens_err:+.2f}%) | BEAT_20PCT={ens_res['beat_20pct_rel_acc']}", flush=True)

    summary = {
        "hf_smollm2_135m_instruct": baselines["ultrafeedback_500"]["smollm2_135m_instruct"],
        "pytorch_mps_iso_dpo_speed": mps_iso,
        "pytorch_mps_smollm2_135m_dpo_speed": mps_135m,
        "v4_looped_18M": r_loop,
        "v4_std_23M": r_std,
        "v4_ensemble_41M": ens_res,
    }
    (OUT_DIR / "summary_track2_v4.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== TRACK 2 (v4 L=384 EMA LS-SIMPO) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
