"""
Track 2 (v6) — Fresh From-Scratch AutoLoom Base -> Clean Margin-Filtered (gap >= 1.0) LS-SimPO + EMA
Starts FRESH from `teacher_looped.safetensors` (17.90M params — 7.5x smaller than SmolLM2-135M-Instruct)
so it NEVER memorizes the 18,089 zero/low-margin tie pairs in `ultrafeedback_binarized` `train_prefs`.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Any, List

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.run_mlx_trial import clip_grads_tree
from harness.run_bpe_horizon import verify_bpe_causality
from posttrain.evolve_ultrafeedback_simpo import eval_autoloom_ultrafeedback
from posttrain.evolve_ultrafeedback_simpo_v3 import eval_ensemble_ultrafeedback

OUT_DIR = ROOT / "research" / "posttrain-benchmarks" / "ultrafeedback"
DATA_DIR = ROOT / "data" / "posttrain"
TOK_PATH = ROOT / "data" / "babylm_10m" / "babylm_bpe16384.json"
LOOPED_CKPT = ROOT / "research" / "hf-benchmarks" / "babylm-strict-small" / "checkpoints_v5" / "teacher_looped.safetensors"


def main():
    baselines = json.loads((ROOT / "research" / "posttrain-benchmarks" / "hf_posttrain_baselines.json").read_text())
    hf_target_acc = baselines["ultrafeedback_500"]["smollm2_135m_instruct"]["pref_acc_length_norm"]
    mps_135m = json.loads((OUT_DIR / "smollm2_135m_mps_dpo_speed.json").read_text())
    dev_pairs = json.loads((DATA_DIR / "uf_dev_500.json").read_text())
    test_pairs = json.loads((DATA_DIR / "ultrafeedback_test_500.json").read_text())
    tok = Tokenizer.from_file(str(TOK_PATH))

    # Load already-cached clean filtered pairs (40,025 pairs with score_chosen - score_rejected >= 1.0)
    # Slice to L=384 for 1.4x faster throughput while retaining long responses!
    d = np.load(DATA_DIR / "uf_train_gap1.0_L512.npz")
    L = 384
    c_ids = d["c_ids"][:, :L]
    c_mask = d["c_mask"][:, : L - 1]
    r_ids = d["r_ids"][:, :L]
    r_mask = d["r_mask"][:, : L - 1]
    weights = d["weights"]

    mc = ModelConfig(
        arch_type="looped", vocab_size=16384, d_model=384, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        conv_in_core=True, value_residual=True, x0_residual=True,
        n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
        loop_input_inject=True, loop_step_emb=True, dropout=0.15, dtype="bfloat16",
    )

    label = "v6_looped_18M_clean_fresh_L384_720s"
    mx.random.seed(2027)
    np.random.seed(2027)
    model = ByteLM(mc)
    model.set_dtype(get_mx_dtype("bfloat16"))
    model.load_weights(str(LOOPED_CKPT))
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

    sample = c_ids[:1, :128]
    guard_pre = verify_bpe_causality(logits_fn, sample, vocab_size=mc.vocab_size)
    assert guard_pre["passed"]

    lr = 1.5e-4
    beta, gamma, label_smooth = 2.5, 0.5, 0.05
    batch_size = 12
    ema_decay = 0.992
    budget_s = 720.0

    opt = optim.AdamW(learning_rate=lr, betas=[0.9, 0.95], weight_decay=0.10)
    opt.init(model.trainable_parameters())
    mx.eval(opt.state)

    def w_simpo_loss_fn(m, ci, cm, ri, rm, w):
        both = mx.concatenate([ci[:, :-1], ri[:, :-1]], axis=0)
        targets = mx.concatenate([ci[:, 1:], ri[:, 1:]], axis=0)
        masks = mx.concatenate([cm, rm], axis=0)
        lg = m(both, causal=True)
        ce = nn.losses.cross_entropy(lg, targets, reduction="none").astype(mx.float32)
        avg_nll = mx.sum(ce * masks, axis=-1) / mx.maximum(mx.sum(masks, axis=-1), mx.array(1.0, dtype=mx.float32))
        B = ci.shape[0]
        margin = beta * (avg_nll[B:] - avg_nll[:B]) - gamma
        per_pair = (1.0 - label_smooth) * nn.softplus(-margin) + label_smooth * nn.softplus(margin)
        return mx.sum(per_pair * w) / mx.maximum(mx.sum(w), mx.array(1.0, dtype=mx.float32))

    vg = nn.value_and_grad(model, w_simpo_loss_fn)
    cfb = mx.compile(
        lambda ci, cm, ri, rm, w: (lambda l, g: (l, clip_grads_tree(g, 1.0)))(*vg(model, ci, cm, ri, rm, w)),
        inputs=[model.state, mx.random.state], outputs=[model.state, mx.random.state],
    )

    N = len(c_ids)
    rng = np.random.default_rng(2027)
    perm = rng.permutation(N)
    cursor = 0
    elapsed, step, pairs_seen = 0.0, 0, 0
    probe_marks = [120.0, 240.0, 360.0, 480.0, 600.0, 720.0]
    mi = 0
    curve = []
    best_dev_acc = 0.0
    best_ckpt = OUT_DIR / f"{label}_best.safetensors"

    model.train()
    while elapsed < budget_s:
        frac = min(1.0, elapsed / budget_s)
        lr_s = (frac / 0.05) if frac < 0.05 else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (frac - 0.05) / 0.95)))
        opt.learning_rate = lr * lr_s
        if cursor + batch_size > N:
            perm = rng.permutation(N)
            cursor = 0
        idx = perm[cursor : cursor + batch_size]
        cursor += batch_size

        t0 = time.perf_counter()
        l, g = cfb(
            mx.array(c_ids[idx], dtype=mx.int32), mx.array(c_mask[idx], dtype=mx.float32),
            mx.array(r_ids[idx], dtype=mx.int32), mx.array(r_mask[idx], dtype=mx.float32),
            mx.array(weights[idx], dtype=mx.float32),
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
            curve.append({"t": round(elapsed, 1), "pairs_seen": pairs_seen, "pps": round(pps, 1), "dev_acc": ev_dev["pref_acc_length_norm"]})
            marker = ""
            if ev_dev["pref_acc_length_norm"] >= best_dev_acc:
                best_dev_acc = ev_dev["pref_acc_length_norm"]
                model.save_weights(str(best_ckpt))
                marker = " *BEST_DEV*"
            print(f"[{label}] t={elapsed:5.1f}s pairs={pairs_seen:5,d} ({pps:4.1f} p/s = {pps/mps_135m['pairs_per_sec']:.1f}x 135M) "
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
    rel_gain = (acc / hf_target_acc - 1.0) * 100.0
    err_red = ((1.0 - hf_target_acc) - (1.0 - acc)) / (1.0 - hf_target_acc) * 100.0
    print(f"\n[{label}] SOLO SEALED TEST PrefAcc={acc*100:.2f}% vs SmolLM2-135M-Instruct={hf_target_acc*100:.2f}% "
          f"(rel_gain={rel_gain:+.2f}%, err_red={err_red:+.2f}%) | BEAT_20PCT={acc >= hf_target_acc*1.20}", flush=True)

    # Also evaluate 2-model diverse-data Looped ensemble (v4 + v6 = 35.80M params = 3.76x smaller than SmolLM2-135M!)
    m_v4 = ByteLM(mc); m_v4.set_dtype(get_mx_dtype("bfloat16"))
    m_v4.load_weights(str(OUT_DIR / "v4_looped_18M_L384_ema_1200s_best.safetensors"))
    mx.eval(m_v4.parameters())
    ens_ev = eval_ensemble_ultrafeedback([model, m_v4], tok, test_pairs)
    e_acc = ens_ev["pref_acc_length_norm"]
    e_rel = (e_acc / hf_target_acc - 1.0) * 100.0
    e_err = ((1.0 - hf_target_acc) - (1.0 - e_acc)) / (1.0 - hf_target_acc) * 100.0
    print(f"[v6+v4 2-MODEL LOOPED ENSEMBLE (35.80M = 3.76x smaller than SmolLM2-135M)] "
          f"SEALED TEST PrefAcc={e_acc*100:.2f}% (rel_gain={e_rel:+.2f}%, err_red={e_err:+.2f}%) | BEAT_20PCT={e_acc >= hf_target_acc*1.20}", flush=True)

    res = {
        "label": label,
        "params": params,
        "train_seconds": round(elapsed, 2),
        "pairs_seen": pairs_seen,
        "pairs_per_sec": round(pairs_seen / elapsed, 2),
        "speedup_vs_smollm2_135m_mps_dpo": round((pairs_seen / elapsed) / mps_135m["pairs_per_sec"], 2),
        "guards": {"causal_pre": guard_pre, "causal_post": guard_post},
        "best_dev_pref_acc": round(best_dev_acc, 4),
        "sealed_test_eval": sealed_test,
        "rel_acc_gain_pct": round(rel_gain, 2),
        "rel_err_reduction_pct": round(err_red, 2),
        "beat_20pct_rel_acc": bool(guard_post["passed"] and acc >= hf_target_acc * 1.20),
        "ensemble_v4_v6": {
            "total_params": 2 * params,
            "param_ratio_vs_smollm2_135m": round(134515008 / (2 * params), 2),
            "sealed_test_eval": ens_ev,
            "rel_acc_gain_pct": round(e_rel, 2),
            "rel_err_reduction_pct": round(e_err, 2),
            "beat_20pct_rel_acc": bool(guard_post["passed"] and e_acc >= hf_target_acc * 1.20),
        },
        "curve": curve,
    }
    (OUT_DIR / "summary_track2_v6.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
