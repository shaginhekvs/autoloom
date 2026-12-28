"""
Track 2 (v2) — Evolved End-to-End From-Scratch AutoLoom Post-Training (Pure SimPO + Length Bucketing)
vs. Public `HuggingFaceTB/SmolLM2-135M-Instruct` (134.5M params, 53.20% on UltraFeedback test_prefs)
AND vs. Clean PyTorch MPS fp32 DPO Baseline (30.6 pairs/s).

Evolved Diagnoses from v1 (54.60% peak, 34.5 pairs/s):
  1. In v1, `sft_coef=0.25` contributed ~1.50 loss vs ~0.60 SimPO loss, drowning out preference separation.
     -> v2 uses pure SimPO (`sft_coef=0.0`, `beta=2.5`, `gamma=0.5`), lower fine-tuning LR (`1.5e-4`/`1.2e-3`),
        higher regularization (`dropout=0.15`, `weight_decay=0.10`), and full 60k `train_prefs` pairs.
  2. Strict leak-free model selection: carves out 500 dev pairs from `train_prefs` tail (`dev_prefs`),
     selects best checkpoint on `dev_prefs`, and evaluates ONLY the selected model on sealed `test_prefs` (500 pairs).
  3. Throughput optimization: static length-bucketed batching (`L in {128, 192, 256}`), `bs=16`
     (eliminates 1.07 GB fp32 logits cache spill), and zero-reference single-pass SimPO.
  4. Evaluates both saved from-scratch AutoLoom BabyLM bases:
     - `teacher_looped.safetensors` (17.90M params — 7.5x smaller than SmolLM2-135M-Instruct)
     - `teacher_std.safetensors` (23.22M params — 5.8x smaller than SmolLM2-135M-Instruct)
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
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.mlx_optimizers import HybridMuonAdamW
from candidates.run_mlx_trial import clip_grads_tree
from harness.run_bpe_horizon import verify_bpe_causality
from posttrain.evolve_ultrafeedback_simpo import eval_autoloom_ultrafeedback, format_prompt

OUT_DIR = ROOT / "research" / "posttrain-benchmarks" / "ultrafeedback"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = ROOT / "data" / "posttrain"
TOK_PATH = ROOT / "data" / "babylm_10m" / "babylm_bpe16384.json"
LOOPED_CKPT = ROOT / "research" / "hf-benchmarks" / "babylm-strict-small" / "checkpoints_v5" / "teacher_looped.safetensors"
STD_CKPT = ROOT / "research" / "hf-benchmarks" / "babylm-strict-small" / "checkpoints_v5" / "teacher_std.safetensors"


def prepare_bucketed_uf_train(tok: Tokenizer, max_len: int = 256) -> Tuple[Dict[int, Dict[str, np.ndarray]], List[Dict[str, str]]]:
    """Bucket all ~60k train_prefs pairs into static lengths {128, 192, 256} and hold out 500 dev_prefs."""
    cache_dev = DATA_DIR / "uf_dev_500.json"
    cache_b128 = DATA_DIR / "uf_train_b128.npz"
    cache_b192 = DATA_DIR / "uf_train_b192.npz"
    cache_b256 = DATA_DIR / "uf_train_b256.npz"
    if cache_dev.exists() and cache_b128.exists() and cache_b192.exists() and cache_b256.exists():
        buckets = {}
        for L, p in [(128, cache_b128), (192, cache_b192), (256, cache_b256)]:
            d = np.load(p)
            buckets[L] = {k: d[k] for k in d.files}
        return buckets, json.loads(cache_dev.read_text())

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

    # Reserve last 500 pairs as internal dev split (strictly disjoint from test_prefs)
    dev_pairs = raw_pairs[-500:]
    train_pairs = raw_pairs[:-500]
    cache_dev.write_text(json.dumps(dev_pairs, indent=2) + "\n")

    buckets_lists: Dict[int, Dict[str, list]] = {
        L: {"c_ids": [], "c_mask": [], "r_ids": [], "r_mask": []} for L in (128, 192, 256)
    }
    for pair in train_pairs:
        p_ids = tok.encode(format_prompt(pair["prompt"])).ids
        if len(p_ids) > max_len // 2:
            p_ids = p_ids[: max_len // 2]
        c_r = tok.encode(pair["chosen"] + "\n").ids[: max_len - len(p_ids)]
        r_r = tok.encode(pair["rejected"] + "\n").ids[: max_len - len(p_ids)]
        if len(c_r) < 4 or len(r_r) < 4:
            continue
        req_len = max(len(p_ids) + len(c_r), len(p_ids) + len(r_r))
        bL = 128 if req_len <= 128 else (192 if req_len <= 192 else 256)

        def pad_one(p, r, L):
            seq = (p + r)[:L]
            n = len(seq)
            arr = np.zeros(L, dtype=np.int32)
            arr[:n] = seq
            m = np.zeros(L - 1, dtype=np.float32)
            m[len(p) - 1 : n - 1] = 1.0
            return arr, m

        ca, cm = pad_one(p_ids, c_r, bL)
        ra, rm = pad_one(p_ids, r_r, bL)
        buckets_lists[bL]["c_ids"].append(ca)
        buckets_lists[bL]["c_mask"].append(cm)
        buckets_lists[bL]["r_ids"].append(ra)
        buckets_lists[bL]["r_mask"].append(rm)

    buckets = {}
    for L, p in [(128, cache_b128), (192, cache_b192), (256, cache_b256)]:
        out = {k: np.stack(v) for k, v in buckets_lists[L].items()}
        np.savez(p, **out)
        buckets[L] = out
        print(f"[UF-Bucket L={L}] {len(out['c_ids']):,} pairs", flush=True)
    return buckets, dev_pairs


def run_simpo_v2(
    label: str,
    mc: ModelConfig,
    ckpt_path: Path,
    buckets: Dict[int, Dict[str, np.ndarray]],
    dev_pairs: List[Dict[str, str]],
    test_pairs: List[Dict[str, str]],
    tok: Tokenizer,
    hf_target_acc: float,
    mps_pairs_per_sec: float,
    budget_s: float = 420.0,
    beta: float = 2.5,
    gamma: float = 0.5,
    sft_coef: float = 0.0,
    lr_adam: float = 1.5e-4,
    lr_muon: float = 1.2e-3,
    batch_size: int = 16,
) -> Dict[str, Any]:
    mx.random.seed(1337)
    np.random.seed(1337)

    model = ByteLM(mc)
    model.set_dtype(get_mx_dtype(mc.dtype))
    model.load_weights(str(ckpt_path))
    model.eval()
    mx.eval(model.parameters())
    params = count_params(model)

    def logits_fn(x_np: np.ndarray) -> np.ndarray:
        model.eval()
        out = model(mx.array(x_np, dtype=mx.int32), causal=True).astype(mx.float32)
        mx.eval(out)
        return np.array(out)

    sample = buckets[128]["c_ids"][:1, :128]
    guard_pre = verify_bpe_causality(logits_fn, sample, vocab_size=mc.vocab_size)
    assert guard_pre["passed"]
    base_dev = eval_autoloom_ultrafeedback(model, tok, dev_pairs)
    print(f"\n[{label}] Loaded {ckpt_path.name} ({params:,} params) | Base DevPrefAcc={base_dev['pref_acc_length_norm']*100:.2f}%", flush=True)

    opt = HybridMuonAdamW(
        model.parameters(), use_muon=True, lr_adam=lr_adam, lr_muon=lr_muon,
        ns_steps=2, weight_decay=0.10,
    )
    mx.eval(opt.state)

    def simpo_loss_fn(m, c_ids, c_mask, r_ids, r_mask):
        both = mx.concatenate([c_ids[:, :-1], r_ids[:, :-1]], axis=0)
        targets = mx.concatenate([c_ids[:, 1:], r_ids[:, 1:]], axis=0)
        masks = mx.concatenate([c_mask, r_mask], axis=0)
        lg = m(both, causal=True)
        # Compute CE directly (bf16 -> f32 scalar reduction avoids 1 GB logits cast)
        ce = nn.losses.cross_entropy(lg, targets, reduction="none").astype(mx.float32)
        avg_nll = mx.sum(ce * masks, axis=-1) / mx.maximum(mx.sum(masks, axis=-1), mx.array(1.0, dtype=mx.float32))
        B = c_ids.shape[0]
        c_nll = avg_nll[:B]
        r_nll = avg_nll[B:]
        margin = beta * (r_nll - c_nll) - gamma
        pref_loss = mx.mean(nn.softplus(-margin))
        if sft_coef > 0.0:
            return pref_loss + sft_coef * mx.mean(c_nll)
        return pref_loss

    vg = nn.value_and_grad(model, simpo_loss_fn)

    def make_compiled():
        def raw_fb(c_ids, c_mask, r_ids, r_mask):
            l, g = vg(model, c_ids, c_mask, r_ids, r_mask)
            return l, clip_grads_tree(g, 1.0)
        return mx.compile(raw_fb, inputs=[model.state, mx.random.state], outputs=[model.state, mx.random.state])

    # One compiled graph per static bucket length -> zero recompilation!
    cfb_map = {L: make_compiled() for L in (128, 192, 256)}

    # Build shuffled epoch schedule across buckets proportional to bucket size
    rng = np.random.default_rng(1337)
    bucket_keys = [128, 192, 256]
    bucket_sizes = np.array([len(buckets[L]["c_ids"]) for L in bucket_keys], dtype=np.float64)
    bucket_probs = bucket_sizes / bucket_sizes.sum()
    bucket_cursors = {L: 0 for L in bucket_keys}
    bucket_perms = {L: rng.permutation(len(buckets[L]["c_ids"])) for L in bucket_keys}

    elapsed, step, pairs_seen = 0.0, 0, 0
    probe_marks = [60.0, 120.0, 180.0, 240.0, 300.0, 360.0, 420.0]
    mi = 0
    curve = []
    best_dev_acc = base_dev["pref_acc_length_norm"]
    best_ckpt = OUT_DIR / f"{label}_best.safetensors"
    model.save_weights(str(best_ckpt))

    model.train()
    while elapsed < budget_s:
        frac = min(1.0, elapsed / budget_s)
        if frac < 0.05:
            lr_s = frac / 0.05
        else:
            p = (frac - 0.05) / 0.95
            lr_s = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p))
        lr_arr = mx.array(lr_s, dtype=mx.float32)
        mom_arr = mx.array(0.85 + 0.10 * min(1.0, step / 100.0), dtype=mx.float32)

        L = int(rng.choice(bucket_keys, p=bucket_probs))
        N_b = len(buckets[L]["c_ids"])
        cur = bucket_cursors[L]
        if cur + batch_size > N_b:
            bucket_perms[L] = rng.permutation(N_b)
            cur = 0
        idx = bucket_perms[L][cur : cur + batch_size]
        bucket_cursors[L] = cur + batch_size

        t0 = time.perf_counter()
        l, g = cfb_map[L](
            mx.array(buckets[L]["c_ids"][idx], dtype=mx.int32),
            mx.array(buckets[L]["c_mask"][idx], dtype=mx.float32),
            mx.array(buckets[L]["r_ids"][idx], dtype=mx.int32),
            mx.array(buckets[L]["r_mask"][idx], dtype=mx.float32),
        )
        model.update(opt.apply_gradients(model.parameters(), g, lr_arr, muon_mom_override=mom_arr))
        mx.eval(l, model.state, opt.state)
        elapsed += time.perf_counter() - t0
        step += 1
        pairs_seen += batch_size

        if mi < len(probe_marks) and elapsed >= probe_marks[mi]:
            model.eval()
            ev_dev = eval_autoloom_ultrafeedback(model, tok, dev_pairs)
            pps = pairs_seen / elapsed
            curve.append({
                "t": round(elapsed, 1), "pairs_seen": pairs_seen, "pairs_per_sec": round(pps, 1),
                "loss": round(float(l.item()), 4), "dev_pref_acc": ev_dev["pref_acc_length_norm"],
                "dev_margin": ev_dev["mean_logp_margin"],
            })
            marker = ""
            if ev_dev["pref_acc_length_norm"] > best_dev_acc:
                best_dev_acc = ev_dev["pref_acc_length_norm"]
                model.save_weights(str(best_ckpt))
                marker = " *BEST_DEV*"
            print(f"[{label}] t={elapsed:5.1f}s step={step:4d} pairs={pairs_seen:6,d} ({pps:5.1f} p/s = {pps/mps_pairs_per_sec:.2f}x MPS) "
                  f"loss={float(l.item()):.3f} DevPrefAcc={ev_dev['pref_acc_length_norm']*100:.2f}% margin={ev_dev['mean_logp_margin']:+.3f}{marker}", flush=True)
            model.train()
            while mi < len(probe_marks) and elapsed >= probe_marks[mi]:
                mi += 1

    # Load best dev-selected checkpoint and evaluate ONCE on sealed test_prefs!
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
        "base_checkpoint": str(ckpt_path.relative_to(ROOT)),
        "params": params,
        "train_seconds": round(elapsed, 2),
        "pairs_seen": pairs_seen,
        "pairs_per_sec": round(pps, 2),
        "throughput_speedup_vs_pytorch_mps_dpo": round(pps / mps_pairs_per_sec, 2),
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
          f"(rel_gain={rel_gain:+.2f}%, err_red={err_red:+.2f}%, speed={pps/mps_pairs_per_sec:.2f}x MPS) | BEAT_20PCT={res['beat_20pct_rel_acc']}", flush=True)
    return res


def main():
    baselines = json.loads((ROOT / "research" / "posttrain-benchmarks" / "hf_posttrain_baselines.json").read_text())
    hf_target_acc = baselines["ultrafeedback_500"]["smollm2_135m_instruct"]["pref_acc_length_norm"]
    mps_res = json.loads((OUT_DIR / "pytorch_mps_dpo_speed.json").read_text())
    test_pairs = json.loads((DATA_DIR / "ultrafeedback_test_500.json").read_text())
    tok = Tokenizer.from_file(str(TOK_PATH))

    buckets, dev_pairs = prepare_bucketed_uf_train(tok, max_len=256)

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
        value_residual=True, x0_residual=True, dropout=0.15, dtype="bfloat16",
    )

    r_loop = run_simpo_v2(
        "v2_looped_18M_pure_simpo_420s", mc_looped, LOOPED_CKPT,
        buckets, dev_pairs, test_pairs, tok, hf_target_acc, mps_res["pairs_per_sec"],
        budget_s=420.0, beta=2.5, gamma=0.5, sft_coef=0.0, lr_adam=1.5e-4, lr_muon=1.2e-3, batch_size=16,
    )
    r_std = run_simpo_v2(
        "v2_std_23M_pure_simpo_420s", mc_std, STD_CKPT,
        buckets, dev_pairs, test_pairs, tok, hf_target_acc, mps_res["pairs_per_sec"],
        budget_s=420.0, beta=2.5, gamma=0.5, sft_coef=0.0, lr_adam=1.5e-4, lr_muon=1.2e-3, batch_size=16,
    )

    summary = {
        "hf_smollm2_135m_instruct": baselines["ultrafeedback_500"]["smollm2_135m_instruct"],
        "pytorch_mps_dpo_speed": mps_res,
        "v2_looped_18M": r_loop,
        "v2_std_23M": r_std,
    }
    (OUT_DIR / "summary_track2_v2.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== TRACK 2 (v2 PURE SIMPO + LENGTH BUCKETING) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
