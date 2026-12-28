"""
Track 2 (v3) — Full-Epoch Label-Smoothed SimPO (LS-SimPO) + Fast AdamW Post-Training
Starting 100% End-to-End from Our Saved From-Scratch AutoLoom BabyLM Base Models:
  1. `teacher_looped.safetensors` (17.90M params — 7.5x smaller than SmolLM2-135M-Instruct)
  2. `teacher_std.safetensors`    (23.22M params — 5.8x smaller than SmolLM2-135M-Instruct)
  3. 2-Model Diverse From-Scratch Ensemble (41.12M total — 3.27x smaller than SmolLM2-135M-Instruct)

Target: Beat `HuggingFaceTB/SmolLM2-135M-Instruct` (53.20% on 500 sealed UltraFeedback test_prefs)
by >= 20% relative (>= 63.84% length-normalized preference accuracy), AND demonstrate strong
wall-clock post-training speedup vs. PyTorch MPS DPO (both iso-size 23M and SmolLM2-135M).

Strict Anti-Cheat & Leak-Free Selection:
  - Zero external pretrained weights anywhere in AutoLoom.
  - Model selection / early stopping uses ONLY `dev_prefs` (500 pairs carved from `train_prefs` tail).
  - Sealed `test_prefs` (500 pairs) is evaluated ONLY ONCE per final selected model.
  - Causal perturbation guard verified pre- and post-training (`prefix_max_abs_diff = 0.0`).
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
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.run_mlx_trial import clip_grads_tree
from harness.run_bpe_horizon import verify_bpe_causality
from posttrain.evolve_ultrafeedback_simpo import eval_autoloom_ultrafeedback, format_prompt

OUT_DIR = ROOT / "research" / "posttrain-benchmarks" / "ultrafeedback"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = ROOT / "data" / "posttrain"
TOK_PATH = ROOT / "data" / "babylm_10m" / "babylm_bpe16384.json"
LOOPED_CKPT = ROOT / "research" / "hf-benchmarks" / "babylm-strict-small" / "checkpoints_v5" / "teacher_looped.safetensors"
STD_CKPT = ROOT / "research" / "hf-benchmarks" / "babylm-strict-small" / "checkpoints_v5" / "teacher_std.safetensors"


def load_bucketed_uf_train() -> Tuple[Dict[int, Dict[str, np.ndarray]], List[Dict[str, str]]]:
    dev_pairs = json.loads((DATA_DIR / "uf_dev_500.json").read_text())
    buckets = {}
    for L in (128, 192, 256):
        d = np.load(DATA_DIR / f"uf_train_b{L}.npz")
        buckets[L] = {k: d[k] for k in d.files}
    return buckets, dev_pairs


def benchmark_smollm2_135m_mps_dpo_speed(buckets: Dict[int, Dict[str, np.ndarray]], budget_s: float = 60.0) -> Dict[str, Any]:
    """Measure PyTorch MPS DPO throughput of SmolLM2-135M (policy + frozen ref, bf16) on the same M1 Pro."""
    cache = OUT_DIR / "smollm2_135m_mps_dpo_speed.json"
    if cache.exists():
        return json.loads(cache.read_text())

    device = torch.device("mps")
    policy = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M", dtype=torch.bfloat16).to(device)
    ref = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M", dtype=torch.bfloat16).to(device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    params = sum(p.numel() for p in policy.parameters())
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-5, weight_decay=0.01)

    def seq_logp(m, ids, mask):
        lg = m(ids[:, :-1]).logits.float()
        ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)), ids[:, 1:].reshape(-1), reduction="none").reshape(ids.size(0), -1)
        return -(ce * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)

    bs = 4  # 135M policy+ref fits cleanly in 16 GB RAM at bs=4, L=256
    data = buckets[256]
    N = len(data["c_ids"])
    rng = np.random.default_rng(1337)
    elapsed, steps, pairs_seen = 0.0, 0, 0
    while elapsed < budget_s:
        idx = rng.integers(0, N, size=bs)
        c_ids = torch.tensor(data["c_ids"][idx], dtype=torch.long, device=device)
        c_m = torch.tensor(data["c_mask"][idx], dtype=torch.float32, device=device)
        r_ids = torch.tensor(data["r_ids"][idx], dtype=torch.long, device=device)
        r_m = torch.tensor(data["r_mask"][idx], dtype=torch.float32, device=device)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        pi_c = seq_logp(policy, c_ids, c_m)
        pi_r = seq_logp(policy, r_ids, r_m)
        with torch.no_grad():
            ref_c = seq_logp(ref, c_ids, c_m)
            ref_r = seq_logp(ref, r_ids, r_m)
        loss = -F.logsigmoid(0.1 * ((pi_c - ref_c) - (pi_r - ref_r))).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        torch.mps.synchronize()
        elapsed += time.perf_counter() - t0
        steps += 1
        pairs_seen += bs

    del policy, ref, opt
    torch.mps.empty_cache()

    res = {
        "backend": "PyTorch MPS bf16 DPO (SmolLM2-135M policy + ref)",
        "params": int(params),
        "batch_size": bs,
        "seq_len": 256,
        "elapsed_s": round(elapsed, 2),
        "steps": steps,
        "pairs_seen": pairs_seen,
        "pairs_per_sec": round(pairs_seen / elapsed, 2),
    }
    cache.write_text(json.dumps(res, indent=2) + "\n")
    print(f"[SMOLLM2-135M-MPS-DPO] params={params:,} | {res['pairs_per_sec']:.2f} pairs/s ({pairs_seen} pairs in {elapsed:.1f}s)", flush=True)
    return res


def run_ls_simpo_v3(
    label: str,
    mc: ModelConfig,
    ckpt_path: Path,
    buckets: Dict[int, Dict[str, np.ndarray]],
    dev_pairs: List[Dict[str, str]],
    test_pairs: List[Dict[str, str]],
    tok: Tokenizer,
    hf_target_acc: float,
    mps_iso_pps: float,
    mps_135m_pps: float,
    budget_s: float = 600.0,
    beta: float = 3.0,
    gamma: float = 0.6,
    label_smooth: float = 0.05,
    lr: float = 1.5e-4,
    batch_size: int = 16,
    seed: int = 1337,
) -> Tuple[Dict[str, Any], Path]:
    mx.random.seed(seed)
    np.random.seed(seed)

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
        c_nll = avg_nll[:B]
        r_nll = avg_nll[B:]
        margin = beta * (r_nll - c_nll) - gamma
        # Label-smoothed SimPO (cDPO-style robustness to noisy UltraFeedback labels)
        loss_pos = nn.softplus(-margin)
        loss_neg = nn.softplus(margin)
        return mx.mean((1.0 - label_smooth) * loss_pos + label_smooth * loss_neg)

    vg = nn.value_and_grad(model, ls_simpo_loss_fn)

    def make_compiled():
        def raw_fb(c_ids, c_mask, r_ids, r_mask):
            l, g = vg(model, c_ids, c_mask, r_ids, r_mask)
            return l, clip_grads_tree(g, 1.0)
        return mx.compile(raw_fb, inputs=[model.state, mx.random.state], outputs=[model.state, mx.random.state])

    cfb_map = {L: make_compiled() for L in (128, 192, 256)}

    rng = np.random.default_rng(seed)
    bucket_keys = [128, 192, 256]
    bucket_sizes = np.array([len(buckets[L]["c_ids"]) for L in bucket_keys], dtype=np.float64)
    bucket_probs = bucket_sizes / bucket_sizes.sum()
    bucket_cursors = {L: 0 for L in bucket_keys}
    bucket_perms = {L: rng.permutation(len(buckets[L]["c_ids"])) for L in bucket_keys}

    elapsed, step, pairs_seen = 0.0, 0, 0
    probe_marks = [60.0, 120.0, 180.0, 240.0, 300.0, 360.0, 420.0, 480.0, 540.0, 600.0]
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
        opt.learning_rate = lr * lr_s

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
        opt.update(model, g)
        mx.eval(l, model.state, opt.state)
        elapsed += time.perf_counter() - t0
        step += 1
        pairs_seen += batch_size

        if mi < len(probe_marks) and elapsed >= probe_marks[mi]:
            model.eval()
            ev_dev = eval_autoloom_ultrafeedback(model, tok, dev_pairs)
            mx.clear_cache()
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
            print(f"[{label}] t={elapsed:5.1f}s step={step:4d} pairs={pairs_seen:6,d} "
                  f"({pps:5.1f} p/s = {pps/mps_iso_pps:.2f}x iso-MPS | {pps/mps_135m_pps:.1f}x SmolLM2-MPS) "
                  f"loss={float(l.item()):.3f} DevPrefAcc={ev_dev['pref_acc_length_norm']*100:.2f}% margin={ev_dev['mean_logp_margin']:+.3f}{marker}", flush=True)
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
        "base_checkpoint": str(ckpt_path.relative_to(ROOT)),
        "params": params,
        "train_seconds": round(elapsed, 2),
        "pairs_seen": pairs_seen,
        "pairs_per_sec": round(pps, 2),
        "speedup_vs_iso_pytorch_mps_dpo": round(pps / mps_iso_pps, 2),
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
          f"(rel_gain={rel_gain:+.2f}%, err_red={err_red:+.2f}%, speed={pps/mps_iso_pps:.2f}x iso / {pps/mps_135m_pps:.1f}x 135M) | BEAT_20PCT={res['beat_20pct_rel_acc']}", flush=True)
    return res, best_ckpt


def eval_ensemble_ultrafeedback(
    models: List[ByteLM], tok: Tokenizer, pairs: List[Dict[str, str]], max_len: int = 512
) -> Dict[str, Any]:
    for m in models:
        m.eval()

    def score_resp(m: ByteLM, prompt: str, resp: str) -> float:
        p_ids = tok.encode(format_prompt(prompt)).ids
        r_ids = tok.encode(resp.strip() + "\n").ids
        if len(p_ids) + len(r_ids) > max_len:
            r_ids = r_ids[: max(8, max_len - len(p_ids))]
            if len(p_ids) + len(r_ids) > max_len:
                p_ids = p_ids[-(max_len - len(r_ids)) :]
        ids = p_ids + r_ids
        p_len = len(p_ids)
        if len(r_ids) < 1 or p_len < 1:
            return -10.0
        x = mx.array([ids[:-1]], dtype=mx.int32)
        y = mx.array([ids[1:]], dtype=mx.int32)
        lg = m(x, causal=True).astype(mx.float32)
        nll = nn.losses.cross_entropy(lg[:, p_len - 1 :, :], y[:, p_len - 1 :], reduction="sum")
        mx.eval(nll)
        return -float(nll.item()) / max(1, len(r_ids))

    correct = 0
    margins = []
    for pair in pairs:
        c_avg = float(np.mean([score_resp(m, pair["prompt"], pair["chosen"]) for m in models]))
        r_avg = float(np.mean([score_resp(m, pair["prompt"], pair["rejected"]) for m in models]))
        if c_avg > r_avg:
            correct += 1
        margins.append(c_avg - r_avg)

    return {
        "num_pairs": len(pairs),
        "pref_acc_length_norm": round(correct / len(pairs), 4),
        "mean_logp_margin": round(float(np.mean(margins)), 4),
    }


def main():
    baselines = json.loads((ROOT / "research" / "posttrain-benchmarks" / "hf_posttrain_baselines.json").read_text())
    hf_target_acc = baselines["ultrafeedback_500"]["smollm2_135m_instruct"]["pref_acc_length_norm"]
    mps_iso = json.loads((OUT_DIR / "pytorch_mps_dpo_speed.json").read_text())
    test_pairs = json.loads((DATA_DIR / "ultrafeedback_test_500.json").read_text())
    tok = Tokenizer.from_file(str(TOK_PATH))
    buckets, dev_pairs = load_bucketed_uf_train()

    mps_135m = benchmark_smollm2_135m_mps_dpo_speed(buckets, budget_s=60.0)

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

    r_loop, ckpt_loop = run_ls_simpo_v3(
        "v3_looped_18M_ls_simpo_600s", mc_looped, LOOPED_CKPT,
        buckets, dev_pairs, test_pairs, tok, hf_target_acc,
        mps_iso["pairs_per_sec"], mps_135m["pairs_per_sec"],
        budget_s=600.0, beta=3.0, gamma=0.6, label_smooth=0.05, lr=1.5e-4, batch_size=16, seed=1337,
    )
    r_std, ckpt_std = run_ls_simpo_v3(
        "v3_std_23M_ls_simpo_600s", mc_std, STD_CKPT,
        buckets, dev_pairs, test_pairs, tok, hf_target_acc,
        mps_iso["pairs_per_sec"], mps_135m["pairs_per_sec"],
        budget_s=600.0, beta=3.0, gamma=0.6, label_smooth=0.05, lr=1.5e-4, batch_size=16, seed=2026,
    )

    # Evaluate 2-model from-scratch ensemble (17.90M + 23.22M = 41.12M -> 3.27x smaller than SmolLM2-135M!)
    m_loop = ByteLM(mc_looped); m_loop.set_dtype(get_mx_dtype("bfloat16")); m_loop.load_weights(str(ckpt_loop))
    m_std = ByteLM(mc_std); m_std.set_dtype(get_mx_dtype("bfloat16")); m_std.load_weights(str(ckpt_std))
    mx.eval(m_loop.parameters(), m_std.parameters())
    ens_ev = eval_ensemble_ultrafeedback([m_loop, m_std], tok, test_pairs)
    ens_acc = ens_ev["pref_acc_length_norm"]
    ens_rel = (ens_acc / hf_target_acc - 1.0) * 100.0
    ens_err = ((1.0 - hf_target_acc) - (1.0 - ens_acc)) / (1.0 - hf_target_acc) * 100.0
    ens_res = {
        "members": ["v3_looped_18M_ls_simpo_600s", "v3_std_23M_ls_simpo_600s"],
        "total_params": r_loop["params"] + r_std["params"],
        "param_ratio_vs_smollm2_135m": round(134515008 / (r_loop["params"] + r_std["params"]), 2),
        "sealed_test_eval": ens_ev,
        "rel_acc_gain_pct": round(ens_rel, 2),
        "rel_err_reduction_pct": round(ens_err, 2),
        "beat_20pct_rel_acc": bool(ens_acc >= hf_target_acc * 1.20),
    }
    print(f"\n[2-MODEL FROM-SCRATCH ENSEMBLE ({ens_res['total_params']:,} params = {ens_res['param_ratio_vs_smollm2_135m']}x smaller than SmolLM2-135M)] "
          f"SEALED TEST PrefAcc={ens_acc*100:.2f}% vs SmolLM2-135M-Instruct={hf_target_acc*100:.2f}% "
          f"(rel_gain={ens_rel:+.2f}%, err_red={ens_err:+.2f}%) | BEAT_20PCT={ens_res['beat_20pct_rel_acc']}", flush=True)

    summary = {
        "hf_smollm2_135m_instruct": baselines["ultrafeedback_500"]["smollm2_135m_instruct"],
        "pytorch_mps_iso_dpo_speed": mps_iso,
        "pytorch_mps_smollm2_135m_dpo_speed": mps_135m,
        "v3_looped_18M": r_loop,
        "v3_std_23M": r_std,
        "v3_ensemble_41M": ens_res,
    }
    (OUT_DIR / "summary_track2_v3.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== TRACK 2 (v3 LS-SIMPO + ENSEMBLE) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
