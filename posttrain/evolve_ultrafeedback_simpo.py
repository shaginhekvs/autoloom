"""
Track 2 — End-to-End From-Scratch AutoLoom Post-Training (Base -> SFT -> SimPO/ORPO)
vs. Public `HuggingFaceTB/SmolLM2-135M-Instruct` (134.5M params, 53.20% on UltraFeedback test_prefs)
AND vs. a Clean PyTorch MPS DPO Baseline (for wall-clock post-training speedup).

Strict Anti-Cheat Rules:
  - AutoLoom starts ONLY from our own saved from-scratch AutoLoom Looped Base checkpoint
    (`research/hf-benchmarks/babylm-strict-small/checkpoints_v5/teacher_looped.safetensors`,
    17.90M params — 7.5x smaller than SmolLM2-135M-Instruct, ZERO external pretrained weights!).
  - Trains strictly on `HuggingFaceH4/ultrafeedback_binarized` `train_prefs` (zero overlap with `test_prefs`).
  - Evaluates on the EXACT SAME 500 held-out `test_prefs` pairs as `SmolLM2-135M-Instruct`.
  - Verifies pre- and post-training causal perturbation guard (`prefix_max_abs_diff = 0.0`).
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
from datasets import load_dataset
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.mlx_optimizers import HybridMuonAdamW
from candidates.run_mlx_trial import clip_grads_tree
from harness.run_bpe_horizon import verify_bpe_causality

OUT_DIR = ROOT / "research" / "posttrain-benchmarks" / "ultrafeedback"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = ROOT / "data" / "posttrain"
DATA_DIR.mkdir(parents=True, exist_ok=True)

TOK_PATH = ROOT / "data" / "babylm_10m" / "babylm_bpe16384.json"
BASE_CKPT = ROOT / "research" / "hf-benchmarks" / "babylm-strict-small" / "checkpoints_v5" / "teacher_looped.safetensors"


def format_prompt(p: str) -> str:
    return f"User: {p.strip()}\nAssistant: "


def prepare_ultrafeedback_train(tok: Tokenizer, max_len: int = 256, max_pairs: int = 40000) -> Dict[str, np.ndarray]:
    cache = DATA_DIR / f"uf_train_bpe16k_L{max_len}.npz"
    if cache.exists():
        d = np.load(cache)
        return {k: d[k] for k in d.files}

    ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")
    c_ids_list, c_mask_list = [], []
    r_ids_list, r_mask_list = [], []

    for row in ds:
        cm, rm = row["chosen"], row["rejected"]
        if len(cm) < 2 or len(rm) < 2:
            continue
        p_txt = format_prompt(cm[0]["content"])
        c_txt = cm[-1]["content"].strip() + "\n"
        r_txt = rm[-1]["content"].strip() + "\n"
        if not c_txt.strip() or not r_txt.strip():
            continue
        p_ids = tok.encode(p_txt).ids
        if len(p_ids) > max_len // 2:
            p_ids = p_ids[: max_len // 2]
        c_r = tok.encode(c_txt).ids[: max_len - len(p_ids)]
        r_r = tok.encode(r_txt).ids[: max_len - len(p_ids)]
        if len(c_r) < 4 or len(r_r) < 4:
            continue

        def pad_pair(p, r):
            seq = p + r
            L = len(seq)
            arr = np.zeros(max_len, dtype=np.int32)
            arr[:L] = seq
            # Mask over target positions (shifted by 1): response tokens are indices [len(p)-1 .. L-2]
            m = np.zeros(max_len - 1, dtype=np.float32)
            m[len(p) - 1 : L - 1] = 1.0
            return arr, m

        ca, cmask = pad_pair(p_ids, c_r)
        ra, rmask = pad_pair(p_ids, r_r)
        c_ids_list.append(ca); c_mask_list.append(cmask)
        r_ids_list.append(ra); r_mask_list.append(rmask)
        if len(c_ids_list) >= max_pairs:
            break

    out = {
        "c_ids": np.stack(c_ids_list),
        "c_mask": np.stack(c_mask_list),
        "r_ids": np.stack(r_ids_list),
        "r_mask": np.stack(r_mask_list),
    }
    np.savez(cache, **out)
    print(f"[UF-Train] Cached {len(c_ids_list):,} tokenized preference pairs (L={max_len})", flush=True)
    return out


def eval_autoloom_ultrafeedback(model: ByteLM, tok: Tokenizer, pairs: List[Dict[str, str]], max_len: int = 512) -> Dict[str, Any]:
    model.eval()

    def score_resp(prompt: str, resp: str) -> Tuple[float, float]:
        p_ids = tok.encode(format_prompt(prompt)).ids
        r_ids = tok.encode(resp.strip() + "\n").ids
        if len(p_ids) + len(r_ids) > max_len:
            r_ids = r_ids[: max(8, max_len - len(p_ids))]
            if len(p_ids) + len(r_ids) > max_len:
                p_ids = p_ids[-(max_len - len(r_ids)) :]
        ids = p_ids + r_ids
        p_len = len(p_ids)
        if len(r_ids) < 1 or p_len < 1:
            return -10.0, -100.0
        x = mx.array([ids[:-1]], dtype=mx.int32)
        y = mx.array([ids[1:]], dtype=mx.int32)
        lg = model(x, causal=True).astype(mx.float32)
        resp_lg = lg[:, p_len - 1 :, :]
        resp_y = y[:, p_len - 1 :]
        nll = nn.losses.cross_entropy(resp_lg, resp_y, reduction="sum")
        mx.eval(nll)
        n = resp_y.shape[1]
        val = float(nll.item())
        return -val / max(1, n), -val

    correct_norm, correct_sum = 0, 0
    margins = []
    for pair in pairs:
        c_avg, c_sum = score_resp(pair["prompt"], pair["chosen"])
        r_avg, r_sum = score_resp(pair["prompt"], pair["rejected"])
        if c_avg > r_avg:
            correct_norm += 1
        if c_sum > r_sum:
            correct_sum += 1
        margins.append(c_avg - r_avg)

    return {
        "num_pairs": len(pairs),
        "pref_acc_length_norm": round(correct_norm / len(pairs), 4),
        "pref_acc_raw_sum": round(correct_sum / len(pairs), 4),
        "mean_logp_margin": round(float(np.mean(margins)), 4),
    }


def benchmark_pytorch_mps_dpo_speed(train_data: Dict[str, np.ndarray], budget_s: float = 120.0) -> Dict[str, Any]:
    """Clean PyTorch MPS fp32 DPO baseline (policy + frozen ref, 6L/384d ~17.9M params) for wall-clock speedup."""
    cache = OUT_DIR / "pytorch_mps_dpo_speed.json"
    if cache.exists():
        return json.loads(cache.read_text())

    device = torch.device("mps")
    V, d, nl, nh = 16384, 384, 6, 6

    class CleanGPT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.wte = torch.nn.Embedding(V, d)
            self.wpe = torch.nn.Embedding(256, d)
            enc = torch.nn.TransformerEncoderLayer(
                d_model=d, nhead=nh, dim_feedforward=4 * d, dropout=0.0,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.blocks = torch.nn.TransformerEncoder(enc, num_layers=nl)
            self.ln_f = torch.nn.LayerNorm(d)
            self.head = torch.nn.Linear(d, V, bias=False)

        def forward(self, idx):
            B, T = idx.shape
            pos = torch.arange(T, device=idx.device)[None, :]
            x = self.wte(idx) + self.wpe(pos)
            mask = torch.nn.Transformer.generate_square_subsequent_mask(T, device=idx.device)
            x = self.blocks(x, mask=mask, is_causal=True)
            return self.head(self.ln_f(x))

    policy = CleanGPT().to(device)
    ref = CleanGPT().to(device)
    ref.load_state_dict(policy.state_dict())
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    params = sum(p.numel() for p in policy.parameters())
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-4, weight_decay=0.01)

    def seq_logp(m, ids, mask):
        lg = m(ids[:, :-1])
        ce = F.cross_entropy(lg.reshape(-1, V), ids[:, 1:].reshape(-1), reduction="none").reshape(ids.size(0), -1)
        return -(ce * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)

    bs = 16
    rng = np.random.default_rng(1337)
    N = len(train_data["c_ids"])
    elapsed, steps, pairs_seen = 0.0, 0, 0
    while elapsed < budget_s:
        idx = rng.integers(0, N, size=bs)
        c_ids = torch.tensor(train_data["c_ids"][idx], dtype=torch.long, device=device)
        c_m = torch.tensor(train_data["c_mask"][idx], dtype=torch.float32, device=device)
        r_ids = torch.tensor(train_data["r_ids"][idx], dtype=torch.long, device=device)
        r_m = torch.tensor(train_data["r_mask"][idx], dtype=torch.float32, device=device)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        pi_c = seq_logp(policy, c_ids, c_m)
        pi_r = seq_logp(policy, r_ids, r_m)
        with torch.no_grad():
            ref_c = seq_logp(ref, c_ids, c_m)
            ref_r = seq_logp(ref, r_ids, r_m)
        logits_dpo = 0.1 * ((pi_c - ref_c) - (pi_r - ref_r))
        loss = -F.logsigmoid(logits_dpo).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        torch.mps.synchronize()
        elapsed += time.perf_counter() - t0
        steps += 1
        pairs_seen += bs

    res = {
        "backend": "PyTorch MPS fp32 DPO (policy + ref)",
        "params": int(params),
        "batch_size": bs,
        "seq_len": 256,
        "elapsed_s": round(elapsed, 2),
        "steps": steps,
        "pairs_seen": pairs_seen,
        "pairs_per_sec": round(pairs_seen / elapsed, 2),
    }
    cache.write_text(json.dumps(res, indent=2) + "\n")
    print(f"[PYTORCH-MPS-DPO] params={params:,} | {res['pairs_per_sec']:.1f} pairs/s ({pairs_seen} pairs in {elapsed:.1f}s)", flush=True)
    return res


def run_autoloom_simpo(
    label: str,
    train_data: Dict[str, np.ndarray],
    test_pairs: List[Dict[str, str]],
    tok: Tokenizer,
    hf_target_acc: float,
    mps_pairs_per_sec: float,
    budget_s: float = 600.0,
    beta: float = 2.0,
    gamma: float = 0.5,
    sft_coef: float = 0.25,
    lr_adam: float = 5e-4,
    lr_muon: float = 4e-3,
    batch_size: int = 32,
) -> Dict[str, Any]:
    mx.random.seed(1337)
    np.random.seed(1337)

    mc = ModelConfig(
        arch_type="looped", vocab_size=16384, d_model=384, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        conv_in_core=True, value_residual=True, x0_residual=True,
        n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
        loop_input_inject=True, loop_step_emb=True, dropout=0.10, dtype="bfloat16",
    )
    model = ByteLM(mc)
    model.set_dtype(get_mx_dtype(mc.dtype))
    # Load OUR OWN from-scratch AutoLoom BabyLM base checkpoint (zero external weights!)
    model.load_weights(str(BASE_CKPT))
    model.eval()
    mx.eval(model.parameters())
    params = count_params(model)

    def logits_fn(x_np: np.ndarray) -> np.ndarray:
        model.eval()
        out = model(mx.array(x_np, dtype=mx.int32), causal=True).astype(mx.float32)
        mx.eval(out)
        return np.array(out)

    sample = train_data["c_ids"][:1, :128]
    guard_pre = verify_bpe_causality(logits_fn, sample, vocab_size=mc.vocab_size)
    assert guard_pre["passed"]
    base_ev = eval_autoloom_ultrafeedback(model, tok, test_pairs)
    print(f"[{label}] Loaded AutoLoom Base ({params:,} params, 7.5x smaller than SmolLM2-135M) | "
          f"Base PrefAcc={base_ev['pref_acc_length_norm']*100:.2f}% | Target >= {hf_target_acc*1.20*100:.2f}%", flush=True)

    opt = HybridMuonAdamW(
        model.parameters(), use_muon=True, lr_adam=lr_adam, lr_muon=lr_muon,
        ns_steps=2, weight_decay=0.05,
    )
    mx.eval(opt.state)

    def simpo_loss_fn(m, c_ids, c_mask, r_ids, r_mask):
        # Single batched forward over [chosen; rejected] -> 2x fewer kernel launches, ZERO ref model!
        both = mx.concatenate([c_ids[:, :-1], r_ids[:, :-1]], axis=0)
        targets = mx.concatenate([c_ids[:, 1:], r_ids[:, 1:]], axis=0)
        masks = mx.concatenate([c_mask, r_mask], axis=0)
        lg = m(both, causal=True).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, targets, reduction="none")
        avg_nll = mx.sum(ce * masks, axis=-1) / mx.maximum(mx.sum(masks, axis=-1), mx.array(1.0, dtype=mx.float32))
        B = c_ids.shape[0]
        c_nll = avg_nll[:B]
        r_nll = avg_nll[B:]
        # avg_logp = -avg_nll -> margin = beta * (avg_logp_c - avg_logp_r) - gamma = beta * (r_nll - c_nll) - gamma
        margin = beta * (r_nll - c_nll) - gamma
        # -log(sigmoid(margin)) = softplus(-margin)
        pref_loss = mx.mean(nn.softplus(-margin))
        sft_loss = mx.mean(c_nll)
        return pref_loss + sft_coef * sft_loss

    vg = nn.value_and_grad(model, simpo_loss_fn)

    def raw_fb(c_ids, c_mask, r_ids, r_mask):
        l, g = vg(model, c_ids, c_mask, r_ids, r_mask)
        return l, clip_grads_tree(g, 1.0)

    cfb = mx.compile(raw_fb, inputs=[model.state, mx.random.state], outputs=[model.state, mx.random.state])

    N = len(train_data["c_ids"])
    rng = np.random.default_rng(1337)
    elapsed, step, pairs_seen = 0.0, 0, 0
    probe_marks = [60.0, 120.0, 240.0, 360.0, 480.0, 600.0]
    mi = 0
    curve = []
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

        idx = rng.integers(0, N, size=batch_size)
        t0 = time.perf_counter()
        l, g = cfb(
            mx.array(train_data["c_ids"][idx], dtype=mx.int32),
            mx.array(train_data["c_mask"][idx], dtype=mx.float32),
            mx.array(train_data["r_ids"][idx], dtype=mx.int32),
            mx.array(train_data["r_mask"][idx], dtype=mx.float32),
        )
        model.update(opt.apply_gradients(model.parameters(), g, lr_arr, muon_mom_override=mom_arr))
        mx.eval(l, model.state, opt.state)
        elapsed += time.perf_counter() - t0
        step += 1
        pairs_seen += batch_size

        if mi < len(probe_marks) and elapsed >= probe_marks[mi]:
            model.eval()
            ev = eval_autoloom_ultrafeedback(model, tok, test_pairs)
            pps = pairs_seen / elapsed
            rel_gain = (ev["pref_acc_length_norm"] / hf_target_acc - 1.0) * 100.0
            curve.append({
                "t": round(elapsed, 1), "pairs_seen": pairs_seen, "pairs_per_sec": round(pps, 1),
                "loss": round(float(l.item()), 4), "pref_acc": ev["pref_acc_length_norm"],
                "margin": ev["mean_logp_margin"],
            })
            print(f"[{label}] t={elapsed:5.1f}s step={step:4d} pairs={pairs_seen:6,d} ({pps:5.1f} p/s = {pps/mps_pairs_per_sec:.1f}x MPS) "
                  f"loss={float(l.item()):.3f} PrefAcc={ev['pref_acc_length_norm']*100:.2f}% ({rel_gain:+.1f}% vs HF) margin={ev['mean_logp_margin']:+.3f}", flush=True)
            model.train()
            while mi < len(probe_marks) and elapsed >= probe_marks[mi]:
                mi += 1

    model.eval()
    ckpt_path = OUT_DIR / f"{label}.safetensors"
    model.save_weights(str(ckpt_path))
    guard_post = verify_bpe_causality(logits_fn, sample, vocab_size=mc.vocab_size)
    final_ev = eval_autoloom_ultrafeedback(model, tok, test_pairs)
    acc = final_ev["pref_acc_length_norm"]
    pps = pairs_seen / elapsed
    rel_gain = (acc / hf_target_acc - 1.0) * 100.0
    err_red = ((1.0 - hf_target_acc) - (1.0 - acc)) / (1.0 - hf_target_acc) * 100.0
    res = {
        "label": label,
        "base_checkpoint": str(BASE_CKPT.relative_to(ROOT)),
        "params": params,
        "train_seconds": round(elapsed, 2),
        "pairs_seen": pairs_seen,
        "pairs_per_sec": round(pps, 2),
        "throughput_speedup_vs_pytorch_mps_dpo": round(pps / mps_pairs_per_sec, 2),
        "guards": {"causal_pre": guard_pre, "causal_post": guard_post},
        "base_eval": base_ev,
        "final_eval": final_ev,
        "hf_smollm2_instruct_acc": hf_target_acc,
        "rel_acc_gain_pct": round(rel_gain, 2),
        "rel_err_reduction_pct": round(err_red, 2),
        "beat_20pct_rel_acc": bool(guard_post["passed"] and acc >= hf_target_acc * 1.20),
        "curve": curve,
    }
    (OUT_DIR / f"{label}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[{label}] DONE PrefAcc={acc*100:.2f}% vs SmolLM2-135M-Instruct={hf_target_acc*100:.2f}% "
          f"(rel_gain={rel_gain:+.2f}%, err_red={err_red:+.2f}%, speed={pps/mps_pairs_per_sec:.1f}x MPS) | BEAT_20PCT={res['beat_20pct_rel_acc']}", flush=True)
    return res


def main():
    baselines = json.loads((ROOT / "research" / "posttrain-benchmarks" / "hf_posttrain_baselines.json").read_text())
    hf_target_acc = baselines["ultrafeedback_500"]["smollm2_135m_instruct"]["pref_acc_length_norm"]
    test_pairs = json.loads((DATA_DIR / "ultrafeedback_test_500.json").read_text())
    tok = Tokenizer.from_file(str(TOK_PATH))
    train_data = prepare_ultrafeedback_train(tok, max_len=256, max_pairs=40000)

    mps_res = benchmark_pytorch_mps_dpo_speed(train_data, budget_s=120.0)
    al_res = run_autoloom_simpo(
        "autoloom_e2e_looped_18M_simpo_600s",
        train_data, test_pairs, tok,
        hf_target_acc=hf_target_acc,
        mps_pairs_per_sec=mps_res["pairs_per_sec"],
        budget_s=600.0,
    )
    summary = {
        "hf_smollm2_135m_instruct": baselines["ultrafeedback_500"]["smollm2_135m_instruct"],
        "pytorch_mps_dpo_speed": mps_res,
        "autoloom_simpo": al_res,
    }
    (OUT_DIR / "summary_track2.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== TRACK 2 (ULTRAFEEDBACK E2E SIMPO) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
