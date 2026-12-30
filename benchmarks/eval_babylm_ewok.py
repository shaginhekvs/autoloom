"""
Official EWoK-core (`ewok-core/ewok-core-1.0`, 4,374 minimal-pair items across 11 world-knowledge domains)
Head-to-Head BabyLM Strict-Small Evaluation:
  - Official HF Baseline: `BabyLM-community/babylm-baseline-10m-gpt2` (98.43M params)
  - AutoLoom 9.02M MLM (10.9x smaller)
  - AutoLoom 16.91M Wide MLM (5.8x smaller)
  - AutoLoom 17.90M Looped Causal (5.5x smaller)
  - AutoLoom 23.22M Standard Causal (4.2x smaller)
  - AutoLoom 4-Model Ensemble (67.05M total — 1.47x smaller)

Exact official EWoK scoring protocol (Ivanova et al., 2024):
  Each row has (Context1, Context2, Target1, Target2) where Context1 matches Target1 and Context2 matches Target2.
  For each target T_i, evaluate conditional logP(T_i | C_1) vs logP(T_i | C_2) (2 minimal pairs per row = 8,748 pairs total;
  or standard EWoK accuracy checking logP(Target1|Context1) > logP(Target1|Context2) and logP(Target2|Context2) > logP(Target2|Context1)).
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Any, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype

OUT_DIR = ROOT / "research" / "leaderboards"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BABY_DIR = ROOT / "research" / "hf-benchmarks" / "babylm-strict-small"


def score_hf_cond_batched(model, tok, device, pairs: List[Tuple[str, str]], bs: int = 64) -> np.ndarray:
    """Compute conditional logP(target | context) for each (context, target) pair."""
    scores = np.zeros(len(pairs), dtype=np.float32)
    for i in range(0, len(pairs), bs):
        chunk = pairs[i : i + bs]
        c_lens = [len(tok.encode(c + " ", add_special_tokens=False)) for c, _ in chunk]
        full_ids = [tok.encode(c + " " + t, add_special_tokens=False)[:192] for c, t in chunk]
        max_l = max(max(len(x) for x in full_ids), 2)
        arr = np.full((len(chunk), max_l), tok.eos_token_id, dtype=np.int64)
        msk = np.zeros((len(chunk), max_l - 1), dtype=np.float32)
        for j, (ids, cl) in enumerate(zip(full_ids, c_lens)):
            L = len(ids)
            arr[j, :L] = ids
            start = max(0, min(cl - 1, L - 2))
            msk[j, start : L - 1] = 1.0
        ids_t = torch.tensor(arr, dtype=torch.long, device=device)
        msk_t = torch.tensor(msk, dtype=torch.float32, device=device)
        with torch.no_grad():
            lg = model(ids_t[:, :-1]).logits.float()
            ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)), ids_t[:, 1:].reshape(-1), reduction="none").reshape(ids_t.size(0), -1)
            nll = (ce * msk_t).sum(dim=-1).cpu().numpy()
        scores[i : i + len(chunk)] = -nll
    return scores


def score_mlx_causal_cond(model: ByteLM, tok: Tokenizer, pairs: List[Tuple[str, str]], bs: int = 128) -> np.ndarray:
    model.eval()
    scores = np.zeros(len(pairs), dtype=np.float32)
    for i in range(0, len(pairs), bs):
        chunk = pairs[i : i + bs]
        c_lens = [len(tok.encode(c + " ").ids) for c, _ in chunk]
        full_ids = [tok.encode(c + " " + t).ids[:192] for c, t in chunk]
        max_l = max(max(len(x) for x in full_ids), 2)
        arr = np.zeros((len(chunk), max_l), dtype=np.int32)
        msk = np.zeros((len(chunk), max_l - 1), dtype=np.float32)
        for j, (ids, cl) in enumerate(zip(full_ids, c_lens)):
            L = len(ids)
            arr[j, :L] = ids
            start = max(0, min(cl - 1, L - 2))
            msk[j, start : L - 1] = 1.0
        lg = model(mx.array(arr[:, :-1], dtype=mx.int32), causal=True).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, mx.array(arr[:, 1:], dtype=mx.int32), reduction="none")
        nll = mx.sum(ce * mx.array(msk, dtype=mx.float32), axis=-1)
        mx.eval(nll)
        scores[i : i + len(chunk)] = -np.array(nll)
    return scores


def score_mlx_mlm_cond_pll(model: ByteLM, tok: Tokenizer, pairs: List[Tuple[str, str]], mask_id: int = 8192, max_rows: int = 256) -> np.ndarray:
    """Conditional PLL over target tokens given context tokens (masking each target token in turn)."""
    model.eval()
    enc_pairs = []
    for c, t in pairs:
        c_ids = tok.encode(c + " ").ids
        t_ids = tok.encode(t).ids
        seq = (c_ids + t_ids)[:128]
        cl = min(len(c_ids), len(seq))
        enc_pairs.append((seq, cl))

    by_len: Dict[int, List[int]] = {}
    for idx, (seq, _) in enumerate(enc_pairs):
        by_len.setdefault(len(seq), []).append(idx)

    scores = np.zeros(len(pairs), dtype=np.float32)
    for L, idxs in by_len.items():
        if L < 2:
            continue
        # Batch masked rows across sentences of equal length L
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
            for p in range(cl, L):
                row = arr.copy()
                row[p] = mask_id
                cur_mats.append(row); cur_pos.append(p); cur_targs.append(seq[p]); cur_owner.append(s_idx)
                if len(cur_mats) >= max_rows:
                    flush()
        flush()
    return scores


def eval_ewok_scores(domains: List[str], s11: np.ndarray, s21: np.ndarray, s22: np.ndarray, s12: np.ndarray) -> Dict[str, Any]:
    """Official EWoK accuracy: pair 1 = (T1|C1 > T1|C2), pair 2 = (T2|C2 > T2|C1)."""
    ok1 = (s11 > s21).astype(np.float32)
    ok2 = (s22 > s12).astype(np.float32)
    by_dom = defaultdict(list)
    for d, a, b in zip(domains, ok1, ok2):
        by_dom[d].extend([float(a), float(b)])
    per_dom = {k: round(float(np.mean(v)), 4) for k, v in sorted(by_dom.items())}
    macro = round(float(np.mean(list(per_dom.values()))), 4)
    micro = round(float(0.5 * (ok1.mean() + ok2.mean())), 4)
    return {"macro_accuracy": macro, "micro_accuracy": micro, "per_domain": per_dom}


def main():
    ds = load_dataset("ewok-core/ewok-core-1.0", split="test")
    domains = [r["Domain"] for r in ds]
    p11 = [(r["Context1"], r["Target1"]) for r in ds]
    p21 = [(r["Context2"], r["Target1"]) for r in ds]
    p22 = [(r["Context2"], r["Target2"]) for r in ds]
    p12 = [(r["Context1"], r["Target2"]) for r in ds]
    print(f"Loaded official EWoK-core: {len(ds):,} rows ({2*len(ds):,} minimal pairs across {len(set(domains))} domains)", flush=True)

    # 1. HF BabyLM GPT-2 Baseline
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    hf_id = "BabyLM-community/babylm-baseline-10m-gpt2"
    tok_hf = AutoTokenizer.from_pretrained(hf_id)
    m_hf = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16).to(device); m_hf.eval()
    hf_params = sum(p.numel() for p in m_hf.parameters())
    t0 = time.perf_counter()
    hf_res = eval_ewok_scores(
        domains,
        score_hf_cond_batched(m_hf, tok_hf, device, p11),
        score_hf_cond_batched(m_hf, tok_hf, device, p21),
        score_hf_cond_batched(m_hf, tok_hf, device, p22),
        score_hf_cond_batched(m_hf, tok_hf, device, p12),
    )
    print(f"[EWoK] HF GPT-2 (98.43M) -> macro={hf_res['macro_accuracy']*100:.2f}% micro={hf_res['micro_accuracy']*100:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
    del m_hf; torch.mps.empty_cache()

    # 2. AutoLoom BabyLM Models
    tok8 = Tokenizer.from_file(str(ROOT / "data/babylm_10m/babylm_bpe8192.json"))
    tok16 = Tokenizer.from_file(str(ROOT / "data/babylm_10m/babylm_bpe16384.json"))
    mc_mlm8 = ModelConfig(arch_type="standard", vocab_size=8193, d_model=256, n_layer=6, n_head=4, n_kv_head=4, mlp_ratio=4.0, mlp_act="swiglu", qk_norm=True, rope_theta=10000.0, tie_embeddings=False, logit_cap=30.0, use_conv=False, value_residual=False, x0_residual=False, unet_skips=False, dropout=0.0, dtype="bfloat16")
    mc_mlm9 = ModelConfig(arch_type="standard", vocab_size=8193, d_model=384, n_layer=6, n_head=6, n_kv_head=6, mlp_ratio=4.0, mlp_act="swiglu", qk_norm=True, rope_theta=10000.0, tie_embeddings=False, logit_cap=30.0, use_conv=False, value_residual=False, x0_residual=False, unet_skips=False, dropout=0.0, dtype="bfloat16")
    mc_loop = ModelConfig(arch_type="looped", vocab_size=16384, d_model=384, n_head=6, n_kv_head=6, mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0, tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False, conv_in_core=True, value_residual=True, x0_residual=True, n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1, loop_input_inject=True, loop_step_emb=True, dropout=0.0, dtype="bfloat16")
    mc_std = ModelConfig(arch_type="standard", vocab_size=16384, d_model=384, n_layer=6, n_head=6, n_kv_head=6, mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0, tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False, value_residual=True, x0_residual=True, unet_skips=True, dropout=0.0, dtype="bfloat16")

    m_mlm8 = ByteLM(mc_mlm8); m_mlm8.set_dtype(get_mx_dtype("bfloat16")); m_mlm8.load_weights(str(BABY_DIR / "checkpoints_v8/v8_mlm_6L256_V8k_21ep_12600s.safetensors"))
    m_mlm9 = ByteLM(mc_mlm9); m_mlm9.set_dtype(get_mx_dtype("bfloat16")); m_mlm9.load_weights(str(BABY_DIR / "checkpoints_v9/v9_mlm_6L384_V8k_6000s.safetensors"))
    m_loop = ByteLM(mc_loop); m_loop.set_dtype(get_mx_dtype("bfloat16")); m_loop.load_weights(str(BABY_DIR / "checkpoints_v5/teacher_looped.safetensors"))
    m_std = ByteLM(mc_std); m_std.set_dtype(get_mx_dtype("bfloat16")); m_std.load_weights(str(BABY_DIR / "checkpoints_v5/teacher_std.safetensors"))
    mx.eval(m_mlm8.parameters(), m_mlm9.parameters(), m_loop.parameters(), m_std.parameters())

    raw = {}
    for name, fn in [
        ("mlm_9M", lambda ps: score_mlx_mlm_cond_pll(m_mlm8, tok8, ps)),
        ("mlm_17M", lambda ps: score_mlx_mlm_cond_pll(m_mlm9, tok8, ps)),
        ("looped_18M", lambda ps: score_mlx_causal_cond(m_loop, tok16, ps)),
        ("std_23M", lambda ps: score_mlx_causal_cond(m_std, tok16, ps)),
    ]:
        t0 = time.perf_counter()
        s11, s21, s22, s12 = fn(p11), fn(p21), fn(p22), fn(p12)
        raw[name] = (s11, s21, s22, s12)
        ev = eval_ewok_scores(domains, s11, s21, s22, s12)
        print(f"[EWoK] AutoLoom {name:10s} -> macro={ev['macro_accuracy']*100:.2f}% micro={ev['micro_accuracy']*100:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 4-model ensemble
    ens_s = [0.5 * (raw["mlm_9M"][i] + raw["mlm_17M"][i]) + 0.5 * (raw["looped_18M"][i] + raw["std_23M"][i]) for i in range(4)]
    ens_ev = eval_ewok_scores(domains, *ens_s)
    print(f"[EWoK] AutoLoom 4-Model Ensemble (67.05M) -> macro={ens_ev['macro_accuracy']*100:.2f}% micro={ens_ev['micro_accuracy']*100:.2f}%", flush=True)

    out = {
        "benchmark": "Official EWoK-core (ewok-core/ewok-core-1.0, 4,374 items = 8,748 minimal pairs, 11 domains)",
        "hf_babylm_10m_gpt2": {"params": int(hf_params), **hf_res},
        "autoloom_mlm_9M": {"params": count_params(m_mlm8), **eval_ewok_scores(domains, *raw["mlm_9M"])},
        "autoloom_mlm_17M": {"params": count_params(m_mlm9), **eval_ewok_scores(domains, *raw["mlm_17M"])},
        "autoloom_looped_18M": {"params": count_params(m_loop), **eval_ewok_scores(domains, *raw["looped_18M"])},
        "autoloom_std_23M": {"params": count_params(m_std), **eval_ewok_scores(domains, *raw["std_23M"])},
        "autoloom_4model_ensemble_67M": {"params": count_params(m_mlm8)+count_params(m_mlm9)+count_params(m_loop)+count_params(m_std), **ens_ev},
    }
    (OUT_DIR / "babylm_ewok_core.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\n=== OFFICIAL EWOK-CORE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
