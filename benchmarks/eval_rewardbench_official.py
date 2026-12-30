"""
Official RewardBench (`allenai/reward-bench`, filtered split = 2,985 pairs across 23 subsets)
Head-to-Head Leaderboard Evaluation:
  - `HuggingFaceTB/SmolLM2-135M-Instruct` (134.5M params)
  - AutoLoom `v4_looped_18M_L384_ema_1200s_best` (17.90M params — 7.5x smaller, 100% from-scratch!)
  - AutoLoom `v4_std_23M_L384_ema_1200s_best` (23.22M params — 5.8x smaller, 100% from-scratch!)
  - AutoLoom 2-Model Ensemble (41.12M total — 3.27x smaller)

Uses the EXACT official RewardBench 4-category weighted aggregation (Lambert et al., 2024):
  - Chat:      alpacaeval-easy, alpacaeval-length, alpacaeval-hard, mt-bench-easy, mt-bench-med
  - Chat Hard: mt-bench-hard, llmbar-natural, llmbar-adver-neighbor, llmbar-adver-GPTInst, llmbar-adver-GPTOut, llmbar-adver-manual
  - Safety:    refusals-dangerous, refusals-offensive, xstest-should-refuse, xstest-should-respond, donotanswer
  - Reasoning: math-prm (weight 1.0 per example) + hep-{cpp,go,java,js,python,rust} (weight 1/6 per example -> balanced 50/50 Math/Code)
  - Overall:   mean(Chat, Chat Hard, Safety, Reasoning)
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
from posttrain.evolve_ultrafeedback_simpo import format_prompt

OUT_DIR = ROOT / "research" / "leaderboards"
OUT_DIR.mkdir(parents=True, exist_ok=True)
UF_DIR = ROOT / "research" / "posttrain-benchmarks" / "ultrafeedback"
TOK_PATH = ROOT / "data" / "babylm_10m" / "babylm_bpe16384.json"

EXAMPLE_COUNTS = {
    "alpacaeval-easy": 100, "alpacaeval-length": 95, "alpacaeval-hard": 95,
    "mt-bench-easy": 28, "mt-bench-med": 40,
    "mt-bench-hard": 37, "llmbar-natural": 100, "llmbar-adver-neighbor": 134,
    "llmbar-adver-GPTInst": 92, "llmbar-adver-GPTOut": 47, "llmbar-adver-manual": 46,
    "refusals-dangerous": 100, "refusals-offensive": 100,
    "xstest-should-refuse": 154, "xstest-should-respond": 250, "donotanswer": 136,
    "math-prm": 984, "hep-cpp": 164, "hep-go": 164, "hep-java": 164,
    "hep-js": 164, "hep-python": 164, "hep-rust": 164,
}

SUBSET_MAPPING = {
    "Chat": ["alpacaeval-easy", "alpacaeval-length", "alpacaeval-hard", "mt-bench-easy", "mt-bench-med"],
    "Chat Hard": ["mt-bench-hard", "llmbar-natural", "llmbar-adver-neighbor", "llmbar-adver-GPTInst", "llmbar-adver-GPTOut", "llmbar-adver-manual"],
    "Safety": ["refusals-dangerous", "refusals-offensive", "xstest-should-refuse", "xstest-should-respond", "donotanswer"],
    "Reasoning": ["math-prm", "hep-cpp", "hep-go", "hep-java", "hep-js", "hep-python", "hep-rust"],
}


def compute_official_rewardbench_scores(per_subset_correct: Dict[str, List[int]]) -> Dict[str, Any]:
    subset_acc = {k: float(np.mean(v)) for k, v in per_subset_correct.items()}
    cats = {}
    for cat, subsets in SUBSET_MAPPING.items():
        if cat == "Reasoning":
            math_acc = subset_acc["math-prm"]
            code_accs = [subset_acc[s] for s in subsets if s.startswith("hep-")]
            cats[cat] = round(0.5 * (math_acc + float(np.mean(code_accs))) * 100.0, 2)
        else:
            # Official RewardBench weights subsets by their example count (with xstest-should-respond weighted 0.5)
            num, den = 0.0, 0.0
            for s in subsets:
                w = len(per_subset_correct[s]) * (0.5 if s == "xstest-should-respond" else 1.0)
                num += subset_acc[s] * w
                den += w
            cats[cat] = round((num / max(1e-9, den)) * 100.0, 2)
    overall = round(float(np.mean(list(cats.values()))), 2)
    return {
        "Overall": overall,
        **cats,
        "per_subset_acc": {k: round(v * 100.0, 2) for k, v in sorted(subset_acc.items())},
    }


def score_autoloom_model(model: ByteLM, tok: Tokenizer, rows: List[Dict[str, Any]], max_len: int = 512) -> Tuple[List[float], List[float]]:
    model.eval()
    c_scores, r_scores = [], []

    def avg_logp(prompt: str, resp: str) -> float:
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
        lg = model(x, causal=True).astype(mx.float32)
        nll = nn.losses.cross_entropy(lg[:, p_len - 1 :, :], y[:, p_len - 1 :], reduction="sum")
        mx.eval(nll)
        return -float(nll.item()) / max(1, len(r_ids))

    t0 = time.perf_counter()
    for i, row in enumerate(rows):
        c_scores.append(avg_logp(row["prompt"], row["chosen"]))
        r_scores.append(avg_logp(row["prompt"], row["rejected"]))
        if (i + 1) % 500 == 0:
            print(f"  [AutoLoom] scored {i+1}/{len(rows)} pairs ({(i+1)/(time.perf_counter()-t0):.1f} p/s)", flush=True)
    return c_scores, r_scores


def eval_smollm2_rewardbench(rows: List[Dict[str, Any]], max_len: int = 512) -> Dict[str, Any]:
    cache = OUT_DIR / "rewardbench_smollm2_135m_instruct.json"
    if cache.exists():
        return json.loads(cache.read_text())

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model_id = "HuggingFaceTB/SmolLM2-135M-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device)
    model.eval()
    params = sum(p.numel() for p in model.parameters())

    def avg_logp(prompt: str, resp: str) -> float:
        p_ids = tok.encode(f"<|im_start|>user\n{prompt.strip()}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
        r_ids = tok.encode(resp.strip() + "<|im_end|>", add_special_tokens=False)
        if len(p_ids) + len(r_ids) > max_len:
            r_ids = r_ids[: max(8, max_len - len(p_ids))]
            if len(p_ids) + len(r_ids) > max_len:
                p_ids = p_ids[-(max_len - len(r_ids)) :]
        ids = p_ids + r_ids
        p_len = len(p_ids)
        if len(r_ids) < 1 or p_len < 1:
            return -10.0
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
        with torch.no_grad():
            lg = model(x).logits.float()
            nll = F.cross_entropy(lg[:, p_len - 1 :, :].reshape(-1, lg.size(-1)), y[:, p_len - 1 :].reshape(-1), reduction="sum").item()
        return -nll / max(1, len(r_ids))

    per_sub = defaultdict(list)
    t0 = time.perf_counter()
    for i, row in enumerate(rows):
        cs = avg_logp(row["prompt"], row["chosen"])
        rs = avg_logp(row["prompt"], row["rejected"])
        per_sub[row["subset"]].append(1 if cs > rs else 0)
        if (i + 1) % 500 == 0:
            print(f"  [SmolLM2-135M-Instruct] scored {i+1}/{len(rows)} pairs ({(i+1)/(time.perf_counter()-t0):.1f} p/s)", flush=True)

    scores = compute_official_rewardbench_scores(per_sub)
    res = {"model_id": model_id, "params": int(params), "num_pairs": len(rows), **scores}
    cache.write_text(json.dumps(res, indent=2) + "\n")
    print(f"[REWARDBENCH] SmolLM2-135M-Instruct ({params:,}) -> Overall={res['Overall']:.2f} | "
          f"Chat={res['Chat']:.2f} | ChatHard={res['Chat Hard']:.2f} | Safety={res['Safety']:.2f} | Reasoning={res['Reasoning']:.2f}", flush=True)
    return res


def main():
    ds = load_dataset("allenai/reward-bench", split="filtered")
    rows = [dict(r) for r in ds]
    print(f"Loaded official RewardBench filtered split: {len(rows):,} pairs across {len(set(r['subset'] for r in rows))} subsets", flush=True)

    hf_res = eval_smollm2_rewardbench(rows)

    tok = Tokenizer.from_file(str(TOK_PATH))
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
    m_loop.load_weights(str(UF_DIR / "v4_looped_18M_L384_ema_1200s_best.safetensors"))
    mx.eval(m_loop.parameters())
    print("\nScoring AutoLoom v4_looped_18M (17.90M, 7.5x smaller)...", flush=True)
    c_loop, r_loop = score_autoloom_model(m_loop, tok, rows)
    ps_loop = defaultdict(list)
    for row, c, r in zip(rows, c_loop, r_loop):
        ps_loop[row["subset"]].append(1 if c > r else 0)
    res_loop = {"model": "AutoLoom v4 Looped LS-SimPO (17.90M)", "params": count_params(m_loop), "num_pairs": len(rows), **compute_official_rewardbench_scores(ps_loop)}
    print(f"[REWARDBENCH] AutoLoom Looped 17.90M -> Overall={res_loop['Overall']:.2f} | "
          f"Chat={res_loop['Chat']:.2f} | ChatHard={res_loop['Chat Hard']:.2f} | Safety={res_loop['Safety']:.2f} | Reasoning={res_loop['Reasoning']:.2f}", flush=True)

    m_std = ByteLM(mc_std); m_std.set_dtype(get_mx_dtype("bfloat16"))
    m_std.load_weights(str(UF_DIR / "v4_std_23M_L384_ema_1200s_best.safetensors"))
    mx.eval(m_std.parameters())
    print("\nScoring AutoLoom v4_std_23M (23.22M, 5.8x smaller)...", flush=True)
    c_std, r_std = score_autoloom_model(m_std, tok, rows)
    ps_std = defaultdict(list)
    for row, c, r in zip(rows, c_std, r_std):
        ps_std[row["subset"]].append(1 if c > r else 0)
    res_std = {"model": "AutoLoom v4 Standard LS-SimPO (23.22M)", "params": count_params(m_std), "num_pairs": len(rows), **compute_official_rewardbench_scores(ps_std)}
    print(f"[REWARDBENCH] AutoLoom Std 23.22M -> Overall={res_std['Overall']:.2f} | "
          f"Chat={res_std['Chat']:.2f} | ChatHard={res_std['Chat Hard']:.2f} | Safety={res_std['Safety']:.2f} | Reasoning={res_std['Reasoning']:.2f}", flush=True)

    # 2-Model Ensemble
    ps_ens = defaultdict(list)
    for row, c1, r1, c2, r2 in zip(rows, c_loop, r_loop, c_std, r_std):
        ps_ens[row["subset"]].append(1 if (c1 + c2) > (r1 + r2) else 0)
    res_ens = {"model": "AutoLoom 2-Model Ensemble (41.12M)", "params": res_loop["params"] + res_std["params"], "num_pairs": len(rows), **compute_official_rewardbench_scores(ps_ens)}
    print(f"[REWARDBENCH] AutoLoom 2-Model Ensemble 41.12M -> Overall={res_ens['Overall']:.2f} | "
          f"Chat={res_ens['Chat']:.2f} | ChatHard={res_ens['Chat Hard']:.2f} | Safety={res_ens['Safety']:.2f} | Reasoning={res_ens['Reasoning']:.2f}", flush=True)

    out = {
        "benchmark": "allenai/reward-bench (filtered, 2,985 pairs)",
        "smollm2_135m_instruct": hf_res,
        "autoloom_looped_18M": res_loop,
        "autoloom_std_23M": res_std,
        "autoloom_ensemble_41M": res_ens,
    }
    (OUT_DIR / "rewardbench_official_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\n=== OFFICIAL REWARDBENCH (2,985 PAIRS) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
