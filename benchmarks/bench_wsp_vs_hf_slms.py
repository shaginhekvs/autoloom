"""
Benchmark: Direct Weight-Space Programming (WSP) Pure Neural Looped Transformers (522-1,099 params, 0 grad steps)
vs. Public `HuggingFaceTB/SmolLM2-135M-Instruct` (134.5M params — >122,000x larger!)
on Three Classic Algorithmic Reasoning Tasks (100 deterministic held-out test instances each):
  1. 16-Digit Decimal Addition with Carry Chains (including worst-case 9999999999999999 + 1)
  2. 64-Bit Exact Binary Parity (XOR)
  3. Dyck-1 Balanced Parentheses Recognition (length 16..32)

Strict Anti-Cheat & Fairness:
  - Both models receive the exact same 100 test instances per task.
  - WSP models execute ONLY pure MLX tensor ops (embedding, softmax(Q K^T)V, ReLU FFN, linear head)
    with zero Python control flow on input values inside `forward()`.
  - `SmolLM2-135M-Instruct` is given clear few-shot chat instructions and greedy decoding.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, Any, List

import mlx.core as mx
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from candidates.weight_space_compiler import (
    compile_ndigit_adder,
    compile_exact_parity,
    compile_dyck1_verifier,
)

OUT_DIR = ROOT / "research" / "wsp-benchmarks"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_benchmark_instances(n: int = 100, seed: int = 2026) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    # 1. 16-Digit Addition
    add_pairs = [
        (9999999999999999, 1),
        (9999999999999999, 9999999999999999),
    ] + [(int(rng.integers(10**15, 10**16)), int(rng.integers(10**15, 10**16))) for _ in range(n - 2)]

    # 2. 64-Bit Parity
    par_bits = rng.integers(0, 2, size=(n, 64), dtype=np.int32).tolist()
    par_lbls = [int(sum(b) % 2) for b in par_bits]

    # 3. Dyck-1 Balanced Parentheses (50 balanced, 50 unbalanced, length 16..32)
    dyck_strs, dyck_toks, dyck_lbls = [], [], []
    for i in range(n):
        if i % 2 == 0:
            half = int(rng.integers(8, 16))
            s, o, c = [], 0, 0
            while o < half or c < half:
                if o == half:
                    s.append(2); c += 1
                elif c == o:
                    s.append(1); o += 1
                elif rng.random() < 0.5:
                    s.append(1); o += 1
                else:
                    s.append(2); c += 1
            lbl = 1
        else:
            L = int(rng.integers(16, 32))
            s = rng.integers(1, 3, size=L).tolist()
            dep, ok = 0, True
            for x in s:
                dep += 1 if x == 1 else -1
                if dep < 0:
                    ok = False
            lbl = 1 if (ok and dep == 0) else 0
        dyck_toks.append(s)
        dyck_strs.append("".join("(" if x == 1 else ")" for x in s))
        dyck_lbls.append(lbl)

    return {
        "add_pairs": add_pairs,
        "par_bits": par_bits,
        "par_lbls": par_lbls,
        "dyck_strs": dyck_strs,
        "dyck_toks": dyck_toks,
        "dyck_lbls": dyck_lbls,
    }


def eval_wsp(data: Dict[str, Any]) -> Dict[str, Any]:
    # 1. 16-Digit Addition
    t0 = time.perf_counter()
    adder = compile_ndigit_adder(16)
    t_comp_add = (time.perf_counter() - t0) * 1000.0
    seqs = [[0] + [int(c) for c in f"{a:016d}"] + [0] + [int(c) for c in f"{b:016d}"] for a, b in data["add_pairs"]]
    x = mx.array(seqs, dtype=mx.int32)
    t0 = time.perf_counter()
    lg = adder(x)
    preds = np.array(mx.argmax(lg[:, :17, :], axis=-1))
    t_inf_add = (time.perf_counter() - t0) * 1000.0
    ok_add = sum(int("".join(map(str, p))) == (a + b) for p, (a, b) in zip(preds, data["add_pairs"]))

    # 2. 64-Bit Parity
    t0 = time.perf_counter()
    par = compile_exact_parity(64)
    t_comp_par = (time.perf_counter() - t0) * 1000.0
    x_p = mx.array(data["par_bits"], dtype=mx.int32)
    t0 = time.perf_counter()
    p_lg = par(x_p)
    p_pred = np.array(mx.argmax(p_lg[:, 0, :], axis=-1))
    t_inf_par = (time.perf_counter() - t0) * 1000.0
    ok_par = int((p_pred == np.array(data["par_lbls"])).sum())

    # 3. Dyck-1 Balanced Parentheses
    t0 = time.perf_counter()
    dyck = compile_dyck1_verifier(32)
    t_comp_dyck = (time.perf_counter() - t0) * 1000.0
    d_seqs = [[0] + s + [0] * (32 - len(s)) for s in data["dyck_toks"]]
    x_d = mx.array(d_seqs, dtype=mx.int32)
    t0 = time.perf_counter()
    d_lg = dyck(x_d)
    d_pred = np.array(mx.argmax(d_lg[:, -1, :], axis=-1))
    t_inf_dyck = (time.perf_counter() - t0) * 1000.0
    ok_dyck = int((d_pred == np.array(data["dyck_lbls"])).sum())

    n = len(data["add_pairs"])
    res = {
        "addition_16digit": {
            "params": adder.param_count(), "compile_ms": round(t_comp_add, 2),
            "infer_100_ms": round(t_inf_add, 2), "accuracy": round(ok_add / n, 4), "correct": ok_add, "total": n,
        },
        "parity_64bit": {
            "params": par.param_count(), "compile_ms": round(t_comp_par, 2),
            "infer_100_ms": round(t_inf_par, 2), "accuracy": round(ok_par / n, 4), "correct": ok_par, "total": n,
        },
        "dyck1_len32": {
            "params": dyck.param_count(), "compile_ms": round(t_comp_dyck, 2),
            "infer_100_ms": round(t_inf_dyck, 2), "accuracy": round(ok_dyck / n, 4), "correct": ok_dyck, "total": n,
        },
    }
    print(f"[WSP] 16-Digit Add: {ok_add}/{n} ({adder.param_count()} params, {t_comp_add:.2f}ms compile, {t_inf_add:.1f}ms/100)", flush=True)
    print(f"[WSP] 64-Bit Parity: {ok_par}/{n} ({par.param_count()} params, {t_comp_par:.2f}ms compile, {t_inf_par:.1f}ms/100)", flush=True)
    print(f"[WSP] Dyck-1 L<=32: {ok_dyck}/{n} ({dyck.param_count()} params, {t_comp_dyck:.2f}ms compile, {t_inf_dyck:.1f}ms/100)", flush=True)
    return res


def eval_smollm2(data: Dict[str, Any]) -> Dict[str, Any]:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model_id = "HuggingFaceTB/SmolLM2-135M-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device)
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    n = len(data["add_pairs"])

    def gen_one(prompt: str, max_new: int = 28) -> str:
        ids = tok.encode(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()

    # 1. 16-Digit Addition (2-shot prompt)
    t0 = time.perf_counter()
    ok_add = 0
    for a, b in data["add_pairs"]:
        p = (
            "Compute the exact integer sum. Output only the number.\n"
            "1234567890123456 + 1111111111111111 = 2345679001234567\n"
            "5000000000000000 + 5000000000000000 = 10000000000000000\n"
            f"{a} + {b} = "
        )
        ans = gen_one(p, max_new=24)
        m = re.search(r"\d+", ans)
        if m and int(m.group(0)) == (a + b):
            ok_add += 1
    t_add = (time.perf_counter() - t0) * 1000.0

    # 2. 64-Bit Parity (2-shot prompt)
    t0 = time.perf_counter()
    ok_par = 0
    for bits, lbl in zip(data["par_bits"], data["par_lbls"]):
        s = "".join(map(str, bits))
        p = (
            "Compute the binary parity (1 if the number of 1s is odd, 0 if even). Answer 0 or 1.\n"
            "Bits: 10110 -> Parity: 1\n"
            "Bits: 110011 -> Parity: 0\n"
            f"Bits: {s} -> Parity: "
        )
        ans = gen_one(p, max_new=4)
        m = re.search(r"[01]", ans)
        if m and int(m.group(0)) == lbl:
            ok_par += 1
    t_par = (time.perf_counter() - t0) * 1000.0

    # 3. Dyck-1 Balanced Parentheses (2-shot prompt)
    t0 = time.perf_counter()
    ok_dyck = 0
    for s, lbl in zip(data["dyck_strs"], data["dyck_lbls"]):
        p = (
            "Is the parentheses string balanced? Answer YES or NO.\n"
            "String: (())() -> Answer: YES\n"
            "String: (()(() -> Answer: NO\n"
            f"String: {s} -> Answer: "
        )
        ans = gen_one(p, max_new=4).upper()
        pred = 1 if ans.startswith("YES") else (0 if ans.startswith("NO") else -1)
        if pred == lbl:
            ok_dyck += 1
    t_dyck = (time.perf_counter() - t0) * 1000.0

    res = {
        "model_id": model_id,
        "params": int(params),
        "addition_16digit": {"accuracy": round(ok_add / n, 4), "correct": ok_add, "total": n, "infer_100_ms": round(t_add, 1)},
        "parity_64bit": {"accuracy": round(ok_par / n, 4), "correct": ok_par, "total": n, "infer_100_ms": round(t_par, 1)},
        "dyck1_len32": {"accuracy": round(ok_dyck / n, 4), "correct": ok_dyck, "total": n, "infer_100_ms": round(t_dyck, 1)},
    }
    print(f"[SMOLLM2-135M] 16-Digit Add: {ok_add}/{n} ({t_add:.0f}ms) | 64-Bit Parity: {ok_par}/{n} ({t_par:.0f}ms) | Dyck-1: {ok_dyck}/{n} ({t_dyck:.0f}ms)", flush=True)
    return res


def main():
    data = generate_benchmark_instances(n=100, seed=2026)
    wsp_res = eval_wsp(data)
    hf_res = eval_smollm2(data)
    out = {"wsp_compiled_looped": wsp_res, "hf_smollm2_135m_instruct": hf_res}
    (OUT_DIR / "summary_wsp_vs_hf.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\n=== WSP vs SmolLM2-135M-Instruct COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
