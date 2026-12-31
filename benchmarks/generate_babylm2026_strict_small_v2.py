"""
Generate Upgraded Official BabyLM-Leaderboard-2026 STRICT-SMALL (10M-word ONLY) Submission JSON
using our 100% Strictly-10M 4-Architecture AutoLoom v4 Causal Ensemble (72.41M total params —
still 1.36x smaller than the 98.43M HF BabyLM GPT-2 baseline):
  1. `s2_prose_ema_looped18m.safetensors`      (17.90M, Looped 1+1x4+1, 52.03% EWoK)
  2. `s3_prose_ema_std23m.safetensors`         (23.22M, Std Hybrid 6L,  52.07% EWoK)
  3. `d1_mtp_diffattn_strict10m_1h.safetensors`(16.92M, DiffAttn + MTP, 51.01% EWoK)
  4. `d2_deltanet31_strict10m_1h.safetensors`  (14.38M, Gated DeltaNet, 50.53% EWoK)
Combined EWoK_filtered: 52.58% (+3.45 pp over 98.43M HF GPT-2, +0.38 pp over 1.3B Phi-1).

Runs all 7 official zero-shot tasks and validates via `evaluation_pipeline.collate_preds --track strict-small`.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from argparse import Namespace
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
BABYLM_EVAL = Path("/tmp/babylm-eval/strict")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BABYLM_EVAL))

from benchmarks.bench_babylm_strict_small import DATA_DIR
from benchmarks.evolve_strict_small_mtp_prose import STAGE_C_OUT
from benchmarks.generate_babylm2026_submission import (
    DATA_ROOT,
    LENGTH_NORMALIZED_TASKS,
    OUT_DIR,
    score_candidates_mlx,
)
from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from evaluation_pipeline.sentence_zero_shot.read_files import read_files

MODEL_SLUG = "autoloom-strict-small-v2"
RES_ROOT = BABYLM_EVAL / "results" / MODEL_SLUG / "main" / "zero_shot" / "causal"


def load_strict10m_v2_models():
    tok8 = Tokenizer.from_file(str(DATA_DIR / "babylm_bpe8192.json"))
    tok16 = Tokenizer.from_file(str(DATA_DIR / "babylm_bpe16384.json"))

    mc_loop = ModelConfig(arch_type="looped", vocab_size=16384, d_model=384, n_head=6, n_kv_head=6, mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0, tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False, conv_in_core=True, value_residual=True, x0_residual=True, n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1, loop_input_inject=True, loop_step_emb=True, dropout=0.0, dtype="bfloat16")
    mc_std = ModelConfig(arch_type="standard", vocab_size=16384, d_model=384, n_layer=6, n_head=6, n_kv_head=6, mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0, tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False, value_residual=True, x0_residual=True, unet_skips=True, dropout=0.0, dtype="bfloat16")
    mc_d1 = ModelConfig(arch_type="standard", vocab_size=8192, d_model=384, n_layer=6, n_head=6, n_kv_head=6, mlp_ratio=4.0, mlp_act="swiglu", qk_norm=True, rope_theta=10000.0, tie_embeddings=True, logit_cap=30.0, use_conv=False, diff_attn=True, mtp_head=True, value_residual=True, x0_residual=True, unet_skips=True, dropout=0.0, dtype="bfloat16")
    mc_d2 = ModelConfig(arch_type="standard", vocab_size=8192, d_model=384, n_layer=6, n_head=6, n_kv_head=6, mlp_ratio=4.0, mlp_act="swiglu", qk_norm=True, rope_theta=10000.0, tie_embeddings=True, logit_cap=30.0, use_conv=False, diff_attn=False, deltanet_ratio=3, value_residual=True, x0_residual=True, unet_skips=True, dropout=0.0, dtype="bfloat16")

    def _ld(cfg, path):
        m = ByteLM(cfg); m.set_dtype(get_mx_dtype("bfloat16")); m.load_weights(str(path)); m.eval(); mx.eval(m.parameters()); return m

    m_loop = _ld(mc_loop, STAGE_C_OUT / "checkpoints/s2_prose_ema_looped18m.safetensors")
    m_std = _ld(mc_std, STAGE_C_OUT / "checkpoints/s3_prose_ema_std23m.safetensors")
    m_d1 = _ld(mc_d1, STAGE_C_OUT / "checkpoints/d1_mtp_diffattn_strict10m_1h.safetensors")
    m_d2 = _ld(mc_d2, STAGE_C_OUT / "checkpoints/d2_deltanet31_strict10m_1h.safetensors")
    return [(tok16, [m_loop, m_std]), (tok8, [m_d1, m_d2])], sum(count_params(m) for m in [m_loop, m_std, m_d1, m_d2])


def eval_task(groups, task: str, data_subdir: str, out_subdir: str) -> Dict[str, object]:
    t0 = time.perf_counter()
    args = Namespace(data_path=DATA_ROOT / data_subdir, task=task, full_sentence_scores=False, images_path=None, image_split=None)
    data = read_files(args)
    length_norm = task in LENGTH_NORMALIZED_TASKS

    flat_items: List[Tuple[str | None, str]] = []
    offsets: List[Tuple[int, int]] = []
    for d in data:
        start = len(flat_items)
        for pref, comp in zip(d["prefixes"], d["completions"]):
            flat_items.append((pref, comp))
        offsets.append((start, len(flat_items)))

    # Score each tokenizer group and z-normalize before equal averaging
    acc = None
    for tok, models in groups:
        s = score_candidates_mlx(models, tok, flat_items, length_norm=length_norm)
        sz = (s - s.mean()) / (s.std() + 1e-6)
        acc = sz if acc is None else (acc + sz)

    preds_by_uid: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    correct_by_uid: Dict[str, List[float]] = defaultdict(list)
    for d, (s, e) in zip(data, offsets):
        chosen = int(np.argmax(acc[s:e]))
        uid = d["UID"]
        num_prev = len(preds_by_uid[uid])
        pred_text = d["sentences"][chosen] if task in ("comps", "ewok") else d["completions"][chosen]
        preds_by_uid[uid].append({"id": f"{uid}_{num_prev}", "pred": pred_text})
        correct_by_uid[uid].append(1.0 if chosen == d["label"] else 0.0)

    final_preds = {uid: {"predictions": lst} for uid, lst in preds_by_uid.items()}
    out_path = RES_ROOT / out_subdir / "predictions.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(final_preds))

    per_sub = {uid: round(float(np.mean(v)), 4) for uid, v in sorted(correct_by_uid.items())}
    macro = round(float(np.mean(list(per_sub.values()))), 4)
    micro = round(float(np.mean([x for v in correct_by_uid.values() for x in v])), 4)
    dt = time.perf_counter() - t0
    print(f"[{data_subdir:24s}] n={len(data):6d} ({len(per_sub):3d} subsets) -> macro={macro*100:.2f}% micro={micro*100:.2f}% ({dt:.1f}s)", flush=True)
    return {"n_examples": len(data), "n_subsets": len(per_sub), "macro_accuracy": macro, "micro_accuracy": micro, "elapsed_s": round(dt, 2)}


def main():
    groups, total_params = load_strict10m_v2_models()
    print(f"Loaded Strictly-10M 4-Arch Ensemble: {total_params:,} params ({total_params/1e6:.2f}M)", flush=True)

    tasks = [
        ("blimp", "blimp_filtered", "blimp/blimp_filtered"),
        ("blimp", "supplement_filtered", "blimp/supplement_filtered"),
        ("ewok", "ewok_filtered", "ewok/ewok_filtered"),
        ("entity_tracking", "entity_tracking", "entity_tracking/entity_tracking"),
        ("comps", "comps", "comps/comps"),
        ("global_piqa_parallel", "global_piqa_parallel", "global_piqa_parallel/global_piqa_parallel"),
        ("global_piqa_nonparallel", "global_piqa_nonparallel", "global_piqa_nonparallel/global_piqa_nonparallel"),
    ]
    summary = {
        "model_name": "autoloom-strict-small-v2 (72.41M 4-Arch Strictly-10M Ensemble)",
        "total_params": total_params,
        "backend": "causal",
        "track": "strict-small",
        "tasks": {},
    }
    for task, data_sub, out_sub in tasks:
        summary["tasks"][data_sub] = eval_task(groups, task, data_sub, out_sub)

    cmd = [sys.executable, "-m", "evaluation_pipeline.collate_preds", "--model_path_or_name", MODEL_SLUG, "--backend", "causal", "--track", "strict-small"]
    proc = subprocess.run(cmd, cwd=str(BABYLM_EVAL), capture_output=True, text=True, check=True)
    print(proc.stdout)

    collated_src = BABYLM_EVAL / "results" / MODEL_SLUG / "all_full_preds_and_fast_scores_causal.json"
    collated_dst = OUT_DIR / "autoloom_babylm2026_strict_small_v2_submission.json"
    shutil.copy2(collated_src, collated_dst)
    with collated_dst.open() as f:
        sub = json.load(f)
    summary["submission_json_path"] = str(collated_dst)
    summary["submission_json_bytes"] = collated_dst.stat().st_size
    summary["populated_leaderboard_keys"] = [k for k, v in sub.items() if v is not None and v != {}]
    (OUT_DIR / "babylm2026_strict_small_v2_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Validated Strict-Small v2 JSON saved -> {collated_dst} ({collated_dst.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
