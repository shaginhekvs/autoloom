"""
Generate an Official BabyLM-Leaderboard-2026 Strict-Small Submission JSON
using the exact official `babylm-org/babylm-eval` data loaders (`read_files.py`),
scoring rules (`compute_results.py`), and validator/collator (`collate_preds.py`).

Evaluates AutoLoom Causal 2-Model Ensemble (17.90M Looped + 23.22M Std = 41.12M,
2.39x smaller than `BabyLM-community/babylm-baseline-10m-gpt2` 98.43M) across all 7
official BabyLM 2026 Strict-Small zero-shot benchmarks:
  1. BLiMP Filtered (67 subtasks)
  2. BLiMP Supplement Filtered (5 subtasks)
  3. EWoK Filtered (11 domains)
  4. Entity Tracking (18 subsets)
  5. COMPS (4 subsets)
  6. Global PIQA Parallel (103 items, length-normalized)
  7. Global PIQA Nonparallel (100 items, length-normalized)

Outputs:
  - /tmp/babylm-eval/strict/results/autoloom-strict-small/all_full_preds_and_fast_scores_causal.json
  - research/leaderboards/autoloom_babylm2026_strict_small_submission.json
  - research/leaderboards/babylm2026_zero_shot_summary.json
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
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
BABYLM_EVAL = Path("/tmp/babylm-eval/strict")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BABYLM_EVAL))

from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from evaluation_pipeline.sentence_zero_shot.read_files import read_files

BABY_DIR = ROOT / "research" / "hf-benchmarks" / "babylm-strict-small"
OUT_DIR = ROOT / "research" / "leaderboards"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RES_ROOT = BABYLM_EVAL / "results" / "autoloom-strict-small" / "main" / "zero_shot" / "causal"
DATA_ROOT = BABYLM_EVAL / "evaluation_data" / "full_eval"

LENGTH_NORMALIZED_TASKS = {"global_piqa_parallel", "global_piqa_nonparallel"}


def load_models():
    tok16 = Tokenizer.from_file(str(ROOT / "data/babylm_10m/babylm_bpe16384.json"))
    mc_loop = ModelConfig(
        arch_type="looped", vocab_size=16384, d_model=384, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4,
        conv_gated=False, conv_in_core=True, value_residual=True, x0_residual=True,
        n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
        loop_input_inject=True, loop_step_emb=True, dropout=0.0, dtype="bfloat16",
    )
    mc_std = ModelConfig(
        arch_type="standard", vocab_size=16384, d_model=384, n_layer=6, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4,
        conv_gated=False, value_residual=True, x0_residual=True, unet_skips=True,
        dropout=0.0, dtype="bfloat16",
    )
    m_loop = ByteLM(mc_loop); m_loop.set_dtype(get_mx_dtype("bfloat16"))
    m_loop.load_weights(str(BABY_DIR / "checkpoints_v5/teacher_looped.safetensors"))
    m_loop.eval()
    m_std = ByteLM(mc_std); m_std.set_dtype(get_mx_dtype("bfloat16"))
    m_std.load_weights(str(BABY_DIR / "checkpoints_v5/teacher_std.safetensors"))
    m_std.eval()
    mx.eval(m_loop.parameters(), m_std.parameters())
    return tok16, [m_loop, m_std]


def score_candidates_mlx(
    models: List[ByteLM],
    tok: Tokenizer,
    items: List[Tuple[str | None, str]],
    length_norm: bool = False,
    bs: int = 256,
    max_seq: int = 256,
) -> np.ndarray:
    """
    Score a flat list of (prefix_or_None, completion) pairs with an ensemble of MLX causal models.
    Matches `evaluation_pipeline/sentence_zero_shot/compute_results.py`:
      - If prefix is None: sum of token log-probs over the full completion sentence.
      - If prefix is not None: sum of conditional log-probs over completion tokens given prefix.
      - If length_norm: divide by number of scored completion tokens.
    """
    n = len(items)
    # Pre-tokenize and group by length bucket for fast batched MLX inference
    enc_ids: List[List[int]] = []
    starts: List[int] = []
    for pref, comp in items:
        if pref is None:
            ids = tok.encode(comp).ids[:max_seq]
            st = 0
        else:
            p_ids = tok.encode(pref).ids
            full_text = pref + comp if comp.startswith(" ") else (pref + " " + comp)
            ids = tok.encode(full_text).ids[:max_seq]
            st = max(0, min(len(p_ids) - 1, len(ids) - 2))
        if len(ids) < 2:
            ids = ids + [0] * (2 - len(ids))
        enc_ids.append(ids)
        starts.append(st)

    order = sorted(range(n), key=lambda i: len(enc_ids[i]))
    scores = np.zeros(n, dtype=np.float32)

    for i in range(0, n, bs):
        idxs = order[i : i + bs]
        max_l = max(len(enc_ids[k]) for k in idxs)
        arr = np.zeros((len(idxs), max_l), dtype=np.int32)
        msk = np.zeros((len(idxs), max_l - 1), dtype=np.float32)
        for j, k in enumerate(idxs):
            ids = enc_ids[k]
            L = len(ids)
            arr[j, :L] = ids
            msk[j, starts[k] : L - 1] = 1.0

        x_in = mx.array(arr[:, :-1], dtype=mx.int32)
        y_tg = mx.array(arr[:, 1:], dtype=mx.int32)
        m_mx = mx.array(msk, dtype=mx.float32)
        denom = mx.maximum(mx.sum(m_mx, axis=-1), 1.0)

        acc = None
        for model in models:
            lg = model(x_in, causal=True).astype(mx.float32)
            ce = nn.losses.cross_entropy(lg, y_tg, reduction="none")
            lp = -mx.sum(ce * m_mx, axis=-1)
            if length_norm:
                lp = lp / denom
            acc = lp if acc is None else (acc + lp)
        acc = acc / float(len(models))
        mx.eval(acc)
        vals = np.array(acc)
        for j, k in enumerate(idxs):
            scores[k] = float(vals[j])

    return scores


def eval_task(
    models: List[ByteLM],
    tok: Tokenizer,
    task: str,
    data_subdir: str,
    out_subdir: str,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    args = Namespace(
        data_path=DATA_ROOT / data_subdir,
        task=task,
        full_sentence_scores=False,
        images_path=None,
        image_split=None,
    )
    data = read_files(args)
    length_norm = task in LENGTH_NORMALIZED_TASKS

    # Flatten all candidate (prefix, completion) pairs
    flat_items: List[Tuple[str | None, str]] = []
    offsets: List[Tuple[int, int]] = []
    for d in data:
        start = len(flat_items)
        for pref, comp in zip(d["prefixes"], d["completions"]):
            flat_items.append((pref, comp))
        offsets.append((start, len(flat_items)))

    flat_scores = score_candidates_mlx(models, tok, flat_items, length_norm=length_norm)

    preds_by_uid: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    correct_by_uid: Dict[str, List[float]] = defaultdict(list)
    for d, (s, e) in zip(data, offsets):
        cand_scores = flat_scores[s:e]
        chosen = int(np.argmax(cand_scores))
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
    all_v = [x for v in correct_by_uid.values() for x in v]
    micro = round(float(np.mean(all_v)), 4)
    dt = time.perf_counter() - t0
    print(f"[{data_subdir:24s}] n={len(data):6d} ({len(per_sub):3d} subsets) -> macro={macro*100:.2f}% micro={micro*100:.2f}% ({dt:.1f}s)", flush=True)
    return {
        "n_examples": len(data),
        "n_subsets": len(per_sub),
        "macro_accuracy": macro,
        "micro_accuracy": micro,
        "elapsed_s": round(dt, 2),
        "per_subset": per_sub if len(per_sub) <= 70 else None,
    }


def main():
    tok16, models = load_models()
    total_params = sum(count_params(m) for m in models)
    print(f"Loaded AutoLoom Causal 2-Model Ensemble: {total_params:,} params ({total_params/1e6:.2f}M)", flush=True)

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
        "model_name": "autoloom-strict-small (17.90M Looped + 23.22M Std Causal Ensemble)",
        "total_params": total_params,
        "backend": "causal",
        "track": "strict-small",
        "tasks": {},
    }
    for task, data_sub, out_sub in tasks:
        summary["tasks"][data_sub] = eval_task(models, tok16, task, data_sub, out_sub)

    # Run official babylm-eval collate_preds.py to validate every single task size and bundle JSON
    print("\nRunning official `evaluation_pipeline.collate_preds`...", flush=True)
    cmd = [
        sys.executable, "-m", "evaluation_pipeline.collate_preds",
        "--model_path_or_name", "autoloom-strict-small",
        "--backend", "causal",
        "--track", "strict-small",
    ]
    proc = subprocess.run(cmd, cwd=str(BABYLM_EVAL), capture_output=True, text=True, check=True)
    print(proc.stdout)
    if proc.stderr:
        print(proc.stderr)

    collated_src = BABYLM_EVAL / "results" / "autoloom-strict-small" / "all_full_preds_and_fast_scores_causal.json"
    collated_dst = OUT_DIR / "autoloom_babylm2026_strict_small_submission.json"
    shutil.copy2(collated_src, collated_dst)

    # Verify non-null keys in the collated submission JSON
    with collated_dst.open() as f:
        sub = json.load(f)
    populated = [k for k, v in sub.items() if v is not None and v != {}]
    summary["submission_json_path"] = str(collated_dst)
    summary["submission_json_bytes"] = collated_dst.stat().st_size
    summary["populated_leaderboard_keys"] = populated
    (OUT_DIR / "babylm2026_zero_shot_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\nValidated submission JSON saved to: {collated_dst} ({collated_dst.stat().st_size / 1e6:.2f} MB)")
    print(f"Populated official leaderboard keys: {populated}")


if __name__ == "__main__":
    main()
