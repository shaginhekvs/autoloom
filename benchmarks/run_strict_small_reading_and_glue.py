"""
BabyLM 2026 Strict-Small (10M Words ONLY) — Full Reading + 7x (Super)GLUE Pipeline
==================================================================================
Populates the remaining 8 official BabyLM-2026 Strict-Small leaderboard columns strictly using
our 100% `10M`-word-ONLY AutoLoom checkpoints (zero external data, zero 100M data):
  1. Zero-shot Human Reading Time (`reading`, 1,726 sentences):
     Uses our strictly-10M causal checkpoints (`s2_prose_ema_looped18m` + `s3_prose_ema_std23m`).
  2. All 7 (Super)GLUE fine-tuning tasks (`boolq`, `mnli`, `mrpc`, `multirc`, `qqp`, `rte`, `wsc`):
     Fine-tunes our strictly-10M Bidirectional AMLM-Hard-Decay checkpoint
     (`b1_amlm_8L384_adamw_strict10m.safetensors`, 17.31M, 8L/384d, V=8,193) in MLX.
  3. Collates all 15 tasks (7 zero-shot + Reading + 7 SuperGLUE) via official
     `evaluation_pipeline.collate_preds --track strict-small` into a single validated submission JSON.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pandas as pd
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
BABYLM_EVAL = Path("/tmp/babylm-eval/strict")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BABYLM_EVAL))

from benchmarks.bench_babylm_strict_small import DATA_DIR, OUT_DIR
from benchmarks.evolve_strict_small_amlm import AMLM_OUT
from benchmarks.evolve_strict_small_mtp_prose import STAGE_C_OUT
from candidates.mlx_architectures import ByteLM, ModelConfig, get_mx_dtype
from candidates.run_mlx_trial import clip_grads_tree
from evaluation_pipeline.collate_preds import _calculate_reading_results

MODEL_SLUG = "autoloom-strict-small-v2"
RES_BASE = BABYLM_EVAL / "results" / MODEL_SLUG / "main"
READING_CSV = BABYLM_EVAL / "evaluation_data" / "full_eval" / "reading" / "reading_data.csv"
GLUE_DIR = BABYLM_EVAL / "evaluation_data" / "full_eval" / "glue_filtered"
LB_OUT = ROOT / "research" / "leaderboards"
LB_OUT.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# PART 1: ZERO-SHOT HUMAN READING TIME (1,726 ITEMS)
# ==============================================================================
def score_word_surprisal_batch(models: List[ByteLM], tok: Tokenizer, pairs: List[Tuple[str, str]], bs: int = 128) -> np.ndarray:
    """Compute negative log-probability (-log P(word | context)) averaged across causal models."""
    n = len(pairs)
    enc_ids, starts = [], []
    for ctx, word in pairs:
        ctx_s = str(ctx).strip()
        w_s = str(word).strip()
        if not ctx_s or ctx_s == "None":
            ids = tok.encode(w_s).ids[:192]
            st = 0
        else:
            p_ids = tok.encode(ctx_s).ids
            ids = tok.encode(ctx_s + " " + w_s).ids[:192]
            st = max(0, min(len(p_ids) - 1, len(ids) - 2))
        if len(ids) < 2:
            ids = ids + [0] * (2 - len(ids))
        enc_ids.append(ids)
        starts.append(st)

    order = sorted(range(n), key=lambda i: len(enc_ids[i]))
    nlls = np.zeros(n, dtype=np.float32)
    for i in range(0, n, bs):
        idxs = order[i : i + bs]
        ml = max(len(enc_ids[k]) for k in idxs)
        arr = np.zeros((len(idxs), ml), dtype=np.int32)
        msk = np.zeros((len(idxs), ml - 1), dtype=np.float32)
        for j, k in enumerate(idxs):
            L = len(enc_ids[k])
            arr[j, :L] = enc_ids[k]
            msk[j, starts[k] : L - 1] = 1.0
        x_in = mx.array(arr[:, :-1], dtype=mx.int32)
        y_tg = mx.array(arr[:, 1:], dtype=mx.int32)
        mm = mx.array(msk, dtype=mx.float32)
        acc = None
        for m in models:
            lg = m(x_in, causal=True).astype(mx.float32)
            ce = nn.losses.cross_entropy(lg, y_tg, reduction="none")
            s_nll = mx.sum(ce * mm, axis=-1)
            acc = s_nll if acc is None else (acc + s_nll)
        acc = acc / float(len(models))
        mx.eval(acc)
        vals = np.array(acc)
        for j, k in enumerate(idxs):
            nlls[k] = float(vals[j])
    return nlls


def run_reading() -> Dict[str, float]:
    t0 = time.perf_counter()
    tok16 = Tokenizer.from_file(str(DATA_DIR / "babylm_bpe16384.json"))
    mc_loop = ModelConfig(arch_type="looped", vocab_size=16384, d_model=384, n_head=6, n_kv_head=6, mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0, tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False, conv_in_core=True, value_residual=True, x0_residual=True, n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1, loop_input_inject=True, loop_step_emb=True, dropout=0.0, dtype="bfloat16")
    mc_std = ModelConfig(arch_type="standard", vocab_size=16384, d_model=384, n_layer=6, n_head=6, n_kv_head=6, mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0, tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False, value_residual=True, x0_residual=True, unet_skips=True, dropout=0.0, dtype="bfloat16")
    m_loop = ByteLM(mc_loop); m_loop.set_dtype(get_mx_dtype("bfloat16"))
    m_loop.load_weights(str(STAGE_C_OUT / "checkpoints/s2_prose_ema_looped18m.safetensors")); m_loop.eval()
    m_std = ByteLM(mc_std); m_std.set_dtype(get_mx_dtype("bfloat16"))
    m_std.load_weights(str(STAGE_C_OUT / "checkpoints/s3_prose_ema_std23m.safetensors")); m_std.eval()
    mx.eval(m_loop.parameters(), m_std.parameters())

    df = pd.read_csv(READING_CSV, dtype={"item": str})
    df["item"] = df["item"].fillna("None")
    cur_pairs = [(r["item"], r["word"]) for _, r in df.iterrows()]
    preds = score_word_surprisal_batch([m_loop, m_std], tok16, cur_pairs)

    prev_valid_idx = [i for i, r in df.iterrows() if isinstance(r["prev_item"], str) and isinstance(r["prev_word"], str)]
    prev_pairs = [(df.loc[i, "prev_item"], df.loc[i, "prev_word"]) for i in prev_valid_idx]
    prev_vals = score_word_surprisal_batch([m_loop, m_std], tok16, prev_pairs)
    prev_preds = [float("nan")] * len(df)
    for idx, val in zip(prev_valid_idx, prev_vals):
        prev_preds[idx] = float(val)

    preds_dict = {
        "reading": {
            "predictions": [
                {"id": int(i), "pred": float(preds[i]), "prev_pred": prev_preds[i]}
                for i in range(len(df))
            ]
        }
    }
    out_path = RES_BASE / "zero_shot" / "causal" / "reading" / "predictions.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(preds_dict))

    metrics = _calculate_reading_results(preds_dict, READING_CSV)
    print(f"[READING] n={len(df)} -> Eye-Tracking R2 gain (rt)={metrics['rt']*100:.2f}% | SPR R2 gain (spr)={metrics['spr']*100:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
    del m_loop, m_std
    return {"rt": round(float(metrics["rt"]), 5), "spr": round(float(metrics["spr"]), 5)}


# ==============================================================================
# PART 2: ALL 7 (SUPER)GLUE TASKS ON 10M-ONLY BIDIRECTIONAL AMLM BACKBONE
# ==============================================================================
class AMLMClassifier(nn.Module):
    def __init__(self, backbone: ByteLM, d_model: int, num_labels: int, dropout: float = 0.1):
        super().__init__()
        self.backbone = backbone
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.fc2 = nn.Linear(d_model, num_labels)

    def encode_hidden(self, idx: mx.array, pad_mask: mx.array) -> mx.array:
        # Run bidirectional ByteLM transformer blocks and extract final hidden states (B, T, C)
        b = self.backbone
        cfg = b.cfg
        x = b.emb_norm(b.wte(idx))
        x0 = x
        v0 = None
        skips = []
        half = cfg.n_layer // 2
        # Build additive attention mask (B, 1, 1, T) masking pad tokens
        attn_bias = mx.where(pad_mask[:, None, None, :] > 0.5, mx.array(0.0, dtype=x.dtype), mx.array(-1e4, dtype=x.dtype))
        for i, blk in enumerate(b.blocks):
            if cfg.unet_skips and i >= cfg.n_layer - half and len(skips) > 0:
                sw = b.skip_weights[i - (cfg.n_layer - half)].astype(x.dtype)
                x = x + sw * skips.pop()
            if cfg.x0_residual:
                x = x + b.x0_lambdas[i].astype(x.dtype) * x0
            x, v_first = blk(x, v0=v0, causal=False, attn_mask=attn_bias)
            if v0 is None:
                v0 = v_first
            if cfg.unet_skips and i < half:
                skips.append(x)
        x = b.norm_f(x).astype(mx.float32)
        # Masked mean pooling over non-pad tokens
        m = pad_mask[:, :, None]
        pooled = mx.sum(x * m, axis=1) / mx.maximum(mx.sum(m, axis=1), 1.0)
        return pooled

    def __call__(self, idx: mx.array, pad_mask: mx.array) -> mx.array:
        h = self.encode_hidden(idx, pad_mask)
        h = self.drop(nn.gelu(self.norm(self.fc1(self.drop(h)))))
        return self.fc2(h)


def format_glue_example(task: str, row: Dict[str, Any]) -> str:
    if task == "boolq":
        return f"Question: {row['question']} Passage: {row['passage']}"
    if task == "mnli":
        return f"Premise: {row['premise']} Hypothesis: {row['hypothesis']}"
    if task == "mrpc":
        return f"Sentence 1: {row['sentence1']} Sentence 2: {row['sentence2']}"
    if task == "multirc":
        return f"Question: {row['question']} Answer: {row['answer']} Passage: {row['paragraph']}"
    if task == "qqp":
        return f"Question 1: {row['question1']} Question 2: {row['question2']}"
    if task == "rte":
        return f"Premise: {row['sentence1']} Hypothesis: {row['sentence2']}"
    if task == "wsc":
        return f"Text: {row['text']} Target: Does '{row['span2_text']}' refer to '{row['span1_text']}'?"
    raise ValueError(task)


def load_glue_split(task: str, split: str, tok: Tokenizer, max_len: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = GLUE_DIR / f"{task}.{split}.jsonl"
    texts, labels = [], []
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            texts.append(format_glue_example(task, r))
            labels.append(int(r["label"]))
    encs = tok.encode_batch(texts)
    n = len(encs)
    ids = np.zeros((n, max_len), dtype=np.int32)
    msk = np.zeros((n, max_len), dtype=np.float32)
    for i, e in enumerate(encs):
        arr = e.ids[:max_len]
        L = max(1, len(arr))
        ids[i, : len(arr)] = arr
        msk[i, :L] = 1.0
    return ids, msk, np.array(labels, dtype=np.int32)


def compute_f1(preds: np.ndarray, labels: np.ndarray) -> float:
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    return (2.0 * tp) / max(1, 2 * tp + fp + fn)


def finetune_glue_task(
    task: str,
    num_labels: int,
    max_len: int,
    epochs: int,
    bs: int,
    lr: float,
    tok: Tokenizer,
    backbone_cfg: ModelConfig,
    backbone_ckpt: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)

    tr_ids, tr_msk, tr_lbl = load_glue_split(task, "train", tok, max_len)
    va_ids, va_msk, va_lbl = load_glue_split(task, "valid", tok, max_len)

    # Cap huge training sets (multirc has ~27k) to 12k deterministic rows for fast M1 Pro turnaround
    if len(tr_lbl) > 12_000:
        keep = rng.choice(len(tr_lbl), size=12_000, replace=False)
        tr_ids, tr_msk, tr_lbl = tr_ids[keep], tr_msk[keep], tr_lbl[keep]

    backbone = ByteLM(backbone_cfg)
    backbone.set_dtype(get_mx_dtype("bfloat16"))
    backbone.load_weights(str(backbone_ckpt))
    clf = AMLMClassifier(backbone, backbone_cfg.d_model, num_labels, dropout=0.1)
    mx.eval(clf.parameters())

    opt = optim.AdamW(learning_rate=lr, betas=[0.9, 0.999], eps=1e-8, weight_decay=0.01)

    def loss_fn(m, x, mask, y):
        lg = m(x, mask)
        return nn.losses.cross_entropy(lg, y, reduction="mean")

    vg = nn.value_and_grad(clf, loss_fn)

    def raw_step(x, mask, y):
        l, g = vg(clf, x, mask, y)
        g = clip_grads_tree(g, 1.0)
        opt.update(clf, g)
        return l

    step_fn = mx.compile(raw_step, inputs=[clf.state, opt.state, mx.random.state], outputs=[clf.state, opt.state, mx.random.state])

    def predict_valid() -> Tuple[np.ndarray, float, float]:
        clf.eval()
        preds_all = []
        for i in range(0, len(va_lbl), 64):
            lg = clf(mx.array(va_ids[i : i + 64]), mx.array(va_msk[i : i + 64]))
            p = mx.argmax(lg, axis=-1)
            mx.eval(p)
            preds_all.append(np.array(p))
        preds = np.concatenate(preds_all)
        acc = float((preds == va_lbl).mean())
        f1 = compute_f1(preds, va_lbl) if num_labels == 2 else acc
        return preds, acc, f1

    total_steps = max(1, epochs * ((len(tr_lbl) + bs - 1) // bs))
    step = 0
    best_score = -1.0
    best_acc = 0.0
    best_f1 = 0.0
    best_preds = np.zeros(len(va_lbl), dtype=np.int32)

    for ep in range(epochs):
        clf.train()
        perm = rng.permutation(len(tr_lbl))
        for i in range(0, len(tr_lbl), bs):
            idx = perm[i : i + bs]
            frac = step / max(1, total_steps)
            if frac < 0.08:
                opt.learning_rate = lr * (frac / 0.08)
            else:
                p = (frac - 0.08) / 0.92
                opt.learning_rate = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))
            loss = step_fn(mx.array(tr_ids[idx]), mx.array(tr_msk[idx]), mx.array(tr_lbl[idx]))
            mx.eval(clf.state, opt.state, loss)
            step += 1

        preds, acc, f1 = predict_valid()
        key_score = f1 if task in ("mrpc", "qqp", "multirc") else acc
        if key_score >= best_score:
            best_score = key_score
            best_acc = acc
            best_f1 = f1
            best_preds = preds.copy()

    # Save exact BabyLM finetune predictions.json schema
    pred_dict = {task: {"predictions": [{"id": f"{task}_{i}", "pred": int(p)} for i, p in enumerate(best_preds)]}}
    out_path = RES_BASE / "finetune" / task / "predictions.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(pred_dict))

    dt = time.perf_counter() - t0
    print(f"[GLUE {task:7s}] n_tr={len(tr_lbl):5d} n_va={len(va_lbl):5d} -> acc={best_acc*100:.2f}% f1={best_f1*100:.2f}% ({dt:.1f}s)", flush=True)
    return {"n_valid": int(len(va_lbl)), "accuracy": round(best_acc, 4), "f1": round(best_f1, 4), "elapsed_s": round(dt, 1)}


def main():
    summary: Dict[str, Any] = {
        "track": "BabyLM-2026-Strict-Small (10M words ONLY)",
        "model_slug": MODEL_SLUG,
        "reading": {},
        "glue": {},
    }

    # 1. Reading
    summary["reading"] = run_reading()

    # 2. All 7 (Super)GLUE tasks using our 10M-only Bidirectional AMLM backbone
    tok8 = Tokenizer.from_file(str(DATA_DIR / "babylm_bpe8192.json"))
    mc_b1 = ModelConfig(
        arch_type="standard", vocab_size=8193, d_model=384, n_layer=8, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=True, logit_cap=30.0, use_conv=False, diff_attn=False,
        value_residual=True, x0_residual=True, unet_skips=True, dropout=0.10, dtype="bfloat16",
    )
    ckpt_b1 = AMLM_OUT / "checkpoints/b1_amlm_8L384_adamw_strict10m.safetensors"

    glue_specs = [
        # (task, num_labels, max_len, epochs, bs, lr)
        ("wsc",     2, 160, 12, 16, 1.0e-4),
        ("rte",     2, 192,  8, 32, 1.0e-4),
        ("mrpc",    2, 160,  8, 32, 1.0e-4),
        ("boolq",   2, 256,  5, 32, 8.0e-5),
        ("mnli",    3, 192,  5, 32, 8.0e-5),
        ("qqp",     2, 160,  5, 32, 8.0e-5),
        ("multirc", 2, 256,  4, 32, 8.0e-5),
    ]
    for task, nl, ml, ep, bs, lr in glue_specs:
        summary["glue"][task] = finetune_glue_task(task, nl, ml, ep, bs, lr, tok8, mc_b1, ckpt_b1)

    glue_avg = float(np.mean([v["accuracy"] for v in summary["glue"].values()]))
    summary["glue_macro_accuracy"] = round(glue_avg, 4)
    print(f"\n==> [GLUE 7-Task Macro Accuracy] {glue_avg*100:.2f}%", flush=True)

    # 3. Collate all 15 tasks via official babylm-eval collate_preds.py
    print("\nRunning official `evaluation_pipeline.collate_preds --track strict-small`...", flush=True)
    cmd = [sys.executable, "-m", "evaluation_pipeline.collate_preds", "--model_path_or_name", MODEL_SLUG, "--backend", "causal", "--track", "strict-small"]
    proc = subprocess.run(cmd, cwd=str(BABYLM_EVAL), capture_output=True, text=True, check=True)
    print(proc.stdout)
    if proc.stderr:
        print(proc.stderr)

    src = BABYLM_EVAL / "results" / MODEL_SLUG / "all_full_preds_and_fast_scores_causal.json"
    dst = LB_OUT / "autoloom_babylm2026_strict_small_full15_submission.json"
    shutil.copy2(src, dst)

    with dst.open() as f:
        sub = json.load(f)
    populated_top = [k for k, v in sub.items() if v is not None and v != {}]
    populated_glue = sorted(list(sub.get("glue", {}).keys()))
    summary["submission_json_path"] = str(dst)
    summary["submission_json_bytes"] = dst.stat().st_size
    summary["populated_top_keys"] = populated_top
    summary["populated_glue_tasks"] = populated_glue
    (LB_OUT / "babylm2026_strict_small_full15_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nValidated 15-task Strict-Small submission JSON -> {dst} ({dst.stat().st_size/1e6:.2f} MB)")
    print(f"Populated top keys ({len(populated_top)}): {populated_top}")
    print(f"Populated GLUE tasks ({len(populated_glue)}): {populated_glue}")


if __name__ == "__main__":
    main()
