"""
AutoLoom EWoK >57% Evolution Campaign (Stage 1 Screening)
=========================================================
Strictly within `BabyLM-community/BabyLM-2026-Strict-Small` (10,000,000 words, zero external data,
zero EWoK data in training, 100% from random initialization with pre/post causality & step-0 guards).

Tests 4 orthogonal scientific hypotheses for breaking >57% on official EWoK (`ewok_filtered` & `ewok-core`):
  Arm 1 (from_scratch_diffattn_tied):
    Differential Attention + tied embeddings + V=8192 + contiguous seq_len=256 (360s).
  Arm 2 (from_scratch_looped_diffattn_mhc2):
    Looped 1+1x4+1 + Differential Attention + mHC-2 + tied embeddings + seq_len=256 (360s).
  Arm 3 (from_scratch_diffattn_cclm):
    Arm 1 + Self-Supervised Contrastive Context-Conditioning (CC-LM) strictly on consecutive
    sentence pairs (S_t, S_{t+1}) mined from BabyLM-2026-Strict-Small, using both in-batch
    swapped contexts and 1-2-token-perturbed hard negative contexts (360s).
  Arm 4 (stage2_cclm_on_looped18m):
    Stage-2 Self-Supervised CC-LM continued pretraining strictly on BabyLM-2026-Strict-Small
    starting from our own from-scratch `teacher_looped.safetensors` (51.80% EWoK-core, 17.90M).
"""
from __future__ import annotations

import json
import re
import sys
import time
from argparse import Namespace
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
BABYLM_EVAL = Path("/tmp/babylm-eval/strict")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BABYLM_EVAL))

from benchmarks.bench_babylm_strict_small import DATA_DIR, OUT_DIR, prepare_babylm_10m
from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.mlx_optimizers import HybridMuonAdamW
from candidates.run_mlx_trial import TrainConfig, clip_grads_tree, get_lr_scale
from evaluation_pipeline.sentence_zero_shot.read_files import read_files
from harness.run_bpe_horizon import verify_bpe_causality

EWOK_OUT = OUT_DIR / "ewok_evolution"
EWOK_OUT.mkdir(parents=True, exist_ok=True)
CKPT_DIR = EWOK_OUT / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
DATA_ROOT = BABYLM_EVAL / "evaluation_data" / "full_eval"


def load_ewok_filtered() -> List[Dict[str, Any]]:
    args = Namespace(
        data_path=DATA_ROOT / "ewok_filtered",
        task="ewok",
        full_sentence_scores=False,
        images_path=None,
        image_split=None,
    )
    return read_files(args)


def load_blimp_fast() -> List[Dict[str, Any]]:
    args = Namespace(
        data_path=BABYLM_EVAL / "evaluation_data" / "fast_eval" / "blimp_fast",
        task="blimp",
        full_sentence_scores=False,
        images_path=None,
        image_split=None,
    )
    return read_files(args)


def eval_ewok_mlx(model: ByteLM, tok: Tokenizer, ewok_data: List[Dict[str, Any]], bs: int = 256) -> Dict[str, Any]:
    """Exact official babylm-eval ewok_filtered causal conditional log-prob evaluation."""
    model.eval()
    flat_items: List[Tuple[str, str]] = []
    for d in ewok_data:
        for p, c in zip(d["prefixes"], d["completions"]):
            flat_items.append((p, c))

    n = len(flat_items)
    enc_ids: List[List[int]] = []
    starts: List[int] = []
    for pref, comp in flat_items:
        p_ids = tok.encode(pref).ids
        full_text = pref + comp if comp.startswith(" ") else (pref + " " + comp)
        ids = tok.encode(full_text).ids[:192]
        if len(ids) < 2:
            ids = ids + [0] * (2 - len(ids))
        st = max(0, min(len(p_ids) - 1, len(ids) - 2))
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
        lg = model(mx.array(arr[:, :-1], dtype=mx.int32), causal=True).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, mx.array(arr[:, 1:], dtype=mx.int32), reduction="none")
        lp = -mx.sum(ce * mx.array(msk, dtype=mx.float32), axis=-1)
        mx.eval(lp)
        vals = np.array(lp)
        for j, k in enumerate(idxs):
            scores[k] = float(vals[j])

    by_dom = defaultdict(list)
    for idx, d in enumerate(ewok_data):
        s0, s1 = scores[2 * idx], scores[2 * idx + 1]
        ok = 1.0 if s0 > s1 else 0.0
        by_dom[d["UID"]].append(ok)
    per_dom = {k: round(float(np.mean(v)), 4) for k, v in sorted(by_dom.items())}
    macro = round(float(np.mean(list(per_dom.values()))), 4)
    micro = round(float(np.mean([x for v in by_dom.values() for x in v])), 4)
    return {"macro_accuracy": macro, "micro_accuracy": micro, "per_domain": per_dom}


def eval_blimp_fast_mlx(model: ByteLM, tok: Tokenizer, blimp_data: List[Dict[str, Any]], bs: int = 256) -> float:
    model.eval()
    flat = [s for d in blimp_data for s in d["completions"]]
    enc_ids = [tok.encode(s).ids[:128] for s in flat]
    enc_ids = [x if len(x) >= 2 else x + [0] * (2 - len(x)) for x in enc_ids]
    order = sorted(range(len(enc_ids)), key=lambda i: len(enc_ids[i]))
    scores = np.zeros(len(enc_ids), dtype=np.float32)
    for i in range(0, len(enc_ids), bs):
        idxs = order[i : i + bs]
        max_l = max(len(enc_ids[k]) for k in idxs)
        arr = np.zeros((len(idxs), max_l), dtype=np.int32)
        msk = np.zeros((len(idxs), max_l - 1), dtype=np.float32)
        for j, k in enumerate(idxs):
            ids = enc_ids[k]
            arr[j, : len(ids)] = ids
            msk[j, : len(ids) - 1] = 1.0
        lg = model(mx.array(arr[:, :-1], dtype=mx.int32), causal=True).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, mx.array(arr[:, 1:], dtype=mx.int32), reduction="none")
        lp = -mx.sum(ce * mx.array(msk, dtype=mx.float32), axis=-1)
        mx.eval(lp)
        vals = np.array(lp)
        for j, k in enumerate(idxs):
            scores[k] = float(vals[j])
    by_uid = defaultdict(list)
    for idx, d in enumerate(blimp_data):
        by_uid[d["UID"]].append(1.0 if scores[2 * idx] > scores[2 * idx + 1] else 0.0)
    return round(float(np.mean([np.mean(v) for v in by_uid.values()])), 4)


def mine_babylm_sentence_pairs(tok: Tokenizer, cache_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    100% self-supervised consecutive sentence-pair miner strictly inside `BabyLM-2026-Strict-Small`.
    Returns padded (ctx_ids [N, 48], tgt_ids [N, 48], lens [N, 2]) arrays for fast CC-LM batching.
    Zero external data, zero EWoK data.
    """
    cache_path = DATA_DIR / f"babylm_sent_pairs_{cache_name}.npz"
    if cache_path.exists():
        z = np.load(cache_path)
        return z["ctx"], z["tgt"], z["lens"]

    print(f"[CC-LM] Mining consecutive sentence pairs strictly from BabyLM-2026-Strict-Small ({cache_name})...", flush=True)
    ds = load_dataset("BabyLM-community/BabyLM-2026-Strict-Small", split="train")
    sent_split = re.compile(r"(?<=[.!?])\s+")

    pairs_raw: List[Tuple[str, str]] = []
    prev_sent: str | None = None
    for row in ds["text"]:
        if not row:
            prev_sent = None
            continue
        t = str(row).strip()
        if not t or t.startswith("*"):
            prev_sent = None
            continue
        sents = [s.strip() for s in sent_split.split(t) if s.strip()]
        for s in sents:
            w = s.split()
            if 5 <= len(w) <= 32 and s[-1] in ".?!\"'":
                if prev_sent is not None:
                    pairs_raw.append((prev_sent, s))
                prev_sent = s
            else:
                prev_sent = None

    # Cap at 250k pairs (deterministic subsample) for compact RAM
    rng = np.random.default_rng(1337)
    if len(pairs_raw) > 250_000:
        keep = rng.choice(len(pairs_raw), size=250_000, replace=False)
        keep.sort()
        pairs_raw = [pairs_raw[i] for i in keep]

    max_c, max_t = 48, 48
    n = len(pairs_raw)
    ctx_arr = np.zeros((n, max_c), dtype=np.uint16)
    tgt_arr = np.zeros((n, max_t), dtype=np.uint16)
    lens = np.zeros((n, 2), dtype=np.uint16)

    for i in range(0, n, 20_000):
        chunk = pairs_raw[i : i + 20_000]
        c_encs = tok.encode_batch([c for c, _ in chunk])
        t_encs = tok.encode_batch([" " + t for _, t in chunk])
        for j, (ce, te) in enumerate(zip(c_encs, t_encs)):
            ci = ce.ids[:max_c]
            ti = te.ids[:max_t]
            if len(ci) >= 4 and len(ti) >= 4:
                ctx_arr[i + j, : len(ci)] = ci
                tgt_arr[i + j, : len(ti)] = ti
                lens[i + j, 0] = len(ci)
                lens[i + j, 1] = len(ti)

    valid = (lens[:, 0] >= 4) & (lens[:, 1] >= 4)
    ctx_arr, tgt_arr, lens = ctx_arr[valid], tgt_arr[valid], lens[valid]
    np.savez(cache_path, ctx=ctx_arr, tgt=tgt_arr, lens=lens)
    print(f"[CC-LM] Cached {len(ctx_arr):,} consecutive BabyLM sentence pairs -> {cache_path}", flush=True)
    return ctx_arr, tgt_arr, lens


def sample_cclm_batch(
    ctx_arr: np.ndarray,
    tgt_arr: np.ndarray,
    lens: np.ndarray,
    bs: int,
    rng: np.random.Generator,
    perturb_frac: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs a batch of (pos_seq, pos_mask, neg_seq, neg_mask) strictly from BabyLM-10M pairs.
    Half of negatives are in-batch swapped contexts; half are 2-token-perturbed hard negatives
    (identical surface context except 2 content tokens replaced from another context in the batch).
    """
    n = len(ctx_arr)
    idxs = rng.integers(0, n, size=bs)
    neg_idxs = np.roll(idxs, 1)

    max_l = 96
    pos_seq = np.zeros((bs, max_l), dtype=np.int32)
    pos_msk = np.zeros((bs, max_l - 1), dtype=np.float32)
    neg_seq = np.zeros((bs, max_l), dtype=np.int32)
    neg_msk = np.zeros((bs, max_l - 1), dtype=np.float32)

    n_pert = int(bs * perturb_frac)
    for b in range(bs):
        i = idxs[b]
        j = neg_idxs[b]
        cl, tl = int(lens[i, 0]), int(lens[i, 1])
        c_pos = ctx_arr[i, :cl].astype(np.int32)
        t_pos = tgt_arr[i, :tl].astype(np.int32)

        L_pos = min(cl + tl, max_l)
        seq_p = np.concatenate([c_pos, t_pos])[:L_pos]
        pos_seq[b, :L_pos] = seq_p
        st_p = max(0, min(cl - 1, L_pos - 2))
        pos_msk[b, st_p : L_pos - 1] = 1.0

        if b < n_pert:
            # Hard negative: copy c_pos and replace 2 non-boundary tokens with tokens from ctx_arr[j]
            c_neg = c_pos.copy()
            cl_j = int(lens[j, 0])
            c_donor = ctx_arr[j, :cl_j].astype(np.int32)
            n_swaps = min(2, max(1, cl // 4))
            for _ in range(n_swaps):
                pos_slot = int(rng.integers(0, cl))
                donor_tok = int(c_donor[int(rng.integers(0, cl_j))])
                c_neg[pos_slot] = donor_tok
            cl_n = cl
        else:
            # In-batch swapped context
            cl_n = int(lens[j, 0])
            c_neg = ctx_arr[j, :cl_n].astype(np.int32)

        L_neg = min(cl_n + tl, max_l)
        seq_n = np.concatenate([c_neg, t_pos])[:L_neg]
        neg_seq[b, :L_neg] = seq_n
        st_n = max(0, min(cl_n - 1, L_neg - 2))
        neg_msk[b, st_n : L_neg - 1] = 1.0

    return pos_seq, pos_msk, neg_seq, neg_msk


def run_arm(
    label: str,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    tok: Tokenizer,
    full_ids: np.ndarray,
    ewok_data: List[Dict[str, Any]],
    blimp_fast: List[Dict[str, Any]],
    use_cclm: bool = False,
    cclm_weight: float = 0.5,
    cclm_beta: float = 2.0,
    cclm_gamma: float = 0.15,
    cclm_arrays: Tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    init_weights: Path | None = None,
) -> Dict[str, Any]:
    mx.random.seed(train_cfg.seed)
    rng = np.random.default_rng(train_cfg.seed)

    model = ByteLM(model_cfg)
    model.set_dtype(get_mx_dtype(model_cfg.dtype))
    if init_weights is not None:
        model.load_weights(str(init_weights))
    model.eval()
    mx.eval(model.parameters())
    params = count_params(model)

    def logits_fn(x_np: np.ndarray) -> np.ndarray:
        model.eval()
        out = model(mx.array(x_np, dtype=mx.int32), causal=True).astype(mx.float32)
        mx.eval(out)
        return np.array(out)

    sample = np.array([full_ids[:256]], dtype=np.int32)
    guard_pre = verify_bpe_causality(logits_fn, sample, vocab_size=model_cfg.vocab_size)
    assert guard_pre["passed"], f"Pre-training causality failed for {label}"

    if init_weights is None:
        x0 = mx.array(sample[:, :-1], dtype=mx.int32)
        y0 = mx.array(sample[:, 1:], dtype=mx.int32)
        init_nll = float(nn.losses.cross_entropy(model(x0, causal=True).astype(mx.float32), y0, reduction="mean").item())
        assert init_nll >= 7.5, f"Step-0 NLL too low: {init_nll}"
    else:
        init_nll = -1.0

    ewok_init = eval_ewok_mlx(model, tok, ewok_data) if init_weights is not None else None
    print(f"\n[{label}] params={params:,} V={model_cfg.vocab_size} cclm={use_cclm} init_ewok={ewok_init['macro_accuracy']*100 if ewok_init else 0:.2f}%", flush=True)

    opt = HybridMuonAdamW(
        model.parameters(), use_muon=train_cfg.use_muon,
        lr_adam=train_cfg.lr_adam, lr_muon=train_cfg.lr_muon,
        ns_steps=train_cfg.ns_steps, weight_decay=train_cfg.weight_decay,
    )
    mx.eval(opt.state)

    seq_len = train_cfg.seq_curriculum[0][1]
    bs = train_cfg.batch_size
    n_toks = len(full_ids)

    def lm_loss_fn(m, x, y):
        lg = m(x, causal=True).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, y, reduction="mean")
        lse = mx.logsumexp(lg, axis=-1)
        return ce + train_cfg.z_loss_coef * mx.mean(lse * lse)

    def cclm_loss_fn(m, x_lm, y_lm, p_seq, p_msk, n_seq, n_msk):
        # 1. Standard Causal LM loss on contiguous BabyLM-10M text
        lg_lm = m(x_lm, causal=True).astype(mx.float32)
        ce_lm = nn.losses.cross_entropy(lg_lm, y_lm, reduction="mean")
        lse = mx.logsumexp(lg_lm, axis=-1)
        loss_lm = ce_lm + train_cfg.z_loss_coef * mx.mean(lse * lse)

        # 2. Self-Supervised Contrastive Context-Conditioning loss (SimPO margin on target | context)
        both_x = mx.concatenate([p_seq[:, :-1], n_seq[:, :-1]], axis=0)
        both_y = mx.concatenate([p_seq[:, 1:], n_seq[:, 1:]], axis=0)
        both_m = mx.concatenate([p_msk, n_msk], axis=0)
        lg_cc = m(both_x, causal=True).astype(mx.float32)
        ce_cc = nn.losses.cross_entropy(lg_cc, both_y, reduction="none")
        # Length-normalized conditional log-prob of target given context
        lp_all = -mx.sum(ce_cc * both_m, axis=-1) / mx.maximum(mx.sum(both_m, axis=-1), 1.0)
        B_cc = p_seq.shape[0]
        lp_pos = lp_all[:B_cc]
        lp_neg = lp_all[B_cc:]
        margin = cclm_beta * (lp_pos - lp_neg) - cclm_gamma
        # Label-smoothed logistic preference loss (eps=0.05) for robustness to noisy consecutive pairs
        loss_cc = mx.mean(0.95 * nn.softplus(-margin) + 0.05 * nn.softplus(margin))
        return loss_lm + cclm_weight * loss_cc

    val_and_grad_lm = nn.value_and_grad(model, lm_loss_fn)
    val_and_grad_cc = nn.value_and_grad(model, cclm_loss_fn)
    if train_cfg.use_compile:
        state_targets = [model.state]
        if not use_cclm:
            def step_lm(x, y):
                return val_and_grad_lm(model, x, y)
            step_fn = mx.compile(step_lm, inputs=state_targets, outputs=state_targets)
        else:
            def step_cc(x_lm, y_lm, p_seq, p_msk, n_seq, n_msk):
                return val_and_grad_cc(model, x_lm, y_lm, p_seq, p_msk, n_seq, n_msk)
            step_fn = mx.compile(step_cc, inputs=state_targets, outputs=state_targets)
    else:
        step_fn = (lambda *a: val_and_grad_cc(model, *a)) if use_cclm else (lambda *a: val_and_grad_lm(model, *a))

    model.train()
    t0 = time.perf_counter()
    step = 0
    toks = 0
    cc_bs = 32
    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= train_cfg.budget_seconds:
            break
        frac = min(1.0, elapsed / train_cfg.budget_seconds)
        lr_s = mx.array(get_lr_scale(frac, train_cfg), dtype=mx.float32)
        mom_val = 0.85 + 0.10 * min(1.0, step / max(1, train_cfg.muon_mom_warmup_steps)) if train_cfg.muon_mom_warmup_steps > 0 else 0.95
        mom = mx.array(mom_val, dtype=mx.float32)

        starts = rng.integers(0, n_toks - seq_len - 1, size=bs)
        batch = np.stack([full_ids[s : s + seq_len + 1] for s in starts]).astype(np.int32)
        x = mx.array(batch[:, :-1], dtype=mx.int32)
        y = mx.array(batch[:, 1:], dtype=mx.int32)

        if use_cclm and cclm_arrays is not None:
            p_seq, p_msk, n_seq, n_msk = sample_cclm_batch(*cclm_arrays, bs=cc_bs, rng=rng, perturb_frac=0.5)
            loss, grads = step_fn(
                x, y,
                mx.array(p_seq, dtype=mx.int32), mx.array(p_msk, dtype=mx.float32),
                mx.array(n_seq, dtype=mx.int32), mx.array(n_msk, dtype=mx.float32),
            )
        else:
            loss, grads = step_fn(x, y)

        grads = clip_grads_tree(grads, train_cfg.grad_clip)
        model.update(opt.apply_gradients(model.parameters(), grads, lr_s, muon_mom_override=mom))
        mx.eval(model.state, opt.state, loss)
        step += 1
        toks += bs * seq_len
        if step % 150 == 0:
            print(f"  [{label}] step={step:5d} t={elapsed:5.1f}s loss={float(loss.item()):.4f} tok/s={toks/max(elapsed,1e-6):,.0f}", flush=True)

    elapsed = time.perf_counter() - t0
    model.eval()
    guard_post = verify_bpe_causality(logits_fn, sample, vocab_size=model_cfg.vocab_size)
    assert guard_post["passed"], f"Post-training causality failed for {label}"

    ewok_res = eval_ewok_mlx(model, tok, ewok_data)
    blimp_acc = eval_blimp_fast_mlx(model, tok, blimp_fast)
    ckpt_path = CKPT_DIR / f"{label}.safetensors"
    model.save_weights(str(ckpt_path))

    res = {
        "label": label,
        "params": params,
        "vocab_size": model_cfg.vocab_size,
        "train_seconds": round(elapsed, 2),
        "steps": step,
        "tokens_seen": toks,
        "epochs": round(toks / n_toks, 2),
        "use_cclm": use_cclm,
        "ewok_filtered_macro": ewok_res["macro_accuracy"],
        "ewok_filtered_micro": ewok_res["micro_accuracy"],
        "ewok_per_domain": ewok_res["per_domain"],
        "blimp_fast_macro": blimp_acc,
        "checkpoint": str(ckpt_path),
        "guards": {"causal_pre": guard_pre, "causal_post": guard_post, "init_nll": round(init_nll, 4)},
    }
    print(
        f"==> [{label}] DONE: EWoK_filtered macro={ewok_res['macro_accuracy']*100:.2f}% "
        f"micro={ewok_res['micro_accuracy']*100:.2f}% | BLiMP_fast={blimp_acc*100:.2f}% | "
        f"{step} steps ({res['epochs']:.2f} ep)",
        flush=True,
    )
    return res


def main():
    ewok_data = load_ewok_filtered()
    blimp_fast = load_blimp_fast()
    print(f"Loaded official ewok_filtered ({len(ewok_data):,} pairs) and blimp_fast ({len(blimp_fast):,} pairs)", flush=True)

    # Prepare V=8192 and V=16384 BabyLM-10M token streams + self-supervised sentence pairs
    man8 = prepare_babylm_10m(vocab_size=8192)
    tok8 = Tokenizer.from_file(man8["tokenizer_path"])
    ids8 = np.fromfile(DATA_DIR / "babylm_train_bpe8192.bin", dtype=np.uint16)
    cclm8 = mine_babylm_sentence_pairs(tok8, "bpe8192")

    man16 = prepare_babylm_10m(vocab_size=16384)
    tok16 = Tokenizer.from_file(man16["tokenizer_path"])
    ids16 = np.fromfile(DATA_DIR / "babylm_train_bpe16384.bin", dtype=np.uint16)
    cclm16 = mine_babylm_sentence_pairs(tok16, "bpe16384")

    results = {}

    # Arm 1: DiffAttn + Tied Embeddings + V=8192 + seq_len=256 (360s)
    mc1 = ModelConfig(
        arch_type="standard", vocab_size=8192, d_model=384, n_layer=6, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="swiglu", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=True, logit_cap=30.0, use_conv=False, diff_attn=True,
        value_residual=True, x0_residual=True, unet_skips=True, dropout=0.10, dtype="bfloat16",
    )
    tc1 = TrainConfig(
        seed=1337, budget_seconds=360.0, batch_size=32,
        use_muon=True, lr_adam=3e-3, lr_muon=0.025, ns_steps=2,
        muon_mom_warmup_steps=150, weight_decay=0.10, grad_clip=1.0, z_loss_coef=1e-4,
        schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.30, min_lr_ratio=0.0,
        seq_curriculum=[[0.0, 256, 32]], use_compile=True, compile_split_opt=False,
    )
    results["arm1_diffattn_tied"] = run_arm("arm1_diffattn_tied", mc1, tc1, tok8, ids8, ewok_data, blimp_fast, use_cclm=False)

    # Arm 2: Looped DiffAttn + mHC-2 + Tied Embeddings + V=8192 + seq_len=256 (360s)
    mc2 = ModelConfig(
        arch_type="looped", vocab_size=8192, d_model=384, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="swiglu", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=True, logit_cap=30.0, use_conv=False, diff_attn=True, mhc_lanes=2,
        value_residual=True, x0_residual=True,
        n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
        loop_input_inject=True, loop_step_emb=True, dropout=0.10, dtype="bfloat16",
    )
    tc2 = TrainConfig(
        seed=1337, budget_seconds=360.0, batch_size=32,
        use_muon=True, lr_adam=3e-3, lr_muon=0.025, ns_steps=2,
        muon_mom_warmup_steps=150, weight_decay=0.10, grad_clip=1.0, z_loss_coef=1e-4,
        schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.30, min_lr_ratio=0.0,
        seq_curriculum=[[0.0, 256, 32]], use_compile=True, compile_split_opt=True,
    )
    results["arm2_looped_diffattn_mhc2"] = run_arm("arm2_looped_diffattn_mhc2", mc2, tc2, tok8, ids8, ewok_data, blimp_fast, use_cclm=False)

    # Arm 3: Arm 1 + Self-Supervised Contrastive Context-Conditioning (CC-LM) from scratch (360s)
    results["arm3_diffattn_cclm"] = run_arm(
        "arm3_diffattn_cclm", mc1, tc1, tok8, ids8, ewok_data, blimp_fast,
        use_cclm=True, cclm_weight=0.5, cclm_beta=2.0, cclm_gamma=0.15, cclm_arrays=cclm8,
    )

    # Arm 4: Stage-2 Self-Supervised CC-LM on our saved from-scratch teacher_looped (17.90M, 51.80% EWoK-core) (240s)
    mc4 = ModelConfig(
        arch_type="looped", vocab_size=16384, d_model=384, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        conv_in_core=True, value_residual=True, x0_residual=True,
        n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
        loop_input_inject=True, loop_step_emb=True, dropout=0.10, dtype="bfloat16",
    )
    tc4 = TrainConfig(
        seed=2026, budget_seconds=240.0, batch_size=32,
        use_muon=False, lr_adam=3e-4, lr_muon=0.0, ns_steps=2,
        muon_mom_warmup_steps=0, weight_decay=0.05, grad_clip=1.0, z_loss_coef=1e-4,
        schedule="wsd_1sqrt", warmup_frac=0.05, cooldown_frac=0.40, min_lr_ratio=0.05,
        seq_curriculum=[[0.0, 128, 32]], use_compile=True, compile_split_opt=True,
    )
    results["arm4_stage2_cclm_looped18m"] = run_arm(
        "arm4_stage2_cclm_looped18m", mc4, tc4, tok16, ids16, ewok_data, blimp_fast,
        use_cclm=True, cclm_weight=1.0, cclm_beta=2.5, cclm_gamma=0.20, cclm_arrays=cclm16,
        init_weights=OUT_DIR / "checkpoints_v5/teacher_looped.safetensors",
    )

    out_json = EWOK_OUT / "stage1_screening.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== STAGE 1 EWOK SCREENING COMPLETE ===", flush=True)
    for k, v in results.items():
        print(f"  {k:28s}: EWoK_filtered={v['ewok_filtered_macro']*100:.2f}% (micro {v['ewok_filtered_micro']*100:.2f}%) | BLiMP_fast={v['blimp_fast_macro']*100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
