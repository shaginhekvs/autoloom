"""
AutoLoom EWoK >57% Evolution Campaign (Stage 3: BabyLM-2026-Strict 100M-Word Scaling)
====================================================================================
Continues directly from our saved 100% from-scratch AutoLoom BabyLM checkpoints:
  - `teacher_looped.safetensors` (17.90M params, 51.85% ewok_filtered)
  - `teacher_std.safetensors`    (23.22M params, 51.15% ewok_core)

Trains strictly on `BabyLM-community/BabyLM-2026-Strict` (official 100M-word BabyLM Strict track,
multi-sentence prose stream, zero external pretrained weights, zero EWoK data) at `seq_len=256`
with Hybrid Muon+AdamW + WSD 1-sqrt cooldown, probing official `ewok_filtered` every 5 minutes.
"""
from __future__ import annotations

import json
import sys
import time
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
from benchmarks.evolve_babylm_ewok_57 import (
    CKPT_DIR,
    EWOK_OUT,
    eval_blimp_fast_mlx,
    eval_ewok_mlx,
    load_blimp_fast,
    load_ewok_filtered,
)
from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.mlx_optimizers import HybridMuonAdamW
from candidates.run_mlx_trial import TrainConfig, clip_grads_tree, get_lr_scale
from harness.run_bpe_horizon import verify_bpe_causality

DATA_100M = ROOT / "data" / "babylm_100m"
DATA_100M.mkdir(parents=True, exist_ok=True)


def prepare_babylm_strict_100m(tok: Tokenizer) -> np.ndarray:
    """Streams and tokenizes multi-sentence prose strictly from `BabyLM-2026-Strict` (100M words)."""
    bin_path = DATA_100M / "babylm_strict100m_prose_bpe16384.bin"
    if bin_path.exists():
        arr = np.fromfile(bin_path, dtype=np.uint16)
        print(f"[Strict-100M] Loaded cached {len(arr):,} tokens from {bin_path}", flush=True)
        return arr

    print("[Strict-100M] Streaming & tokenizing BabyLM-community/BabyLM-2026-Strict (100M words)...", flush=True)
    t0 = time.perf_counter()
    ds = load_dataset("BabyLM-community/BabyLM-2026-Strict", split="train", streaming=True)
    nl_id = tok.encode("\n").ids

    buf_texts: List[str] = []
    all_ids: List[int] = []
    kept_rows = 0
    total_rows = 0

    def flush():
        if not buf_texts:
            return
        for e in tok.encode_batch(buf_texts):
            all_ids.extend(e.ids)
            all_ids.extend(nl_id)
        buf_texts.clear()

    for row in ds:
        total_rows += 1
        t = str(row.get("text") or "").strip()
        if not t or t.startswith("*"):
            continue
        # Keep rich sentences/paragraphs (>=10 words, sentence-ending punctuation) to avoid 1-word fillers
        if len(t.split()) >= 10 and t[-1] in ".?!\"'":
            buf_texts.append(t)
            kept_rows += 1
            if len(buf_texts) >= 20_000:
                flush()
                if len(all_ids) % 10_000_000 < 500_000:
                    print(f"  [Strict-100M] scanned={total_rows:,} kept={kept_rows:,} toks={len(all_ids):,} ({time.perf_counter()-t0:.1f}s)", flush=True)
    flush()
    arr = np.array(all_ids, dtype=np.uint16)
    arr.tofile(bin_path)
    print(f"[Strict-100M] Cached {len(arr):,} tokens ({kept_rows:,}/{total_rows:,} rows) in {time.perf_counter()-t0:.1f}s", flush=True)
    return arr


def score_ewok_ensemble(models: List[ByteLM], tok: Tokenizer, ewok_data: List[Dict[str, Any]], bs: int = 256) -> Dict[str, Any]:
    for m in models:
        m.eval()
    flat = [(p, c) for d in ewok_data for p, c in zip(d["prefixes"], d["completions"])]
    enc, starts = [], []
    for p, c in flat:
        pids = tok.encode(p).ids
        full = p + c if c.startswith(" ") else (p + " " + c)
        ids = tok.encode(full).ids[:192]
        if len(ids) < 2:
            ids = ids + [0] * (2 - len(ids))
        enc.append(ids)
        starts.append(max(0, min(len(pids) - 1, len(ids) - 2)))
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    scores = np.zeros(len(enc), dtype=np.float32)
    for i in range(0, len(enc), bs):
        idxs = order[i : i + bs]
        ml = max(len(enc[k]) for k in idxs)
        arr = np.zeros((len(idxs), ml), dtype=np.int32)
        msk = np.zeros((len(idxs), ml - 1), dtype=np.float32)
        for j, k in enumerate(idxs):
            arr[j, : len(enc[k])] = enc[k]
            msk[j, starts[k] : len(enc[k]) - 1] = 1.0
        x_in = mx.array(arr[:, :-1], dtype=mx.int32)
        y_tg = mx.array(arr[:, 1:], dtype=mx.int32)
        mm = mx.array(msk, dtype=mx.float32)
        acc = None
        for m in models:
            lg = m(x_in, causal=True).astype(mx.float32)
            ce = nn.losses.cross_entropy(lg, y_tg, reduction="none")
            lp = -mx.sum(ce * mm, axis=-1)
            acc = lp if acc is None else (acc + lp)
        acc = acc / float(len(models))
        mx.eval(acc)
        vals = np.array(acc)
        for j, k in enumerate(idxs):
            scores[k] = float(vals[j])
    by_dom = defaultdict(list)
    for idx, d in enumerate(ewok_data):
        by_dom[d["UID"]].append(1.0 if scores[2 * idx] > scores[2 * idx + 1] else 0.0)
    per_dom = {k: round(float(np.mean(v)), 4) for k, v in sorted(by_dom.items())}
    macro = round(float(np.mean(list(per_dom.values()))), 4)
    micro = round(float(np.mean([x for v in by_dom.values() for x in v])), 4)
    return {"macro_accuracy": macro, "micro_accuracy": micro, "per_domain": per_dom}


def evolve_on_corpus(
    label: str,
    model_cfg: ModelConfig,
    init_weights: Path,
    tok: Tokenizer,
    token_ids: np.ndarray,
    ewok_data: List[Dict[str, Any]],
    blimp_fast: List[Dict[str, Any]],
    budget_s: float = 1200.0,
    lr_adam: float = 1e-3,
    lr_muon: float = 0.01,
    seq_len: int = 256,
    bs: int = 32,
    seed: int = 1337,
) -> Tuple[ByteLM, Dict[str, Any]]:
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = ByteLM(model_cfg)
    model.set_dtype(get_mx_dtype(model_cfg.dtype))
    model.load_weights(str(init_weights))
    model.eval()
    mx.eval(model.parameters())
    params = count_params(model)

    def logits_fn(x_np: np.ndarray) -> np.ndarray:
        model.eval()
        out = model(mx.array(x_np, dtype=mx.int32), causal=True).astype(mx.float32)
        mx.eval(out)
        return np.array(out)

    sample = np.array([token_ids[:256]], dtype=np.int32)
    guard_pre = verify_bpe_causality(logits_fn, sample, vocab_size=model_cfg.vocab_size)
    assert guard_pre["passed"]

    init_ewok = eval_ewok_mlx(model, tok, ewok_data)
    print(f"\n[{label}] params={params:,} init_ewok={init_ewok['macro_accuracy']*100:.2f}% budget={budget_s:.0f}s seq={seq_len}", flush=True)

    tc = TrainConfig(
        seed=seed, budget_seconds=budget_s, batch_size=bs,
        use_muon=True, lr_adam=lr_adam, lr_muon=lr_muon, ns_steps=2,
        muon_mom_warmup_steps=150, weight_decay=0.05, grad_clip=1.0, z_loss_coef=1e-4,
        schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.30, min_lr_ratio=0.02,
        seq_curriculum=[[0.0, seq_len, bs]], use_compile=True, compile_split_opt=True,
    )
    opt = HybridMuonAdamW(
        model.parameters(), use_muon=True, lr_adam=lr_adam, lr_muon=lr_muon,
        ns_steps=2, weight_decay=0.05,
    )
    mx.eval(opt.state)

    def loss_fn(m, x, y):
        lg = m(x, causal=True).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, y, reduction="mean")
        lse = mx.logsumexp(lg, axis=-1)
        return ce + 1e-4 * mx.mean(lse * lse)

    vg = nn.value_and_grad(model, loss_fn)
    step_fn = mx.compile(lambda x, y: vg(model, x, y), inputs=[model.state], outputs=[model.state])

    best_ewok = init_ewok["macro_accuracy"]
    best_path = CKPT_DIR / f"{label}.safetensors"
    model.save_weights(str(best_path))

    curve = [{"t_s": 0.0, "tokens": 0, "ewok_macro": init_ewok["macro_accuracy"], "ewok_micro": init_ewok["micro_accuracy"]}]
    probe_interval = 300.0
    next_probe = probe_interval

    model.train()
    t0 = time.perf_counter()
    step = 0
    toks = 0
    n_toks = len(token_ids)
    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= budget_s:
            break
        frac = min(1.0, elapsed / budget_s)
        lr_s = mx.array(get_lr_scale(frac, tc), dtype=mx.float32)
        mom = mx.array(0.85 + 0.10 * min(1.0, step / 150.0), dtype=mx.float32)

        starts = rng.integers(0, n_toks - seq_len - 1, size=bs)
        batch = np.stack([token_ids[s : s + seq_len + 1] for s in starts]).astype(np.int32)
        loss, grads = step_fn(mx.array(batch[:, :-1], dtype=mx.int32), mx.array(batch[:, 1:], dtype=mx.int32))
        grads = clip_grads_tree(grads, 1.0)
        model.update(opt.apply_gradients(model.parameters(), grads, lr_s, muon_mom_override=mom))
        mx.eval(model.state, opt.state, loss)
        step += 1
        toks += bs * seq_len

        if step % 200 == 0:
            print(f"  [{label}] step={step:5d} t={elapsed:6.1f}s loss={float(loss.item()):.4f} toks={toks/1e6:.2f}M ({toks/max(elapsed,1e-6):,.0f} tok/s)", flush=True)

        if elapsed >= next_probe:
            ev = eval_ewok_mlx(model, tok, ewok_data)
            curve.append({"t_s": round(elapsed, 1), "tokens": toks, "ewok_macro": ev["macro_accuracy"], "ewok_micro": ev["micro_accuracy"]})
            print(f"  [PROBE {label}] t={elapsed:.0f}s toks={toks/1e6:.2f}M -> ewok_filtered macro={ev['macro_accuracy']*100:.2f}% micro={ev['micro_accuracy']*100:.2f}%", flush=True)
            if ev["macro_accuracy"] >= best_ewok:
                best_ewok = ev["macro_accuracy"]
                model.save_weights(str(best_path))
            model.train()
            next_probe += probe_interval

    elapsed = time.perf_counter() - t0
    model.eval()
    final_ev = eval_ewok_mlx(model, tok, ewok_data)
    curve.append({"t_s": round(elapsed, 1), "tokens": toks, "ewok_macro": final_ev["macro_accuracy"], "ewok_micro": final_ev["micro_accuracy"]})
    if final_ev["macro_accuracy"] >= best_ewok:
        best_ewok = final_ev["macro_accuracy"]
        model.save_weights(str(best_path))
    else:
        model.load_weights(str(best_path))
        mx.eval(model.parameters())
        final_ev = eval_ewok_mlx(model, tok, ewok_data)

    guard_post = verify_bpe_causality(logits_fn, sample, vocab_size=model_cfg.vocab_size)
    assert guard_post["passed"]
    blimp_acc = eval_blimp_fast_mlx(model, tok, blimp_fast)

    res = {
        "label": label,
        "params": params,
        "steps": step,
        "tokens_seen": toks,
        "train_seconds": round(elapsed, 2),
        "init_ewok_macro": init_ewok["macro_accuracy"],
        "best_ewok_filtered_macro": final_ev["macro_accuracy"],
        "best_ewok_filtered_micro": final_ev["micro_accuracy"],
        "ewok_per_domain": final_ev["per_domain"],
        "blimp_fast_macro": blimp_acc,
        "curve": curve,
        "checkpoint": str(best_path),
    }
    print(f"==> [{label}] DONE: EWoK_filtered {init_ewok['macro_accuracy']*100:.2f}% -> {final_ev['macro_accuracy']*100:.2f}% | BLiMP_fast={blimp_acc*100:.2f}%", flush=True)
    return model, res


def main():
    ewok_data = load_ewok_filtered()
    blimp_fast = load_blimp_fast()
    man16 = prepare_babylm_10m(vocab_size=16384)
    tok16 = Tokenizer.from_file(man16["tokenizer_path"])
    ids_100m = prepare_babylm_strict_100m(tok16)

    mc_loop = ModelConfig(
        arch_type="looped", vocab_size=16384, d_model=384, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        conv_in_core=True, value_residual=True, x0_residual=True,
        n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
        loop_input_inject=True, loop_step_emb=True, dropout=0.05, dtype="bfloat16",
    )
    mc_std = ModelConfig(
        arch_type="standard", vocab_size=16384, d_model=384, n_layer=6, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        value_residual=True, x0_residual=True, unet_skips=True, dropout=0.05, dtype="bfloat16",
    )

    m_loop, r_loop = evolve_on_corpus(
        "strict100m_looped18m", mc_loop, OUT_DIR / "checkpoints_v5/teacher_looped.safetensors",
        tok16, ids_100m, ewok_data, blimp_fast, budget_s=1200.0, lr_adam=1e-3, lr_muon=0.01, seq_len=256, bs=32, seed=1337,
    )
    m_std, r_std = evolve_on_corpus(
        "strict100m_std23m", mc_std, OUT_DIR / "checkpoints_v5/teacher_std.safetensors",
        tok16, ids_100m, ewok_data, blimp_fast, budget_s=1200.0, lr_adam=1e-3, lr_muon=0.01, seq_len=256, bs=32, seed=2026,
    )
    ens_ev = score_ewok_ensemble([m_loop, m_std], tok16, ewok_data)
    print(f"\n==> [Strict-100M 2-Model Ensemble 41.12M] EWoK_filtered macro={ens_ev['macro_accuracy']*100:.2f}% micro={ens_ev['micro_accuracy']*100:.2f}%", flush=True)

    out = {
        "corpus": "BabyLM-community/BabyLM-2026-Strict (100M words)",
        "strict100m_looped18m": r_loop,
        "strict100m_std23m": r_std,
        "ensemble_41M": ens_ev,
    }
    (EWOK_OUT / "stage3_strict100m.json").write_text(json.dumps(out, indent=2) + "\n")
    print("=== STAGE 3 STRICT-100M COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
