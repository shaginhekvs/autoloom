"""
AutoLoom v5 TinyStories 20%-Better Campaign:
Target: Beat `roneneldan/TinyStories-3M` (8.28M total params, 0.6066 BPB) by >= 20% lower BPB
(<= 0.4853 BPB, byte PPL <= 1.400) on the EXACT SAME 512 official `roneneldan/TinyStories`
validation stories under strict anti-cheat verification.

AutoLoom v5 Upgrades:
  1. Uses 1,000,000 official `roneneldan/TinyStories` train stories (~220M tokens, strictly
     disjoint from `split="validation"`, zero multi-epoch repetition).
  2. Lossless train-only Byte-Level BPE-8192 with explicit `<|endoftext|>` story boundary token
     (verified 100% exact byte-for-byte round-trip on all 512 official validation stories).
  3. Scaled AutoLoom capacity:
       - Standard Hybrid 6L/384d (16.93M params, V=8192, 6,300s = 105 min)
       - Looped Recurrent-Depth 1+2x3+1 / 384d (13.38M params, 8 eff layers, V=8192, 6,300s)
  4. Full anti-cheat suite: step-0 random-init BPB guard (persisted to JSON), pre- and post-training
     causal perturbation guards (`prefix_max_abs_diff = 0.0`).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Any, List

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.bench_tinystories3m import (
    DATA_DIR,
    OUT_DIR,
    eval_autoloom_on_stories,
    eval_hf_tinystories3m,
    get_official_val_stories,
)
from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.mlx_optimizers import HybridMuonAdamW
from candidates.run_mlx_trial import TrainConfig, clip_grads_tree, get_lr_scale
from harness.run_bpe_horizon import verify_bpe_causality


def prepare_ts_v5_bpe8192(stories: List[str], n_train_stories: int = 1_000_000) -> Dict[str, Any]:
    tok_path = DATA_DIR / "ts_v5_bpe8192.json"
    train_bin = DATA_DIR / "ts_v5_train_1m_bpe8192.bin"
    man_path = DATA_DIR / "ts_v5_bpe8192_manifest.json"
    if man_path.exists() and tok_path.exists() and train_bin.exists():
        return json.loads(man_path.read_text())

    ds_train = load_dataset("roneneldan/TinyStories", split="train")
    n_use = min(n_train_stories, len(ds_train))
    print(f"[TinyStories-v5] Loading {n_use:,} official train stories...", flush=True)
    train_texts = [ds_train[i]["text"].strip() for i in range(n_use) if ds_train[i]["text"]]

    t0 = time.perf_counter()
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=8192,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<|endoftext|>"],
    )
    tok.train_from_iterator(train_texts[:50_000], trainer=trainer)
    tok.save(str(tok_path))
    tok_s = time.perf_counter() - t0

    # Verify 100% exact byte-for-byte lossless round-trip on all 512 official validation stories
    for s in stories:
        enc = tok.encode(s).ids
        assert tok.decode(enc).encode("utf-8") == s.encode("utf-8"), "Lossless round-trip failed!"

    eot_id = tok.token_to_id("<|endoftext|>")
    assert eot_id is not None
    chunks = []
    batch_sz = 20_000
    for i in range(0, len(train_texts), batch_sz):
        encs = tok.encode_batch(train_texts[i : i + batch_sz])
        buf = []
        for e in encs:
            if e.ids:
                buf.extend(e.ids)
                buf.append(eot_id)
        chunks.append(np.array(buf, dtype=np.uint16))
    train_ids = np.concatenate(chunks)
    train_ids.tofile(train_bin)

    man = {
        "source": f"roneneldan/TinyStories (split=train, first {len(train_texts):,} stories)",
        "num_train_stories": len(train_texts),
        "tokenizer_path": str(tok_path),
        "tokenizer_sha256": hashlib.sha256(tok_path.read_bytes()).hexdigest(),
        "train_seconds": round(tok_s, 3),
        "vocab_size": tok.get_vocab_size(),
        "train_tokens": int(len(train_ids)),
        "exact_lossless_val_512": True,
    }
    man_path.write_text(json.dumps(man, indent=2) + "\n")
    print(f"[TinyStories-v5] Tokenized {len(train_ids):,} train tokens (V=8192) in {tok_s:.2f}s tok-train", flush=True)
    return man


def train_ts_v5(
    label: str,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    stories: List[str],
    hf_bpb: float,
) -> Dict[str, Any]:
    mx.random.seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    man = prepare_ts_v5_bpe8192(stories)
    tok = Tokenizer.from_file(man["tokenizer_path"])
    train_ids = np.fromfile(DATA_DIR / "ts_v5_train_1m_bpe8192.bin", dtype=np.uint16)

    model = ByteLM(model_cfg)
    model.set_dtype(get_mx_dtype(model_cfg.dtype))
    model.eval()
    mx.eval(model.parameters())
    params = count_params(model)

    def logits_fn(x_np: np.ndarray) -> np.ndarray:
        model.eval()
        out = model(mx.array(x_np, dtype=mx.int32)).astype(mx.float32)
        mx.eval(out)
        return np.array(out)

    sample_ids = np.array([tok.encode(stories[0]).ids[:256]], dtype=np.int32)
    guard_causal_pre = verify_bpe_causality(logits_fn, sample_ids, vocab_size=model_cfg.vocab_size)
    init_ev = eval_autoloom_on_stories(model, tok, stories[:64])
    guard_init = {
        "step0_bpb": round(init_ev["bpb"], 4),
        "passed": bool(init_ev["bpb"] >= 2.5),
    }
    assert guard_causal_pre["passed"] and guard_init["passed"]
    target_20pct = hf_bpb * 0.80
    print(f"[{label}] params={params:,} V={model_cfg.vocab_size} step0_bpb={init_ev['bpb']:.3f} "
          f"causal_pre=True | 20%-better target <= {target_20pct:.4f} BPB", flush=True)

    opt = HybridMuonAdamW(
        model.parameters(), use_muon=True, lr_adam=train_cfg.lr_adam, lr_muon=train_cfg.lr_muon,
        ns_steps=train_cfg.ns_steps, weight_decay=train_cfg.weight_decay,
    )
    mx.eval(opt.state)

    def loss_fn(m, x, y):
        lg = m(x).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, y, reduction="mean")
        lse = mx.logsumexp(lg, axis=-1)
        return ce + train_cfg.z_loss_coef * mx.mean(lse * lse)

    lg_fn = nn.value_and_grad(model, loss_fn)
    if train_cfg.compile_split_opt:
        def raw_fb(x, y):
            l, g = lg_fn(model, x, y)
            return l, clip_grads_tree(g, train_cfg.grad_clip)
        cfb = mx.compile(raw_fb, inputs=[model.state], outputs=[model.state])
        def step_fn(x, y, lr_s, mom):
            l, g = cfb(x, y)
            model.update(opt.apply_gradients(model.parameters(), g, lr_s, muon_mom_override=mom))
            return l
    else:
        def raw_step(x, y, lr_s, mom):
            l, g = lg_fn(model, x, y)
            g = clip_grads_tree(g, train_cfg.grad_clip)
            model.update(opt.apply_gradients(model.parameters(), g, lr_s, muon_mom_override=mom))
            return l
        step_fn = mx.compile(raw_step, inputs=[model.state, opt.state], outputs=[model.state, opt.state])

    rng = np.random.default_rng(train_cfg.seed)
    elapsed, step, toks = 0.0, 0, 0
    offsets_cache = {}
    marks = [300.0, 600.0, 1200.0, 1800.0, 2700.0, 3600.0, 4500.0, 5400.0, 6300.0]
    mi = 0
    curve = []
    model.train()
    while elapsed < train_cfg.budget_seconds:
        frac = min(1.0, elapsed / train_cfg.budget_seconds)
        lr_s = mx.array(get_lr_scale(frac, train_cfg), dtype=mx.float32)
        mom = mx.array(0.85 + 0.10 * min(1.0, step / 300.0), dtype=mx.float32)
        sl, bs = 256, train_cfg.batch_size
        for sf, s_l, b_s in train_cfg.seq_curriculum:
            if frac >= sf:
                sl, bs = int(s_l), int(b_s)
        if sl not in offsets_cache:
            offsets_cache[sl] = np.arange(sl + 1)[None, :]
        t0 = time.perf_counter()
        starts = rng.integers(0, len(train_ids) - sl - 1, size=bs)[:, None]
        b = train_ids[starts + offsets_cache[sl]]
        l = step_fn(mx.array(b[:, :-1], dtype=mx.int32), mx.array(b[:, 1:], dtype=mx.int32), lr_s, mom)
        mx.eval(l, model.state, opt.state)
        elapsed += time.perf_counter() - t0
        step += 1
        toks += bs * sl

        if mi < len(marks) and elapsed >= marks[mi]:
            mx.eval(model.state, opt.state)
            model.eval()
            ev = eval_autoloom_on_stories(model, tok, stories[:128])
            curve.append({"train_seconds": round(elapsed, 1), "tokens_seen": toks, "val128_bpb": ev["bpb"]})
            print(f"[{label}] t={elapsed:6.1f}s step={step:5d} tok={toks:11,d} tok/s={toks/elapsed:6.0f} "
                  f"val128_bpb={ev['bpb']:.4f} (20% target <= {target_20pct:.4f})", flush=True)
            model.train()
            while mi < len(marks) and elapsed >= marks[mi]:
                mi += 1

    mx.eval(model.state, opt.state)
    model.eval()
    guard_causal_post = verify_bpe_causality(logits_fn, sample_ids, vocab_size=model_cfg.vocab_size)
    final_ev = eval_autoloom_on_stories(model, tok, stories)
    bpb = final_ev["bpb"]
    pct_better = (1.0 - bpb / hf_bpb) * 100.0
    beat_20pct = bool(guard_causal_post["passed"] and bpb <= target_20pct)
    res = {
        "label": label,
        "params": params,
        "vocab_size": model_cfg.vocab_size,
        "train_seconds": round(elapsed, 2),
        "tokenizer_train_seconds": man["train_seconds"],
        "tokens_seen": toks,
        "guards": {"init": guard_init, "causal_pre": guard_causal_pre, "causal_post": guard_causal_post},
        "eval_512_official_val": final_ev,
        "hf_target_bpb": hf_bpb,
        "target_20pct_bpb": round(target_20pct, 4),
        "pct_lower_bpb_vs_hf": round(pct_better, 2),
        "beat_20pct_hf_tinystories_3m": beat_20pct,
        "curve": curve,
    }
    (OUT_DIR / f"{label}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[{label}] DONE bpb={bpb:.4f} vs HF={hf_bpb:.4f} ({pct_better:+.2f}% lower) | BEAT_20PCT={beat_20pct}", flush=True)
    return res


def main():
    stories = get_official_val_stories()
    hf_res = eval_hf_tinystories3m(stories)
    hf_bpb = hf_res["bpb"]

    runs = [
        (
            "autoloom_v5_std_6L384_V8k_ts_6300s",
            ModelConfig(
                arch_type="standard", vocab_size=8192, d_model=384, n_layer=6, n_head=6, n_kv_head=6,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=6300.0, batch_size=32,
                use_muon=True, lr_adam=4e-3, lr_muon=0.035, ns_steps=2,
                muon_mom_warmup_steps=300, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.015, cooldown_frac=0.25, min_lr_ratio=0.0,
                seq_curriculum=[[0.0, 128, 32], [0.02, 256, 32], [0.88, 512, 16]],
                use_compile=True, compile_split_opt=False,
            ),
        ),
        (
            "autoloom_v5_looped_d384_2x3_V8k_ts_6300s",
            ModelConfig(
                arch_type="looped", vocab_size=8192, d_model=384, n_head=6, n_kv_head=6,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                conv_in_core=True, value_residual=True, x0_residual=True,
                n_prelude=1, n_loop_layers=2, n_loops=3, n_coda=1,
                loop_input_inject=True, loop_step_emb=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=6300.0, batch_size=32,
                use_muon=True, lr_adam=4e-3, lr_muon=0.035, ns_steps=2,
                muon_mom_warmup_steps=300, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.015, cooldown_frac=0.25, min_lr_ratio=0.0,
                seq_curriculum=[[0.0, 128, 32], [0.02, 256, 32], [0.88, 512, 16]],
                use_compile=True, compile_split_opt=True,
            ),
        ),
    ]

    results = {"hf_baseline": hf_res, "autoloom_v5_runs": {}}
    for label, mc, tc in runs:
        results["autoloom_v5_runs"][label] = train_ts_v5(label, mc, tc, stories, hf_bpb)
        # Save incremental summary after each run
        (OUT_DIR / "summary_v5.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== TINYSTORIES-3M V5 (20%-BETTER CAMPAIGN) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
