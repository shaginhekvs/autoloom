"""
Public Hugging Face Benchmark 1: Beat `roneneldan/TinyStories-3M` on official
`roneneldan/TinyStories` validation split using exact tokenizer-invariant Bits-Per-Byte (BPB).

Strict Anti-Cheat Rules:
  - Evaluates both HF `roneneldan/TinyStories-3M` and AutoLoom on the EXACT SAME 512 official
    validation stories from `roneneldan/TinyStories` (`split="validation"`).
  - Exact BPB = total NLL bits / exact raw UTF-8 byte count of all predicted story bytes.
  - AutoLoom trains strictly on `TinyStories` train split (`reference/tinytransformer/data/train.zip`
    or HF `train` split), with a lossless train-only Byte-Level BPE-4096 tokenizer (verified
    exact byte-for-byte round-trip on all 512 validation stories).
  - Enforces step-0 random-init guard and pre-/post-training causal perturbation guard.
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
import torch
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.mlx_optimizers import HybridMuonAdamW
from candidates.run_mlx_trial import TrainConfig, clip_grads_tree, get_lr_scale
from evaluator.eval_frozen import bootstrap_ci
from harness.run_bpe_horizon import verify_bpe_causality

OUT_DIR = ROOT / "research" / "hf-benchmarks" / "tinystories-3m"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = ROOT / "data" / "tinystories_hf"
DATA_DIR.mkdir(parents=True, exist_ok=True)

NUM_VAL_STORIES = 512
MAX_SEQ_LEN = 512


def get_official_val_stories() -> List[str]:
    cache = DATA_DIR / "official_val_512.json"
    if cache.exists():
        return json.loads(cache.read_text())
    ds = load_dataset("roneneldan/TinyStories", split="validation")
    # Deterministic evenly spaced 512 non-empty stories (64..1500 UTF-8 bytes so BOTH
    # GPT-Neo 50k BPE and AutoLoom BPE-4096 encode 100% of every story within MAX_SEQ_LEN=512
    # with zero truncation bias).
    texts = [
        t.strip()
        for t in ds["text"]
        if t and 64 <= len(t.strip().encode("utf-8")) <= 1500
    ]
    step = max(1, len(texts) // NUM_VAL_STORIES)
    selected = [texts[i * step] for i in range(NUM_VAL_STORIES)]
    cache.write_text(json.dumps(selected, indent=2) + "\n")
    return selected


def eval_hf_tinystories3m(stories: List[str]) -> Dict[str, Any]:
    cache = OUT_DIR / "hf_tinystories_3m_eval.json"
    if cache.exists():
        return json.loads(cache.read_text())

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained("roneneldan/TinyStories-3M")
    model = AutoModelForCausalLM.from_pretrained("roneneldan/TinyStories-3M").to(device)
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    non_emb_params = total_params - sum(p.numel() for n, p in model.named_parameters() if "wte" in n or "lm_head" in n)

    inv_ln2 = 1.0 / math.log(2.0)
    story_bits, story_bytes = [], []
    with torch.no_grad():
        for s in stories:
            ids = tok.encode(s, add_special_tokens=False)
            if len(ids) < 2:
                continue
            ids = ids[:MAX_SEQ_LEN]
            # Exact raw UTF-8 bytes of the predicted suffix ids[1:]
            pred_bytes = len(tok.decode(ids[1:]).encode("utf-8"))
            if pred_bytes == 0:
                continue
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            logits = model(x).logits.float()
            nll_nats = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum").item()
            story_bits.append(nll_nats * inv_ln2)
            story_bytes.append(pred_bytes)

    bits_arr = np.array(story_bits, dtype=np.float64)
    bytes_arr = np.array(story_bytes, dtype=np.float64)
    bpb = float(bits_arr.sum() / bytes_arr.sum())
    ci_lo, ci_hi = bootstrap_ci(bits_arr / bytes_arr)
    res = {
        "model_id": "roneneldan/TinyStories-3M",
        "total_params": int(total_params),
        "non_emb_params": int(non_emb_params),
        "vocab_size": int(tok.vocab_size),
        "num_stories": int(len(story_bits)),
        "total_predicted_bytes": int(bytes_arr.sum()),
        "bpb": bpb,
        "bpb_ci95": [ci_lo, ci_hi],
        "byte_perplexity": float(2.0 ** bpb),
    }
    cache.write_text(json.dumps(res, indent=2) + "\n")
    print("[HF-BASELINE] roneneldan/TinyStories-3M:", json.dumps(res, indent=2), flush=True)
    return res


def prepare_ts_bpe4096(stories: List[str]) -> Dict[str, Any]:
    tok_path = DATA_DIR / "ts_hf_bpe4096.json"
    train_bin = DATA_DIR / "ts_hf_train_bpe4096.bin"
    manifest_path = DATA_DIR / "ts_hf_bpe4096_manifest.json"
    if manifest_path.exists() and tok_path.exists() and train_bin.exists():
        return json.loads(manifest_path.read_text())

    # Use strictly the official `roneneldan/TinyStories` train split (first 300k stories, ~270 MB;
    # zero overlap with `split="validation"` and exact native `\n\n` paragraph formatting).
    ds_train = load_dataset("roneneldan/TinyStories", split="train")
    n_train_stories = min(300_000, len(ds_train))
    train_texts = [ds_train[i]["text"].strip() for i in range(n_train_stories) if ds_train[i]["text"]]
    print(f"[TinyStories-HF] Loaded {len(train_texts):,} official train stories", flush=True)

    t0 = time.perf_counter()
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=4096,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[],
    )
    tok.train_from_iterator(train_texts[:30_000], trainer=trainer)
    tok.save(str(tok_path))
    tok_train_s = time.perf_counter() - t0

    # Verify 100% exact byte-for-byte lossless round-trip on all 512 official val stories
    for s in stories:
        enc = tok.encode(s).ids
        assert tok.decode(enc).encode("utf-8") == s.encode("utf-8"), "Lossless round-trip failed!"

    # Encode in batches to keep memory low
    chunks_ids = []
    batch_sz = 10_000
    for i in range(0, len(train_texts), batch_sz):
        joined = "\n\n".join(train_texts[i : i + batch_sz]) + "\n\n"
        chunks_ids.append(np.array(tok.encode(joined).ids, dtype=np.uint16))
    train_ids = np.concatenate(chunks_ids)
    train_ids.tofile(train_bin)
    manifest = {
        "source": "roneneldan/TinyStories (split=train, first 300k stories)",
        "num_train_stories": len(train_texts),
        "tokenizer_path": str(tok_path),
        "tokenizer_sha256": hashlib.sha256(tok_path.read_bytes()).hexdigest(),
        "train_seconds": round(tok_train_s, 3),
        "vocab_size": tok.get_vocab_size(),
        "train_tokens": int(len(train_ids)),
        "exact_lossless_val_512": True,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[TinyStories-HF] Tokenized {len(train_ids):,} train tokens in {tok_train_s:.2f}s tok-train", flush=True)
    return manifest


def eval_autoloom_on_stories(model, tok: Tokenizer, stories: List[str]) -> Dict[str, Any]:
    inv_ln2 = 1.0 / math.log(2.0)
    story_bits, story_bytes = [], []
    for s in stories:
        ids = tok.encode(s).ids[:MAX_SEQ_LEN]
        if len(ids) < 2:
            continue
        pred_bytes = len(tok.decode(ids[1:]).encode("utf-8"))
        if pred_bytes == 0:
            continue
        x = mx.array([ids[:-1]], dtype=mx.int32)
        y = mx.array([ids[1:]], dtype=mx.int32)
        logits = model(x).astype(mx.float32)
        mx.eval(logits)
        nll = float(nn.losses.cross_entropy(logits, y, reduction="sum").item())
        story_bits.append(nll * inv_ln2)
        story_bytes.append(pred_bytes)
    bits_arr = np.array(story_bits, dtype=np.float64)
    bytes_arr = np.array(story_bytes, dtype=np.float64)
    bpb = float(bits_arr.sum() / bytes_arr.sum())
    ci_lo, ci_hi = bootstrap_ci(bits_arr / bytes_arr)
    return {
        "bpb": bpb,
        "bpb_ci95": [ci_lo, ci_hi],
        "byte_perplexity": float(2.0 ** bpb),
        "num_stories": int(len(story_bits)),
        "total_predicted_bytes": int(bytes_arr.sum()),
    }


def train_autoloom_ts(
    label: str,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    stories: List[str],
    target_bpb: float,
) -> Dict[str, Any]:
    mx.random.seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    manifest = prepare_ts_bpe4096(stories)
    tok = Tokenizer.from_file(manifest["tokenizer_path"])
    train_ids = np.fromfile(DATA_DIR / "ts_hf_train_bpe4096.bin", dtype=np.uint16)

    model = ByteLM(model_cfg)
    model.set_dtype(get_mx_dtype(model_cfg.dtype))
    mx.eval(model.parameters())
    params = count_params(model)

    def logits_fn(x_np: np.ndarray) -> np.ndarray:
        out = model(mx.array(x_np, dtype=mx.int32)).astype(mx.float32)
        mx.eval(out)
        return np.array(out)

    # Anti-cheat checks
    sample_ids = np.array([tok.encode(stories[0]).ids[:256]], dtype=np.int32)
    guard_causal_pre = verify_bpe_causality(logits_fn, sample_ids, vocab_size=model_cfg.vocab_size)
    init_ev = eval_autoloom_on_stories(model, tok, stories[:64])
    print(f"[{label}] params={params:,} step0_bpb={init_ev['bpb']:.3f} causal_pre={guard_causal_pre['passed']}", flush=True)
    assert guard_causal_pre["passed"] and init_ev["bpb"] >= 2.5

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
    marks = [60.0, 120.0, 180.0, 300.0, 600.0, 900.0, 1200.0]
    mi = 0
    curve = []
    while elapsed < train_cfg.budget_seconds:
        frac = min(1.0, elapsed / train_cfg.budget_seconds)
        lr_s = mx.array(get_lr_scale(frac, train_cfg), dtype=mx.float32)
        mom = mx.array(0.85 + 0.10 * min(1.0, step / 200.0), dtype=mx.float32)
        sl, bs = 512, train_cfg.batch_size
        for sf, s_l, b_s in train_cfg.seq_curriculum:
            if frac >= sf:
                sl, bs = int(s_l), int(b_s)
        if sl not in offsets_cache:
            offsets_cache[sl] = np.arange(sl + 1)[None, :]
        t0 = time.perf_counter()
        starts = rng.integers(0, len(train_ids) - sl - 1, size=bs)[:, None]
        b = train_ids[starts + offsets_cache[sl]]
        l = step_fn(mx.array(b[:, :-1], dtype=mx.int32), mx.array(b[:, 1:], dtype=mx.int32), lr_s, mom)
        if step % 4 != 3:
            mx.async_eval(l, model.state, opt.state)
        else:
            mx.eval(l, model.state, opt.state)
        elapsed += time.perf_counter() - t0
        step += 1
        toks += bs * sl

        if mi < len(marks) and elapsed >= marks[mi]:
            mx.eval(model.state, opt.state)
            ev = eval_autoloom_on_stories(model, tok, stories[:128])
            curve.append({"train_seconds": round(elapsed, 2), "tokens_seen": toks, "val128_bpb": ev["bpb"]})
            print(f"[{label}] t={elapsed:5.1f}s step={step:5d} tok={toks:9,d} val128_bpb={ev['bpb']:.4f} (HF target {target_bpb:.4f})", flush=True)
            while mi < len(marks) and elapsed >= marks[mi]:
                mi += 1

    mx.eval(model.state, opt.state)
    guard_causal_post = verify_bpe_causality(logits_fn, sample_ids, vocab_size=model_cfg.vocab_size)
    final_ev = eval_autoloom_on_stories(model, tok, stories)
    beat_hf = bool(guard_causal_post["passed"] and final_ev["bpb"] < target_bpb)
    res = {
        "label": label,
        "params": params,
        "train_seconds": round(elapsed, 2),
        "tokenizer_train_seconds": manifest["train_seconds"],
        "tokens_seen": toks,
        "guards": {"causal_pre": guard_causal_pre, "causal_post": guard_causal_post},
        "eval_512_official_val": final_ev,
        "hf_target_bpb": target_bpb,
        "beat_hf_tinystories_3m": beat_hf,
        "margin_bpb": round(target_bpb - final_ev["bpb"], 4),
        "curve": curve,
    }
    (OUT_DIR / f"{label}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[{label}] DONE bpb={final_ev['bpb']:.4f} vs HF TinyStories-3M={target_bpb:.4f} | BEAT={beat_hf}", flush=True)
    return res


def main():
    stories = get_official_val_stories()
    hf_res = eval_hf_tinystories3m(stories)
    target_bpb = hf_res["bpb"]

    # AutoLoom Harness v3: Both models strictly SMALLER in total parameters than HF TinyStories-3M (8.28M total):
    # - Standard Hybrid 6L/256d (V=4096): ~6.82M total params (18% smaller than HF 8.28M)
    # - Looped Recurrent-Depth 1+1x4+1 / 320d (V=4096): ~6.31M total params (24% smaller than HF 8.28M)
    runs = [
        (
            "autoloom_v3_std_6L256_ts_1200s",
            ModelConfig(
                arch_type="standard", vocab_size=4096, d_model=256, n_layer=6, n_head=4, n_kv_head=4,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=1200.0, batch_size=32,
                use_muon=True, lr_adam=5e-3, lr_muon=0.04, ns_steps=2,
                muon_mom_warmup_steps=200, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.02, cooldown_frac=0.25, min_lr_ratio=0.0,
                seq_curriculum=[[0.0, 128, 32], [0.03, 256, 32], [0.10, 512, 16]],
                use_compile=True, compile_split_opt=False,
            ),
        ),
        (
            "autoloom_v3_looped_d320_ts_1200s",
            ModelConfig(
                arch_type="looped", vocab_size=4096, d_model=320, n_head=5, n_kv_head=5,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                conv_in_core=True, value_residual=True, x0_residual=True,
                n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
                loop_input_inject=True, loop_step_emb=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=1200.0, batch_size=32,
                use_muon=True, lr_adam=5e-3, lr_muon=0.04, ns_steps=2,
                muon_mom_warmup_steps=200, weight_decay=0.02, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.02, cooldown_frac=0.25, min_lr_ratio=0.0,
                seq_curriculum=[[0.0, 128, 32], [0.03, 256, 32], [0.10, 512, 16]],
                use_compile=True, compile_split_opt=True,
            ),
        ),
    ]

    results = {"hf_baseline": hf_res, "autoloom_runs": {}}
    for label, mc, tc in runs:
        results["autoloom_runs"][label] = train_autoloom_ts(label, mc, tc, stories, target_bpb)
    (OUT_DIR / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== TINYSTORIES-3M HF BENCHMARK COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
