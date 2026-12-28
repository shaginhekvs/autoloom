"""
Public Hugging Face Benchmark 2: BabyLM Strict-Small (10M words) -> BLiMP (67 tasks).
Benchmarks official HF checkpoint `BabyLM-community/babylm-baseline-10m-gpt2` on the
official `nyu-mll/blimp` grammatical minimal-pair benchmark (67 subtasks), then trains
AutoLoom Harness v3 strictly on the BabyLM 10M-word corpus (`BabyLM-community/BabyLM-2026-Strict-Small`) with
zero extra data and evaluates on the exact same BLiMP suite.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
import torch.nn.functional as F
from datasets import get_dataset_config_names, load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.mlx_optimizers import HybridMuonAdamW
from candidates.run_mlx_trial import TrainConfig, clip_grads_tree, get_lr_scale
from harness.run_bpe_horizon import verify_bpe_causality

OUT_DIR = ROOT / "research" / "hf-benchmarks" / "babylm-strict-small"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = ROOT / "data" / "babylm_10m"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_blimp_pairs(pairs_per_task: int = 200) -> Dict[str, List[Tuple[str, str]]]:
    cache = DATA_DIR / f"blimp_67tasks_n{pairs_per_task}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    configs = sorted(get_dataset_config_names("nyu-mll/blimp"))
    out: Dict[str, List[Tuple[str, str]]] = {}
    for cfg in configs:
        ds = load_dataset("nyu-mll/blimp", cfg, split="train")
        n = min(pairs_per_task, len(ds))
        step = max(1, len(ds) // n)
        out[cfg] = [[ds[i * step]["sentence_good"], ds[i * step]["sentence_bad"]] for i in range(n)]
    cache.write_text(json.dumps(out) + "\n")
    print(f"[BLiMP] Cached {len(out)} subtasks ({sum(len(v) for v in out.values()):,} pairs)", flush=True)
    return out


def eval_hf_babylm_blimp(blimp: Dict[str, List[Tuple[str, str]]], model_id: str = "BabyLM-community/babylm-baseline-10m-gpt2") -> Dict[str, Any]:
    cache = OUT_DIR / "hf_babylm_10m_gpt2_blimp.json"
    if cache.exists():
        return json.loads(cache.read_text())

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
    model.eval()
    params = sum(p.numel() for p in model.parameters())

    def score_sentence(s: str) -> float:
        ids = tok.encode(s, add_special_tokens=False)
        if len(ids) < 2:
            return -1e9
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(x).logits.float()
            return -F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum").item()

    per_task = {}
    total_correct, total_pairs = 0, 0
    for task, pairs in blimp.items():
        c = 0
        for good, bad in pairs:
            if score_sentence(good) > score_sentence(bad):
                c += 1
        per_task[task] = round(c / len(pairs), 4)
        total_correct += c
        total_pairs += len(pairs)

    res = {
        "model_id": model_id,
        "params": int(params),
        "num_subtasks": len(per_task),
        "total_pairs": total_pairs,
        "macro_accuracy": round(float(np.mean(list(per_task.values()))), 4),
        "micro_accuracy": round(total_correct / total_pairs, 4),
        "per_task": per_task,
    }
    cache.write_text(json.dumps(res, indent=2) + "\n")
    print(f"[HF-BASELINE] {model_id} params={params:,} BLiMP macro_acc={res['macro_accuracy']*100:.2f}%", flush=True)
    return res


def prepare_babylm_10m(vocab_size: int = 8192) -> Dict[str, Any]:
    tok_path = DATA_DIR / f"babylm_bpe{vocab_size}.json"
    bin_path = DATA_DIR / f"babylm_train_bpe{vocab_size}.bin"
    man_path = DATA_DIR / f"babylm_bpe{vocab_size}_manifest.json"
    if man_path.exists() and tok_path.exists() and bin_path.exists():
        return json.loads(man_path.read_text())

    # Download official BabyLM-community Strict-Small 10M-word training split (strictly <= 10M words)
    ds = load_dataset("BabyLM-community/BabyLM-2026-Strict-Small", split="train")
    col = "text" if "text" in ds.column_names else ds.column_names[0]
    lines = [str(x) for x in ds[col] if x and str(x).strip()]
    full_text = "\n".join(lines)
    word_count = len(full_text.split())
    print(f"[BabyLM-10M] Loaded {len(lines):,} lines, {word_count:,} words, {len(full_text.encode('utf-8')):,} bytes", flush=True)

    t0 = time.perf_counter()
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[],
    )
    tok.train_from_iterator(lines, trainer=trainer)
    tok.save(str(tok_path))
    tok_s = time.perf_counter() - t0

    ids = np.array(tok.encode(full_text).ids, dtype=np.uint16)
    ids.tofile(bin_path)
    man = {
        "dataset": "BabyLM-community/BabyLM-2026-Strict-Small",
        "word_count": word_count,
        "tokenizer_path": str(tok_path),
        "tokenizer_sha256": hashlib.sha256(tok_path.read_bytes()).hexdigest(),
        "train_seconds": round(tok_s, 3),
        "vocab_size": tok.get_vocab_size(),
        "train_tokens": int(len(ids)),
    }
    man_path.write_text(json.dumps(man, indent=2) + "\n")
    return man


def eval_autoloom_blimp(model, tok: Tokenizer, blimp: Dict[str, List[Tuple[str, str]]]) -> Dict[str, Any]:
    def score(s: str) -> float:
        ids = tok.encode(s).ids
        if len(ids) < 2:
            return -1e9
        x = mx.array([ids[:-1]], dtype=mx.int32)
        y = mx.array([ids[1:]], dtype=mx.int32)
        lg = model(x).astype(mx.float32)
        mx.eval(lg)
        return -float(nn.losses.cross_entropy(lg, y, reduction="sum").item())

    per_task = {}
    total_c, total_n = 0, 0
    for task, pairs in blimp.items():
        c = 0
        for good, bad in pairs:
            if score(good) > score(bad):
                c += 1
        per_task[task] = round(c / len(pairs), 4)
        total_c += c
        total_n += len(pairs)
    return {
        "num_subtasks": len(per_task),
        "total_pairs": total_n,
        "macro_accuracy": round(float(np.mean(list(per_task.values()))), 4),
        "micro_accuracy": round(total_c / total_n, 4),
        "per_task": per_task,
    }


def train_autoloom_babylm(
    label: str,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    blimp: Dict[str, List[Tuple[str, str]]],
    target_acc: float,
) -> Dict[str, Any]:
    mx.random.seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    man = prepare_babylm_10m(vocab_size=model_cfg.vocab_size)
    tok = Tokenizer.from_file(man["tokenizer_path"])
    train_ids = np.fromfile(DATA_DIR / f"babylm_train_bpe{model_cfg.vocab_size}.bin", dtype=np.uint16)

    model = ByteLM(model_cfg)
    model.set_dtype(get_mx_dtype(model_cfg.dtype))
    mx.eval(model.parameters())
    params = count_params(model)

    def logits_fn(x_np: np.ndarray) -> np.ndarray:
        out = model(mx.array(x_np, dtype=mx.int32)).astype(mx.float32)
        mx.eval(out)
        return np.array(out)

    sample = np.array([train_ids[:256]], dtype=np.int32)
    guard_pre = verify_bpe_causality(logits_fn, sample, vocab_size=model_cfg.vocab_size)
    # Step-0 random-init guard (untrained V=8192 model must have NLL ~ ln(8192)=9.01 >= 7.0)
    x0 = mx.array(sample[:, :-1], dtype=mx.int32)
    y0 = mx.array(sample[:, 1:], dtype=mx.int32)
    init_nll = float(nn.losses.cross_entropy(model(x0).astype(mx.float32), y0, reduction="mean").item())
    guard_init = {"step0_nll_nats": round(init_nll, 4), "expected_uniform_nats": round(float(np.log(model_cfg.vocab_size)), 4), "passed": bool(init_nll >= 7.0)}
    assert guard_pre["passed"] and guard_init["passed"]
    print(f"[{label}] params={params:,} step0_nll={init_nll:.3f} causal_pre=True target_BLiMP={target_acc*100:.2f}%", flush=True)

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
    while elapsed < train_cfg.budget_seconds:
        frac = min(1.0, elapsed / train_cfg.budget_seconds)
        lr_s = mx.array(get_lr_scale(frac, train_cfg), dtype=mx.float32)
        mom = mx.array(0.85 + 0.10 * min(1.0, step / 250.0), dtype=mx.float32)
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
        if step % 500 == 0:
            mx.eval(l)
            print(f"[{label}] t={elapsed:6.1f}s step={step:5d} tok={toks:10,d} train_loss={float(l.item()):.3f}", flush=True)

    mx.eval(model.state, opt.state)
    guard_post = verify_bpe_causality(logits_fn, sample, vocab_size=model_cfg.vocab_size)
    blimp_res = eval_autoloom_blimp(model, tok, blimp)
    beat = bool(guard_post["passed"] and blimp_res["macro_accuracy"] > target_acc)
    res = {
        "label": label,
        "params": params,
        "train_seconds": round(elapsed, 2),
        "tokenizer_train_seconds": man["train_seconds"],
        "tokens_seen": toks,
        "epochs_over_10m_corpus": round(toks / man["train_tokens"], 2),
        "guards": {"init": guard_init, "causal_pre": guard_pre, "causal_post": guard_post},
        "blimp": blimp_res,
        "hf_target_macro_acc": target_acc,
        "beat_hf_babylm_10m_gpt2": beat,
        "margin_acc_pct": round((blimp_res["macro_accuracy"] - target_acc) * 100.0, 2),
    }
    (OUT_DIR / f"{label}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[{label}] DONE BLiMP={blimp_res['macro_accuracy']*100:.2f}% vs HF={target_acc*100:.2f}% | BEAT={beat}", flush=True)
    return res


def main():
    blimp = load_blimp_pairs(pairs_per_task=200)  # 67 subtasks x 200 = 13,400 minimal pairs
    hf_res = eval_hf_babylm_blimp(blimp)
    target_acc = hf_res["macro_accuracy"]

    runs = [
        (
            "autoloom_v3_std_6L384_babylm_1200s",
            ModelConfig(
                arch_type="standard", vocab_size=8192, d_model=384, n_layer=6, n_head=6, n_kv_head=6,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                value_residual=True, x0_residual=True, unet_skips=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=1200.0, batch_size=16,
                use_muon=True, lr_adam=4e-3, lr_muon=0.03, ns_steps=2,
                muon_mom_warmup_steps=250, weight_decay=0.05, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.25, min_lr_ratio=0.0,
                seq_curriculum=[[0.0, 128, 16], [0.03, 256, 16], [0.08, 512, 16]],
                use_compile=True, compile_split_opt=False,
            ),
        ),
        (
            "autoloom_v3_looped_d384_babylm_1200s",
            ModelConfig(
                arch_type="looped", vocab_size=8192, d_model=384, n_head=6, n_kv_head=6,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                conv_in_core=True, value_residual=True, x0_residual=True,
                n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
                loop_input_inject=True, loop_step_emb=True, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=1200.0, batch_size=16,
                use_muon=True, lr_adam=4e-3, lr_muon=0.03, ns_steps=2,
                muon_mom_warmup_steps=250, weight_decay=0.05, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.25, min_lr_ratio=0.0,
                seq_curriculum=[[0.0, 128, 16], [0.03, 256, 16], [0.08, 512, 16]],
                use_compile=True, compile_split_opt=True,
            ),
        ),
    ]

    summary = {"hf_baseline": hf_res, "autoloom_runs": {}}
    for label, mc, tc in runs:
        summary["autoloom_runs"][label] = train_autoloom_babylm(label, mc, tc, blimp, target_acc)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== BABYLM STRICT-SMALL (BLiMP) HF BENCHMARK COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
