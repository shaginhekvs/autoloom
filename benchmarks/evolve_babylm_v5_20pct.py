"""
AutoLoom v5 BabyLM Strict-Small 20%-Better Campaign:
Target: Beat `BabyLM-community/babylm-baseline-10m-gpt2` (98.43M params, 63.14% BLiMP) by >= 20%
relative accuracy (>= 75.77% BLiMP macro accuracy across all 67 subtasks, 13,400 minimal pairs)
strictly on `BabyLM-community/BabyLM-2026-Strict-Small` (10,000,000 words, zero external data).

AutoLoom v5 Innovations (100% strictly within the 10M-word BabyLM Strict-Small corpus):
  1. Train-only lossless Byte-Level BPE-16384 (whole-word syntax tokens, 16.33M tokens/epoch).
  2. Line-aligned sequence starts (every training window begins at a real sentence/line boundary).
  3. Residual dropout=0.10 + weight_decay=0.10 for multi-epoch (~5.7 epochs) syntactic generalization.
  4. WSD Quality Annealing: 70% full 10M-word corpus -> 30% clean-sentence annealing subset
     (>=6 words, punctuated sentences, 5.80M words strictly inside BabyLM-2026-Strict-Small).
  5. Born-Again Self-Distillation (Stage 3, if needed): distills frozen Stage 1 (Standard) + Stage 2
     (Looped) teachers (both trained from random init on BabyLM-10M) into a single standalone
     random-init Looped Student (17.90M params, 5.5x smaller than HF GPT-2).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.bench_babylm_strict_small import (
    DATA_DIR,
    OUT_DIR,
    eval_autoloom_blimp,
    eval_hf_babylm_blimp,
    load_blimp_pairs,
    prepare_babylm_10m,
)
from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.mlx_optimizers import HybridMuonAdamW
from candidates.run_mlx_trial import TrainConfig, clip_grads_tree, get_lr_scale
from harness.run_bpe_horizon import verify_bpe_causality

CKPT_DIR = OUT_DIR / "checkpoints_v5"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def prepare_aligned_babylm_v5(vocab_size: int = 16384) -> Tuple[Tokenizer, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prepares full 10M-word token stream + line-start indices + clean-sentence annealing stream."""
    man = prepare_babylm_10m(vocab_size=vocab_size)
    tok = Tokenizer.from_file(man["tokenizer_path"])

    full_bin = DATA_DIR / f"babylm_v5_full_bpe{vocab_size}.bin"
    full_starts_npy = DATA_DIR / f"babylm_v5_full_starts_bpe{vocab_size}.npy"
    clean_bin = DATA_DIR / f"babylm_v5_clean_bpe{vocab_size}.bin"
    clean_starts_npy = DATA_DIR / f"babylm_v5_clean_starts_bpe{vocab_size}.npy"

    if full_bin.exists() and full_starts_npy.exists() and clean_bin.exists() and clean_starts_npy.exists():
        return (
            tok,
            np.fromfile(full_bin, dtype=np.uint16),
            np.load(full_starts_npy),
            np.fromfile(clean_bin, dtype=np.uint16),
            np.load(clean_starts_npy),
        )

    ds = load_dataset("BabyLM-community/BabyLM-2026-Strict-Small", split="train")
    lines = [str(x).strip() for x in ds["text"] if x and str(x).strip()]
    clean_lines = [s for s in lines if len(s.split()) >= 6 and s[-1] in ".?!\"'" and not s.startswith("*")]

    def encode_with_starts(str_list: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        nl_id = tok.encode("\n").ids
        all_ids: List[int] = []
        starts: List[int] = []
        # Batch-encode in chunks of 20k lines for speed
        for i in range(0, len(str_list), 20_000):
            encs = tok.encode_batch(str_list[i : i + 20_000])
            for e in encs:
                if len(e.ids) == 0:
                    continue
                starts.append(len(all_ids))
                all_ids.extend(e.ids)
                all_ids.extend(nl_id)
        return np.array(all_ids, dtype=np.uint16), np.array(starts, dtype=np.int64)

    print("[BabyLM-v5] Encoding line-aligned full + clean annealing streams...", flush=True)
    full_ids, full_starts = encode_with_starts(lines)
    clean_ids, clean_starts = encode_with_starts(clean_lines)
    full_ids.tofile(full_bin)
    np.save(full_starts_npy, full_starts)
    clean_ids.tofile(clean_bin)
    np.save(clean_starts_npy, clean_starts)
    print(f"[BabyLM-v5] Full: {len(full_ids):,} toks ({len(full_starts):,} starts) | "
          f"Clean anneal: {len(clean_ids):,} toks ({len(clean_starts):,} starts)", flush=True)
    return tok, full_ids, full_starts, clean_ids, clean_starts


def train_babylm_v5(
    label: str,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    tok: Tokenizer,
    full_ids: np.ndarray,
    full_starts: np.ndarray,
    clean_ids: np.ndarray,
    clean_starts: np.ndarray,
    blimp_full: Dict[str, List[Tuple[str, str]]],
    target_acc: float,
    save_path: Path,
    teachers: List[ByteLM] | None = None,
    distill_alpha: float = 0.5,
    distill_temp: float = 2.0,
) -> Tuple[ByteLM, Dict[str, Any]]:
    mx.random.seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    blimp_probe = {k: v[:40] for k, v in blimp_full.items()}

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

    sample = np.array([full_ids[:256]], dtype=np.int32)
    guard_pre = verify_bpe_causality(logits_fn, sample, vocab_size=model_cfg.vocab_size)
    x0 = mx.array(sample[:, :-1], dtype=mx.int32)
    y0 = mx.array(sample[:, 1:], dtype=mx.int32)
    init_nll = float(nn.losses.cross_entropy(model(x0).astype(mx.float32), y0, reduction="mean").item())
    guard_init = {
        "step0_nll_nats": round(init_nll, 4),
        "expected_uniform_nats": round(float(np.log(model_cfg.vocab_size)), 4),
        "passed": bool(init_nll >= 7.5),
    }
    assert guard_pre["passed"] and guard_init["passed"]
    mode_str = f"DISTILL({len(teachers)} teachers)" if teachers else "PRETRAIN"
    print(f"[{label}] {mode_str} params={params:,} step0_nll={init_nll:.3f} causal_pre=True", flush=True)

    opt = HybridMuonAdamW(
        model.parameters(), use_muon=True, lr_adam=train_cfg.lr_adam, lr_muon=train_cfg.lr_muon,
        ns_steps=train_cfg.ns_steps, weight_decay=train_cfg.weight_decay,
    )
    mx.eval(opt.state)

    if teachers:
        for t in teachers:
            t.eval()
        inv_T = 1.0 / distill_temp
        T2 = distill_temp * distill_temp

        def loss_fn(m, x, y, t_log_probs, t_probs):
            lg = m(x).astype(mx.float32)
            ce = nn.losses.cross_entropy(lg, y, reduction="mean")
            s_log_probs = nn.log_softmax(lg * inv_T, axis=-1)
            kl = mx.mean(mx.sum(t_probs * (t_log_probs - s_log_probs), axis=-1)) * T2
            lse = mx.logsumexp(lg, axis=-1)
            return (1.0 - distill_alpha) * ce + distill_alpha * kl + train_cfg.z_loss_coef * mx.mean(lse * lse)

        lg_fn = nn.value_and_grad(model, loss_fn)

        def teacher_targets(x):
            acc_lg = teachers[0](x).astype(mx.float32)
            for t in teachers[1:]:
                acc_lg = acc_lg + t(x).astype(mx.float32)
            acc_lg = acc_lg * (1.0 / len(teachers))
            scaled = acc_lg * inv_T
            t_lp = nn.log_softmax(scaled, axis=-1)
            t_p = mx.exp(t_lp)
            return mx.stop_gradient(t_lp), mx.stop_gradient(t_p)

        def raw_fb(x, y, t_lp, t_p):
            l, g = lg_fn(model, x, y, t_lp, t_p)
            return l, clip_grads_tree(g, train_cfg.grad_clip)

        cfb = mx.compile(raw_fb, inputs=[model.state, mx.random.state], outputs=[model.state, mx.random.state])

        def step_fn(x, y, lr_s, mom):
            t_lp, t_p = teacher_targets(x)
            l, g = cfb(x, y, t_lp, t_p)
            model.update(opt.apply_gradients(model.parameters(), g, lr_s, muon_mom_override=mom))
            return l
    else:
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
            cfb = mx.compile(raw_fb, inputs=[model.state, mx.random.state], outputs=[model.state, mx.random.state])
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
            step_fn = mx.compile(
                raw_step,
                inputs=[model.state, opt.state, mx.random.state],
                outputs=[model.state, opt.state, mx.random.state],
            )

    sl, bs = 128, train_cfg.batch_size
    off = np.arange(sl + 1)[None, :]
    valid_full_starts = full_starts[full_starts < (len(full_ids) - sl - 1)]
    valid_clean_starts = clean_starts[clean_starts < (len(clean_ids) - sl - 1)]
    anneal_start_frac = 1.0 - train_cfg.cooldown_frac

    rng = np.random.default_rng(train_cfg.seed)
    elapsed, step, toks = 0.0, 0, 0
    probe_marks = [900.0, 1800.0, 2700.0, 3600.0, 4500.0, 5400.0]
    mi = 0
    curve = []
    model.train()
    while elapsed < train_cfg.budget_seconds:
        frac = min(1.0, elapsed / train_cfg.budget_seconds)
        lr_s = mx.array(get_lr_scale(frac, train_cfg), dtype=mx.float32)
        mom = mx.array(0.85 + 0.10 * min(1.0, step / 300.0), dtype=mx.float32)
        t0 = time.perf_counter()
        if frac >= anneal_start_frac:
            # Quality annealing on clean multi-word sentences strictly inside BabyLM-10M
            idx = rng.integers(0, len(valid_clean_starts), size=bs)
            b = clean_ids[valid_clean_starts[idx][:, None] + off]
        else:
            idx = rng.integers(0, len(valid_full_starts), size=bs)
            b = full_ids[valid_full_starts[idx][:, None] + off]
        l = step_fn(mx.array(b[:, :-1], dtype=mx.int32), mx.array(b[:, 1:], dtype=mx.int32), lr_s, mom)
        if step % 4 != 3:
            mx.async_eval(l, model.state, opt.state)
        else:
            mx.eval(l, model.state, opt.state)
        elapsed += time.perf_counter() - t0
        step += 1
        toks += bs * sl

        if mi < len(probe_marks) and elapsed >= probe_marks[mi]:
            mx.eval(model.state, opt.state)
            model.eval()
            ev = eval_autoloom_blimp(model, tok, blimp_probe)
            ep = toks / len(full_ids)
            curve.append({"t": round(elapsed, 1), "epochs": round(ep, 2), "blimp40": ev["macro_accuracy"]})
            print(f"[{label}] t={elapsed:6.1f}s step={step:5d} ep={ep:4.2f} tok/s={toks/elapsed:6.0f} "
                  f"BLiMP40={ev['macro_accuracy']*100:.2f}% (target 75.8%)", flush=True)
            model.train()
            while mi < len(probe_marks) and elapsed >= probe_marks[mi]:
                mi += 1

    mx.eval(model.state, opt.state)
    model.eval()
    model.save_weights(str(save_path))
    guard_post = verify_bpe_causality(logits_fn, sample, vocab_size=model_cfg.vocab_size)
    blimp_res = eval_autoloom_blimp(model, tok, blimp_full)
    acc = blimp_res["macro_accuracy"]
    rel_gain = (acc / target_acc - 1.0) * 100.0
    err_red = ((1.0 - target_acc) - (1.0 - acc)) / (1.0 - target_acc) * 100.0
    res = {
        "label": label,
        "params": params,
        "vocab_size": model_cfg.vocab_size,
        "dropout": model_cfg.dropout,
        "train_seconds": round(elapsed, 2),
        "tokens_seen": toks,
        "epochs": round(toks / len(full_ids), 2),
        "guards": {"init": guard_init, "causal_pre": guard_pre, "causal_post": guard_post},
        "blimp": blimp_res,
        "hf_target_macro_acc": target_acc,
        "rel_acc_gain_pct": round(rel_gain, 2),
        "rel_err_reduction_pct": round(err_red, 2),
        "beat_20pct_rel_acc": bool(guard_post["passed"] and acc >= target_acc * 1.20),
        "beat_20pct_err_red": bool(guard_post["passed"] and err_red >= 20.0),
        "curve": curve,
    }
    (OUT_DIR / f"{label}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[{label}] DONE BLiMP={acc*100:.2f}% (HF={target_acc*100:.2f}%, rel_gain={rel_gain:+.2f}%, "
          f"err_red={err_red:+.2f}%) | BEAT_20PCT_ACC={res['beat_20pct_rel_acc']}", flush=True)
    return model, res


def main():
    blimp = load_blimp_pairs(pairs_per_task=200)
    hf_res = eval_hf_babylm_blimp(blimp)
    target_acc = hf_res["macro_accuracy"]
    tok, full_ids, full_starts, clean_ids, clean_starts = prepare_aligned_babylm_v5(vocab_size=16384)

    summary = {"hf_baseline": hf_res, "v5_runs": {}}

    # Stage 1: Standard Hybrid 6L/384d (23.2M params, 4.2x smaller than HF GPT-2)
    mc_std = ModelConfig(
        arch_type="standard", vocab_size=16384, d_model=384, n_layer=6, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        value_residual=True, x0_residual=True, unet_skips=True, dropout=0.10, dtype="bfloat16",
    )
    tc_std = TrainConfig(
        seed=1337, budget_seconds=5400.0, batch_size=64,
        use_muon=True, lr_adam=3e-3, lr_muon=0.025, ns_steps=2,
        muon_mom_warmup_steps=300, weight_decay=0.10, grad_clip=1.0, z_loss_coef=1e-4,
        schedule="wsd_1sqrt", warmup_frac=0.02, cooldown_frac=0.30, min_lr_ratio=0.0,
        seq_curriculum=[[0.0, 128, 64]], use_compile=True, compile_split_opt=False,
    )
    m_std, r_std = train_babylm_v5(
        "v5_std_6L384_V16k_anneal_5400s", mc_std, tc_std,
        tok, full_ids, full_starts, clean_ids, clean_starts,
        blimp, target_acc, CKPT_DIR / "teacher_std.safetensors",
    )
    summary["v5_runs"]["v5_std_6L384_V16k_anneal_5400s"] = r_std

    # Stage 2: Looped Recurrent-Depth 1+1x4+1 / 384d (17.9M params, 5.5x smaller than HF GPT-2)
    mc_loop = ModelConfig(
        arch_type="looped", vocab_size=16384, d_model=384, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        conv_in_core=True, value_residual=True, x0_residual=True,
        n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
        loop_input_inject=True, loop_step_emb=True, dropout=0.10, dtype="bfloat16",
    )
    tc_loop = TrainConfig(
        seed=2026, budget_seconds=5400.0, batch_size=64,
        use_muon=True, lr_adam=3e-3, lr_muon=0.025, ns_steps=2,
        muon_mom_warmup_steps=300, weight_decay=0.10, grad_clip=1.0, z_loss_coef=1e-4,
        schedule="wsd_1sqrt", warmup_frac=0.02, cooldown_frac=0.30, min_lr_ratio=0.0,
        seq_curriculum=[[0.0, 128, 64]], use_compile=True, compile_split_opt=True,
    )
    m_loop, r_loop = train_babylm_v5(
        "v5_looped_d384_V16k_anneal_5400s", mc_loop, tc_loop,
        tok, full_ids, full_starts, clean_ids, clean_starts,
        blimp, target_acc, CKPT_DIR / "teacher_looped.safetensors",
    )
    summary["v5_runs"]["v5_looped_d384_V16k_anneal_5400s"] = r_loop

    # Stage 3: Born-Again Self-Distillation (if neither standalone teacher already beat +20% rel acc)
    best_so_far = max(r_std["blimp"]["macro_accuracy"], r_loop["blimp"]["macro_accuracy"])
    if best_so_far < target_acc * 1.20:
        print(f"\n[Stage 3] Best single teacher = {best_so_far*100:.2f}% (< 75.77%); launching Born-Again Self-Distillation!", flush=True)
        tc_distill = TrainConfig(
            seed=4242, budget_seconds=5400.0, batch_size=64,
            use_muon=True, lr_adam=3e-3, lr_muon=0.025, ns_steps=2,
            muon_mom_warmup_steps=300, weight_decay=0.10, grad_clip=1.0, z_loss_coef=1e-4,
            schedule="wsd_1sqrt", warmup_frac=0.02, cooldown_frac=0.30, min_lr_ratio=0.0,
            seq_curriculum=[[0.0, 128, 64]], use_compile=True, compile_split_opt=True,
        )
        _, r_dist = train_babylm_v5(
            "v5_distilled_looped_d384_V16k_5400s", mc_loop, tc_distill,
            tok, full_ids, full_starts, clean_ids, clean_starts,
            blimp, target_acc, CKPT_DIR / "student_distilled_looped.safetensors",
            teachers=[m_std, m_loop], distill_alpha=0.5, distill_temp=2.0,
        )
        summary["v5_runs"]["v5_distilled_looped_d384_V16k_5400s"] = r_dist

    (OUT_DIR / "summary_v5.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== BABYLM STRICT-SMALL V5 (20%-BETTER CAMPAIGN) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
