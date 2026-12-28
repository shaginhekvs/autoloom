"""
AutoLoom v5 BabyLM Strict-Small Screening:
Tests V=16384 (whole-word syntax tokens, ~13.5M tok/epoch) + residual dropout=0.10 +
seq_len=128/batch_size=64 + weight_decay=0.10, tracking BLiMP (50 pairs/task fast probe)
every 150s and full 13,400-pair BLiMP at the end.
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


def run_babylm_v5_trial(
    label: str,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    blimp_full: Dict[str, List[Tuple[str, str]]],
    target_acc: float,
    probe_marks: List[float],
    save_weights_path: Path | None = None,
) -> Dict[str, Any]:
    mx.random.seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    man = prepare_babylm_10m(vocab_size=model_cfg.vocab_size)
    tok = Tokenizer.from_file(man["tokenizer_path"])
    train_ids = np.fromfile(DATA_DIR / f"babylm_train_bpe{model_cfg.vocab_size}.bin", dtype=np.uint16)

    blimp_probe = {k: v[:40] for k, v in blimp_full.items()}  # 2,680 pairs (~4s eval)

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

    sample = np.array([train_ids[:256]], dtype=np.int32)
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
    print(f"[{label}] params={params:,} V={model_cfg.vocab_size} drop={model_cfg.dropout} "
          f"train_toks={len(train_ids):,} step0_nll={init_nll:.3f} causal_pre=True", flush=True)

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

    rng = np.random.default_rng(train_cfg.seed)
    elapsed, step, toks = 0.0, 0, 0
    offsets_cache = {}
    mi = 0
    curve = []
    model.train()
    while elapsed < train_cfg.budget_seconds:
        frac = min(1.0, elapsed / train_cfg.budget_seconds)
        lr_s = mx.array(get_lr_scale(frac, train_cfg), dtype=mx.float32)
        mom = mx.array(0.85 + 0.10 * min(1.0, step / 250.0), dtype=mx.float32)
        sl, bs = 128, train_cfg.batch_size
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

        if mi < len(probe_marks) and elapsed >= probe_marks[mi]:
            mx.eval(model.state, opt.state)
            model.eval()
            ev = eval_autoloom_blimp(model, tok, blimp_probe)
            ep = toks / len(train_ids)
            curve.append({"t": round(elapsed, 1), "epochs": round(ep, 2), "blimp40": ev["macro_accuracy"]})
            print(f"[{label}] t={elapsed:6.1f}s step={step:5d} ep={ep:4.2f} tok/s={toks/elapsed:6.0f} "
                  f"BLiMP40={ev['macro_accuracy']*100:.2f}% (target 75.8%)", flush=True)
            model.train()
            while mi < len(probe_marks) and elapsed >= probe_marks[mi]:
                mi += 1

    mx.eval(model.state, opt.state)
    model.eval()
    if save_weights_path is not None:
        save_weights_path.parent.mkdir(parents=True, exist_ok=True)
        model.save_weights(str(save_weights_path))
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
        "epochs": round(toks / len(train_ids), 2),
        "guards": {"init": guard_init, "causal_pre": guard_pre, "causal_post": guard_post},
        "blimp": blimp_res,
        "hf_target_macro_acc": target_acc,
        "rel_acc_gain_pct": round(rel_gain, 2),
        "rel_err_reduction_pct": round(err_red, 2),
        "beat_20pct_rel_acc": bool(guard_post["passed"] and acc >= target_acc * 1.20),
        "curve": curve,
    }
    (OUT_DIR / f"{label}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[{label}] DONE BLiMP={acc*100:.2f}% (HF={target_acc*100:.2f}%, rel_gain={rel_gain:+.2f}%, "
          f"err_red={err_red:+.2f}%) | BEAT_20PCT={res['beat_20pct_rel_acc']}", flush=True)
    return res


def main():
    blimp = load_blimp_pairs(pairs_per_task=200)
    hf_res = eval_hf_babylm_blimp(blimp)
    target_acc = hf_res["macro_accuracy"]

    runs = [
        (
            "v5_screen_std_6L384_V16k_drop01_600s",
            ModelConfig(
                arch_type="standard", vocab_size=16384, d_model=384, n_layer=6, n_head=6, n_kv_head=6,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                value_residual=True, x0_residual=True, unet_skips=True, dropout=0.10, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=600.0, batch_size=64,
                use_muon=True, lr_adam=3e-3, lr_muon=0.025, ns_steps=2,
                muon_mom_warmup_steps=200, weight_decay=0.10, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.30, min_lr_ratio=0.0,
                seq_curriculum=[[0.0, 128, 64]],
                use_compile=True, compile_split_opt=False,
            ),
        ),
        (
            "v5_screen_looped_d384_V16k_drop01_600s",
            ModelConfig(
                arch_type="looped", vocab_size=16384, d_model=384, n_head=6, n_kv_head=6,
                mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
                tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
                conv_in_core=True, value_residual=True, x0_residual=True,
                n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
                loop_input_inject=True, loop_step_emb=True, dropout=0.10, dtype="bfloat16",
            ),
            TrainConfig(
                seed=1337, budget_seconds=600.0, batch_size=64,
                use_muon=True, lr_adam=3e-3, lr_muon=0.025, ns_steps=2,
                muon_mom_warmup_steps=200, weight_decay=0.10, grad_clip=1.0, z_loss_coef=1e-4,
                schedule="wsd_1sqrt", warmup_frac=0.03, cooldown_frac=0.30, min_lr_ratio=0.0,
                seq_curriculum=[[0.0, 128, 64]],
                use_compile=True, compile_split_opt=True,
            ),
        ),
    ]

    for label, mc, tc in runs:
        run_babylm_v5_trial(label, mc, tc, blimp, target_acc, probe_marks=[150.0, 300.0, 450.0, 600.0])


if __name__ == "__main__":
    main()
