"""
Standardized, anti-cheat-enforced MLX Trial Runner.
Measures exact wall-clock training time (including mx.compile JIT overhead and data loading),
verifies random-init and causality guards, logs frequent val_bpb checkpoints to measure
time-to-target speedup vs both Baseline A (tinytransformer) and Baseline B (clean GPT-2).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, asdict, field
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_map

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.mlx_optimizers import HybridMuonAdamW
from evaluator.eval_frozen import (
    CONFIRM_NUM_WINDOWS,
    DEFAULT_EVAL_SEQ_LEN,
    DEV_NUM_WINDOWS,
    evaluate_logits_fn,
    load_verified_split,
    verify_causality,
    verify_random_init_bpb,
)


@dataclass
class TrainConfig:
    seed: int = 1337
    budget_seconds: float = 60.0
    batch_size: int = 32
    grad_accum: int = 1
    use_muon: bool = True
    use_ademamix: bool = False
    lr_adam: float = 3e-3
    lr_muon: float = 0.03
    beta1: float = 0.9
    beta2: float = 0.95
    muon_momentum: float = 0.95
    muon_mom_warmup_steps: int = 0   # if > 0, linearly ramp Muon momentum 0.85 -> muon_momentum
    ns_steps: int = 5
    weight_decay: float = 0.02
    grad_clip: float = 1.0
    z_loss_coef: float = 1e-4
    schedule: str = "wsd"           # "wsd" | "wsd_1sqrt" | "cosine"
    warmup_frac: float = 0.04
    cooldown_frac: float = 0.25
    min_lr_ratio: float = 0.05
    swa_cooldown: bool = False      # average model weights every 8 steps during final cooldown phase
    swa_every: int = 8
    swa_start_frac: float = 0.95    # tail-only SWA (last 5% of budget) avoids early-cooldown bias
    mtp_weight: float = 0.0         # auxiliary next-2-byte MTP loss weight (training only)
    # Sequence length curriculum: list of (start_frac, seq_len, batch_size)
    seq_curriculum: List[List[Any]] = field(default_factory=lambda: [[0.0, 512, 32]])
    # Loop depth curriculum for looped architectures: list of (start_frac, active_loops)
    loop_curriculum: List[List[Any]] = field(default_factory=list)
    use_compile: bool = True
    compile_split_opt: bool = False  # compile fwd+bwd separately from optimizer (fixes looped+Muon slowdown!)
    async_pipeline: bool = False     # overlap Metal GPU execution across steps (syncs before every checkpoint & end)
    # Evaluation checkpoints (in training seconds)
    eval_marks: List[float] = field(
        default_factory=lambda: [3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 25.0, 35.0, 45.0, 60.0]
    )

    def to_dict(self):
        return asdict(self)


def get_lr_scale(frac: float, cfg: TrainConfig) -> float:
    frac = max(0.0, min(1.0, frac))
    if cfg.warmup_frac > 0 and frac < cfg.warmup_frac:
        return max(0.01, frac / cfg.warmup_frac)
    if cfg.schedule == "cosine":
        p = (frac - cfg.warmup_frac) / max(1e-6, 1.0 - cfg.warmup_frac)
        return cfg.min_lr_ratio + 0.5 * (1.0 - cfg.min_lr_ratio) * (1.0 + math.cos(math.pi * p))
    else:
        # WSD: Warmup - Stable - Cooldown (linear or 1-sqrt)
        cool_start = 1.0 - cfg.cooldown_frac
        if frac < cool_start:
            return 1.0
        p = (frac - cool_start) / max(1e-6, cfg.cooldown_frac)
        if cfg.schedule == "wsd_1sqrt":
            decay = 1.0 - math.sqrt(min(1.0, max(0.0, p)))
            return max(cfg.min_lr_ratio, cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * decay)
        return max(cfg.min_lr_ratio, 1.0 - p * (1.0 - cfg.min_lr_ratio))


def clip_grads_tree(grads, max_norm: float):
    if max_norm <= 0:
        return grads
    flat = tree_flatten(grads)
    sq_sum = mx.array(0.0, dtype=mx.float32)
    for _, g in flat:
        sq_sum = sq_sum + mx.sum(g.astype(mx.float32) * g.astype(mx.float32))
    norm = mx.sqrt(sq_sum) + 1e-6
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), max_norm / norm)
    return tree_map(lambda g: (g * scale.astype(g.dtype)), grads)


def compute_crossing_time(curve: List[Dict[str, Any]], target_bpb: Optional[float]) -> Tuple[Optional[float], Optional[float], Optional[int]]:
    """
    Return (conservative_checkpoint_s, interpolated_s, tokens_at_crossing)
    for the first point where val_bpb <= target_bpb.
    """
    if target_bpb is None:
        return None, None, None
    for i, pt in enumerate(curve):
        if pt["val_bpb"] <= target_bpb:
            t_cons = float(pt["train_seconds"])
            tok_cons = int(pt["tokens_seen"])
            if i == 0:
                return t_cons, t_cons, tok_cons
            prev = curve[i - 1]
            b0, b1 = prev["val_bpb"], pt["val_bpb"]
            t0, t1 = prev["train_seconds"], pt["train_seconds"]
            if b0 > b1:
                alpha = (b0 - target_bpb) / (b0 - b1)
                t_interp = float(t0 + alpha * (t1 - t0))
            else:
                t_interp = t_cons
            return t_cons, round(t_interp, 3), tok_cons
    return None, None, None


def run_trial(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    target_bpb_gpt2: Optional[float] = None,
    target_bpb_tinytrans: Optional[float] = None,
    baseline_gpt2_time: float = 180.0,
    baseline_tinytrans_time: float = 180.0,
    confirm_sealed_test: bool = False,
    label: str = "trial",
) -> Dict[str, Any]:
    mx.random.seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)

    train_data = load_verified_split("train")
    eval_seq_len = DEFAULT_EVAL_SEQ_LEN

    model = ByteLM(model_cfg)
    target_dtype = get_mx_dtype(model_cfg.dtype)
    if target_dtype != mx.float32:
        model.set_dtype(target_dtype)
    mx.eval(model.parameters())
    params = count_params(model)

    def logits_fn(x_np: np.ndarray) -> np.ndarray:
        x_mx = mx.array(x_np, dtype=mx.int32)
        logits = model(x_mx).astype(mx.float32)
        mx.eval(logits)
        return np.array(logits)

    # Anti-cheat guards BEFORE training
    init_eval = evaluate_logits_fn(logits_fn, split="val", seq_len=eval_seq_len, num_windows=DEV_NUM_WINDOWS)
    guard_init = verify_random_init_bpb(init_eval["bpb"])
    guard_causal = verify_causality(logits_fn, seq_len=eval_seq_len, tol=1e-3)
    print(f"[{label}] arch={model_cfg.arch_type} params={params:,} step0_bpb={init_eval['bpb']:.4f} "
          f"init_ok={guard_init['passed']} causal_ok={guard_causal['passed']}", flush=True)

    if not (guard_init["passed"] and guard_causal["passed"]):
        return {
            "label": label,
            "feasible": False,
            "error": "Anti-cheat guard failed",
            "guards": {"random_init": guard_init, "causality": guard_causal},
            "params": params,
            "model_config": model_cfg.to_dict(),
            "train_config": train_cfg.to_dict(),
        }

    opt = HybridMuonAdamW(
        model.parameters(),
        use_muon=train_cfg.use_muon,
        use_ademamix=train_cfg.use_ademamix,
        lr_adam=train_cfg.lr_adam,
        lr_muon=train_cfg.lr_muon,
        beta1=train_cfg.beta1,
        beta2=train_cfg.beta2,
        muon_momentum=train_cfg.muon_momentum,
        ns_steps=train_cfg.ns_steps,
        weight_decay=train_cfg.weight_decay,
    )
    mx.eval(opt.state)

    # Build compiled step factory keyed by active_loops (so loop curriculum compiles cleanly)
    step_cache: Dict[Optional[int], Any] = {}

    def get_step_fn(active_loops: Optional[int]):
        if active_loops in step_cache:
            return step_cache[active_loops]

        def loss_fn(model_obj, x, y):
            if train_cfg.mtp_weight > 0.0 and model_cfg.mtp_head:
                logits, mtp_logits = model_obj.forward_with_mtp(x, active_loops=active_loops)
                logits = logits.astype(mx.float32)
                mtp_logits = mtp_logits.astype(mx.float32)
                ce = nn.losses.cross_entropy(logits, y, reduction="mean")
                # Predict y[:, 1:] from position t (next-2-byte causal target!)
                ce_mtp = nn.losses.cross_entropy(mtp_logits[:, :-1, :], y[:, 1:], reduction="mean")
                ce = ce + train_cfg.mtp_weight * ce_mtp
            else:
                logits = model_obj(x, active_loops=active_loops).astype(mx.float32)
                ce = nn.losses.cross_entropy(logits, y, reduction="mean")
            if train_cfg.z_loss_coef > 0.0:
                lse = mx.logsumexp(logits, axis=-1)
                ce = ce + train_cfg.z_loss_coef * mx.mean(lse * lse)
            return ce

        loss_and_grad = nn.value_and_grad(model, loss_fn)

        def raw_step(x, y, lr_scale, muon_mom):
            loss, grads = loss_and_grad(model, x, y)
            if train_cfg.grad_clip > 0.0:
                grads = clip_grads_tree(grads, train_cfg.grad_clip)
            new_params = opt.apply_gradients(model.parameters(), grads, lr_scale, muon_mom_override=muon_mom)
            model.update(new_params)
            return loss

        if train_cfg.use_compile:
            if train_cfg.compile_split_opt:
                def raw_fwd_bwd(x, y):
                    loss, grads = loss_and_grad(model, x, y)
                    if train_cfg.grad_clip > 0.0:
                        grads = clip_grads_tree(grads, train_cfg.grad_clip)
                    return loss, grads

                compiled_fb = mx.compile(raw_fwd_bwd, inputs=[model.state], outputs=[model.state])

                def split_step(x, y, lr_scale, muon_mom):
                    loss, grads = compiled_fb(x, y)
                    new_params = opt.apply_gradients(model.parameters(), grads, lr_scale, muon_mom_override=muon_mom)
                    model.update(new_params)
                    return loss

                compiled = split_step
            else:
                compiled = mx.compile(raw_step, inputs=[model.state, opt.state], outputs=[model.state, opt.state])
        else:
            compiled = raw_step
        step_cache[active_loops] = compiled
        return compiled

    rng = np.random.default_rng(train_cfg.seed)
    eval_marks = sorted([m for m in train_cfg.eval_marks if m <= train_cfg.budget_seconds])
    if not eval_marks or eval_marks[-1] < train_cfg.budget_seconds:
        eval_marks.append(train_cfg.budget_seconds)
    next_mark_idx = 0

    curve = [{"train_seconds": 0.0, "step": 0, "tokens_seen": 0, "val_bpb": init_eval["bpb"]}]
    train_elapsed = 0.0
    step = 0
    tokens_seen = 0
    nan_detected = False

    def current_seq_bs(frac: float) -> Tuple[int, int]:
        seq_l, bs = eval_seq_len, train_cfg.batch_size
        for s_frac, sl, bsz in train_cfg.seq_curriculum:
            if frac >= s_frac:
                seq_l, bs = int(sl), int(bsz)
        return seq_l, bs

    def current_loops(frac: float) -> Optional[int]:
        if model_cfg.arch_type != "looped" or not train_cfg.loop_curriculum:
            return model_cfg.n_loops if model_cfg.arch_type == "looped" else None
        al = model_cfg.n_loops
        for s_frac, nl in train_cfg.loop_curriculum:
            if frac >= s_frac:
                al = int(nl)
        return al

    offsets_cache: Dict[int, np.ndarray] = {}
    swa_accum = None
    swa_count = 0
    cool_start = train_cfg.swa_start_frac

    while train_elapsed < train_cfg.budget_seconds:
        frac = min(1.0, train_elapsed / train_cfg.budget_seconds)
        lr_scale = mx.array(get_lr_scale(frac, train_cfg), dtype=mx.float32)
        if train_cfg.muon_mom_warmup_steps > 0:
            mf = min(1.0, step / float(train_cfg.muon_mom_warmup_steps))
            mom_val = 0.85 + (train_cfg.muon_momentum - 0.85) * mf
        else:
            mom_val = train_cfg.muon_momentum
        muon_mom = mx.array(mom_val, dtype=mx.float32)
        seq_l, bs = current_seq_bs(frac)
        al = current_loops(frac)
        step_fn = get_step_fn(al)

        if seq_l not in offsets_cache:
            offsets_cache[seq_l] = np.arange(seq_l + 1)[None, :]
        offsets = offsets_cache[seq_l]
        max_start = len(train_data) - seq_l - 1

        t0 = time.perf_counter()
        starts = rng.integers(0, max_start, size=bs)[:, None]
        batch_np = train_data[starts + offsets]
        x = mx.array(batch_np[:, :-1], dtype=mx.int32)
        y = mx.array(batch_np[:, 1:], dtype=mx.int32)

        loss = step_fn(x, y, lr_scale, muon_mom)
        if train_cfg.async_pipeline and (step % 4 != 3):
            mx.async_eval(loss, model.state, opt.state)
        else:
            mx.eval(loss, model.state, opt.state)

        # Cooldown SWA (included inside wall-clock time!)
        if train_cfg.swa_cooldown and frac >= cool_start and (step % train_cfg.swa_every == 0):
            if swa_accum is None:
                swa_accum = tree_map(lambda p: p.astype(mx.float32), model.parameters())
                swa_count = 1
            else:
                swa_accum = tree_map(lambda a, p: a + p.astype(mx.float32), swa_accum, model.parameters())
                swa_count += 1
            mx.eval(swa_accum)

        dt = time.perf_counter() - t0
        train_elapsed += dt
        step += 1
        tokens_seen += bs * seq_l

        if step % 20 == 0:
            mx.eval(loss)
            lv = float(loss.item())
            if not math.isfinite(lv) or lv > 20.0:
                nan_detected = True
                print(f"[{label}] ABORT: non-finite/diverged loss={lv} at step={step}", flush=True)
                break

        if next_mark_idx < len(eval_marks) and train_elapsed >= eval_marks[next_mark_idx]:
            if train_cfg.async_pipeline:
                ts0 = time.perf_counter()
                mx.eval(model.state, opt.state)
                train_elapsed += time.perf_counter() - ts0
            ev = evaluate_logits_fn(logits_fn, split="val", seq_len=eval_seq_len, num_windows=DEV_NUM_WINDOWS)
            curve.append({
                "train_seconds": round(train_elapsed, 3),
                "step": step,
                "tokens_seen": tokens_seen,
                "seq_len": seq_l,
                "active_loops": al,
                "val_bpb": ev["bpb"],
                "val_bpb_ci95": ev["bpb_ci95"],
            })
            print(f"[{label}] t={train_elapsed:6.1f}s step={step:5d} sl={seq_l} L={al} "
                  f"tok={tokens_seen:9,d} val_bpb={ev['bpb']:.4f} tok/s={tokens_seen/train_elapsed:,.0f}",
                  flush=True)
            while next_mark_idx < len(eval_marks) and train_elapsed >= eval_marks[next_mark_idx]:
                next_mark_idx += 1

    # Ensure full GPU sync before stopping timer if async pipelining was enabled
    if train_cfg.async_pipeline:
        ts_end = time.perf_counter()
        mx.eval(model.state, opt.state)
        train_elapsed += time.perf_counter() - ts_end

    # Apply Cooldown SWA averaged weights if enabled and collected
    if train_cfg.swa_cooldown and swa_accum is not None and swa_count > 1 and not nan_detected:
        inv_n = 1.0 / float(swa_count)
        avg_params = tree_map(lambda a, p: (a * inv_n).astype(p.dtype), swa_accum, model.parameters())
        model.update(avg_params)
        mx.eval(model.parameters())

    # Final evaluation
    final_num_windows = CONFIRM_NUM_WINDOWS if confirm_sealed_test else DEV_NUM_WINDOWS
    final_val = evaluate_logits_fn(logits_fn, split="val", seq_len=eval_seq_len, num_windows=final_num_windows)
    # Re-verify causality on the trained weights too!
    guard_causal_post = verify_causality(logits_fn, seq_len=eval_seq_len, tol=1e-3)

    sealed_test = None
    if confirm_sealed_test and not nan_detected and guard_causal_post["passed"]:
        sealed_test = evaluate_logits_fn(
            logits_fn,
            split="test",
            seq_len=eval_seq_len,
            num_windows=CONFIRM_NUM_WINDOWS,
            allow_sealed_test=True,
        )

    t_gpt2_cons, t_gpt2_interp, tok_gpt2 = compute_crossing_time(curve, target_bpb_gpt2)
    t_tiny_cons, t_tiny_interp, tok_tiny = compute_crossing_time(curve, target_bpb_tinytrans)

    speedup_gpt2_cons = round(baseline_gpt2_time / t_gpt2_cons, 2) if t_gpt2_cons else None
    speedup_gpt2_interp = round(baseline_gpt2_time / t_gpt2_interp, 2) if t_gpt2_interp else None
    speedup_tiny_cons = round(baseline_tinytrans_time / t_tiny_cons, 2) if t_tiny_cons else None

    result = {
        "label": label,
        "feasible": (not nan_detected) and guard_init["passed"] and guard_causal["passed"] and guard_causal_post["passed"] and final_val["finite"],
        "nan_detected": nan_detected,
        "backend": f"mlx-{mx.__version__}-{mx.default_device()}",
        "params": params,
        "train_seconds": round(train_elapsed, 3),
        "steps": step,
        "tokens_seen": tokens_seen,
        "tokens_per_sec": round(tokens_seen / max(train_elapsed, 1e-6), 1),
        "guards": {
            "random_init": guard_init,
            "causality_pre": guard_causal,
            "causality_post": guard_causal_post,
        },
        "final_val_bpb": final_val["bpb"],
        "final_val_bpb_ci95": final_val["bpb_ci95"],
        "final_val_ppl": final_val["perplexity"],
        "sealed_test_eval": sealed_test,
        "target_bpb_gpt2": target_bpb_gpt2,
        "time_to_gpt2_bpb_s": t_gpt2_cons,
        "time_to_gpt2_bpb_interp_s": t_gpt2_interp,
        "tokens_to_gpt2_bpb": tok_gpt2,
        "speedup_vs_gpt2": speedup_gpt2_cons,
        "speedup_vs_gpt2_interp": speedup_gpt2_interp,
        "target_bpb_tinytrans": target_bpb_tinytrans,
        "time_to_tinytrans_bpb_s": t_tiny_cons,
        "speedup_vs_tinytrans": speedup_tiny_cons,
        "evaluator_sha256": final_val["evaluator_sha256"],
        "model_config": model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "curve": curve,
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--confirm-sealed-test", action="store_true")
    args = parser.parse_args()

    cfg_raw = json.loads(Path(args.config).read_text())
    m_cfg = ModelConfig(**cfg_raw["model_config"])
    t_cfg = TrainConfig(**cfg_raw["train_config"])
    res = run_trial(
        model_cfg=m_cfg,
        train_cfg=t_cfg,
        target_bpb_gpt2=cfg_raw.get("target_bpb_gpt2"),
        target_bpb_tinytrans=cfg_raw.get("target_bpb_tinytrans"),
        baseline_gpt2_time=cfg_raw.get("baseline_gpt2_time", 180.0),
        baseline_tinytrans_time=cfg_raw.get("baseline_tinytrans_time", 180.0),
        confirm_sealed_test=args.confirm_sealed_test,
        label=cfg_raw.get("label", "trial"),
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    bpb_s = f"{res['final_val_bpb']:.4f}" if res.get("final_val_bpb") is not None else "None"
    print(f"[{res['label']}] FINAL feasible={res.get('feasible')} val_bpb={bpb_s} "
          f"speedup_vs_gpt2={res.get('speedup_vs_gpt2')}x (interp={res.get('speedup_vs_gpt2_interp')}x) "
          f"speedup_vs_tinytrans={res.get('speedup_vs_tinytrans')}x", flush=True)


if __name__ == "__main__":
    main()
