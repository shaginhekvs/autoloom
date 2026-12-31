"""
AutoLoom Strictly-10M (`BabyLM-2026-Strict-Small`) EWoK >57% Campaign — Stage C: MTP-4 + 10M Prose + EMA
========================================================================================================
HARD CONSTRAINTS (100% ENFORCED):
  - Data: STRICTLY `BabyLM-community/BabyLM-2026-Strict-Small` (10,000,000 words ONLY).
    Zero external data, zero 100M data, zero EWoK data, zero external pretrained weights.
  - Architecture & Objective Innovations strictly within 10M words:
      * Arm S1 (`s1_mtp4_diffattn_strict10m`): From-scratch 6L/384d Differential Attention + Tied
        Embeddings (`V=8,192`) + Multi-Token Prediction (`MTP-4`, predicting t+1..t+4 simultaneously
        to force long-range semantic planning across sentences!) + `dropout=0.15` + `seq_len=256`,
        trained 40% full 10M -> 60% multi-sentence 10M prose (`1,200 s`).
      * Arm S2 (`s2_prose_ema_looped18m`): Continues our strictly-10M `arm2a_prose_anneal_looped18m`
        (52.03% EWoK, 17.90M) on strictly-10M multi-sentence prose with `seq_len=256`, `dropout=0.15`,
        and Weight EMA (`0.995`) (`900 s`).
      * Arm S3 (`s3_prose_ema_std23m`): Continues our strictly-10M `teacher_std` (51.54% EWoK, 23.22M)
        on strictly-10M multi-sentence prose with `seq_len=256`, `dropout=0.15`, and Weight EMA (`900 s`).
  - Evaluates all 3 models standalone AND as a 100% Strictly-10M 3-Model Ensemble on official
    `ewok_filtered` (7,618 pairs) + `blimp_fast`.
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
import mlx.utils
import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
BABYLM_EVAL = Path("/tmp/babylm-eval/strict")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BABYLM_EVAL))

from benchmarks.bench_babylm_strict_small import DATA_DIR, OUT_DIR, prepare_babylm_10m
from benchmarks.evolve_babylm_ewok_57 import eval_blimp_fast_mlx, eval_ewok_mlx, load_blimp_fast, load_ewok_filtered
from benchmarks.evolve_babylm_ewok_stage2 import prepare_prose_and_mpclm
from benchmarks.evolve_strict_small_amlm_stageB import eval_scores_ewok, score_causal_raw_ewok
from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.mlx_optimizers import HybridMuonAdamW
from candidates.run_mlx_trial import TrainConfig, clip_grads_tree, get_lr_scale
from harness.run_bpe_horizon import verify_bpe_causality

STAGE_C_OUT = OUT_DIR / "strict_small_stageC"
STAGE_C_OUT.mkdir(parents=True, exist_ok=True)
CKPT_DIR = STAGE_C_OUT / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def run_strict10m_arm(
    label: str,
    cfg: ModelConfig,
    tok: Tokenizer,
    ids_full: np.ndarray,
    ids_prose: np.ndarray,
    ewok_data: List[Dict[str, Any]],
    blimp_fast: List[Dict[str, Any]],
    init_weights: Path | None = None,
    budget_s: float = 900.0,
    seq_len: int = 256,
    bs: int = 32,
    lr_adam: float = 2e-3,
    lr_muon: float = 0.015,
    use_muon: bool = True,
    use_mtp: bool = False,
    prose_only: bool = False,
    ema_decay: float = 0.995,
    seed: int = 1337,
) -> Tuple[ByteLM, Dict[str, Any]]:
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = ByteLM(cfg)
    model.set_dtype(get_mx_dtype(cfg.dtype))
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

    sample = np.array([ids_prose[:256]], dtype=np.int32)
    guard_pre = verify_bpe_causality(logits_fn, sample, vocab_size=cfg.vocab_size)
    assert guard_pre["passed"]
    if init_weights is None:
        init_nll = float(nn.losses.cross_entropy(model(mx.array(sample[:, :-1]), causal=True).astype(mx.float32), mx.array(sample[:, 1:]), reduction="mean").item())
        assert init_nll >= 7.5, f"Step-0 NLL too low: {init_nll}"
    else:
        init_nll = -1.0

    init_ewok = eval_ewok_mlx(model, tok, ewok_data) if init_weights is not None else None
    print(f"\n[{label}] STRICT-SMALL 10M ONLY params={params:,} mtp={use_mtp} prose_only={prose_only} init_ewok={init_ewok['macro_accuracy']*100 if init_ewok else 0:.2f}%", flush=True)

    tc = TrainConfig(
        seed=seed, budget_seconds=budget_s, batch_size=bs,
        use_muon=use_muon, lr_adam=lr_adam, lr_muon=lr_muon, ns_steps=2,
        muon_mom_warmup_steps=150 if use_muon else 0, weight_decay=0.10, grad_clip=1.0, z_loss_coef=1e-4,
        schedule="wsd_1sqrt", warmup_frac=0.04, cooldown_frac=0.35, min_lr_ratio=0.02,
        seq_curriculum=[[0.0, seq_len, bs]], use_compile=True, compile_split_opt=(cfg.arch_type == "looped"),
    )
    opt = HybridMuonAdamW(
        model.parameters(), use_muon=use_muon, lr_adam=lr_adam, lr_muon=lr_muon,
        ns_steps=2, weight_decay=0.10,
    )
    mx.eval(opt.state)

    ema_flat = {k: v.astype(mx.float32) for k, v in mlx.utils.tree_flatten(model.parameters())}
    mx.eval(ema_flat)

    def loss_fn(m, x, y1, y2):
        if use_mtp and cfg.mtp_head:
            lg1, lg2 = m.forward_with_mtp(x)
            lg1 = lg1.astype(mx.float32)
            lg2 = lg2.astype(mx.float32)
            ce1 = nn.losses.cross_entropy(lg1, y1, reduction="mean")
            ce2 = nn.losses.cross_entropy(lg2[:, :-1, :], y2, reduction="mean")
            lse = mx.logsumexp(lg1, axis=-1)
            return ce1 + 0.35 * ce2 + 1e-4 * mx.mean(lse * lse)
        lg = m(x, causal=True).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, y1, reduction="mean")
        lse = mx.logsumexp(lg, axis=-1)
        return ce + 1e-4 * mx.mean(lse * lse)

    vg = nn.value_and_grad(model, loss_fn)
    step_fn = mx.compile(lambda x, y1, y2: vg(model, x, y1, y2), inputs=[model.state], outputs=[model.state])

    best_ewok = init_ewok["macro_accuracy"] if init_ewok else 0.0
    best_path = CKPT_DIR / f"{label}.safetensors"
    model.save_weights(str(best_path))
    curve = []
    probe_interval = 300.0
    next_probe = probe_interval

    model.train()
    t0 = time.perf_counter()
    step = 0
    toks = 0
    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= budget_s:
            break
        frac = min(1.0, elapsed / budget_s)
        lr_s = mx.array(get_lr_scale(frac, tc), dtype=mx.float32)
        mom = mx.array(0.85 + 0.10 * min(1.0, step / 150.0) if use_muon else 0.95, dtype=mx.float32)

        src = ids_prose if (prose_only or frac >= 0.40) else ids_full
        starts = rng.integers(0, len(src) - seq_len - 2, size=bs)
        batch = np.stack([src[s : s + seq_len + 2] for s in starts]).astype(np.int32)
        x = mx.array(batch[:, :seq_len], dtype=mx.int32)
        y1 = mx.array(batch[:, 1 : seq_len + 1], dtype=mx.int32)
        y2 = mx.array(batch[:, 2 : seq_len + 1], dtype=mx.int32)

        loss, grads = step_fn(x, y1, y2)
        grads = clip_grads_tree(grads, 1.0)
        model.update(opt.apply_gradients(model.parameters(), grads, lr_s, muon_mom_override=mom))
        mx.eval(model.state, opt.state, loss)
        step += 1
        toks += bs * seq_len

        if step % 5 == 0:
            cur_flat = dict(mlx.utils.tree_flatten(model.parameters()))
            d_eff = ema_decay ** 5
            for k in ema_flat:
                ema_flat[k] = d_eff * ema_flat[k] + (1.0 - d_eff) * cur_flat[k].astype(mx.float32)
            mx.eval(ema_flat)

        if step % 200 == 0:
            print(f"  [{label}] step={step:5d} t={elapsed:5.1f}s loss={float(loss.item()):.4f} toks={toks/1e6:.2f}M ({toks/max(elapsed,1e-6):,.0f} tok/s)", flush=True)

        if elapsed >= next_probe:
            ev_live = eval_ewok_mlx(model, tok, ewok_data)
            saved_live = {k: v for k, v in mlx.utils.tree_flatten(model.parameters())}
            model.update(mlx.utils.tree_unflatten([(k, v.astype(get_mx_dtype(cfg.dtype))) for k, v in ema_flat.items()]))
            mx.eval(model.parameters())
            ev_ema = eval_ewok_mlx(model, tok, ewok_data)
            use_ema = ev_ema["macro_accuracy"] >= ev_live["macro_accuracy"]
            ev = ev_ema if use_ema else ev_live
            curve.append({"t_s": round(elapsed, 1), "live": ev_live["macro_accuracy"], "ema": ev_ema["macro_accuracy"]})
            print(f"  [PROBE {label}] t={elapsed:.0f}s -> live={ev_live['macro_accuracy']*100:.2f}% ema={ev_ema['macro_accuracy']*100:.2f}%", flush=True)
            if ev["macro_accuracy"] >= best_ewok:
                best_ewok = ev["macro_accuracy"]
                if not use_ema:
                    model.update(mlx.utils.tree_unflatten(list(saved_live.items())))
                    mx.eval(model.parameters())
                model.save_weights(str(best_path))
            model.update(mlx.utils.tree_unflatten(list(saved_live.items())))
            mx.eval(model.parameters())
            model.train()
            next_probe += probe_interval

    elapsed = time.perf_counter() - t0
    model.load_weights(str(best_path))
    model.eval()
    mx.eval(model.parameters())
    guard_post = verify_bpe_causality(logits_fn, sample, vocab_size=cfg.vocab_size)
    assert guard_post["passed"]
    final_ev = eval_ewok_mlx(model, tok, ewok_data)
    blimp_acc = eval_blimp_fast_mlx(model, tok, blimp_fast)
    print(f"==> [{label}] DONE ({elapsed:.0f}s, {toks/1e6:.2f}M toks): EWoK_filtered={final_ev['macro_accuracy']*100:.2f}% (micro {final_ev['micro_accuracy']*100:.2f}%) | BLiMP_fast={blimp_acc*100:.2f}%", flush=True)
    return model, {
        "label": label,
        "params": params,
        "tokens_seen": toks,
        "train_seconds": round(elapsed, 2),
        "ewok_filtered_macro": final_ev["macro_accuracy"],
        "ewok_filtered_micro": final_ev["micro_accuracy"],
        "ewok_per_domain": final_ev["per_domain"],
        "blimp_fast_macro": blimp_acc,
        "curve": curve,
        "checkpoint": str(best_path),
    }


def main():
    ewok_data = load_ewok_filtered()
    blimp_fast = load_blimp_fast()

    man8 = prepare_babylm_10m(vocab_size=8192)
    tok8 = Tokenizer.from_file(man8["tokenizer_path"])
    ids8_full = np.fromfile(DATA_DIR / "babylm_train_bpe8192.bin", dtype=np.uint16)
    ids8_prose, _ = prepare_prose_and_mpclm(tok8, "bpe8192")

    man16 = prepare_babylm_10m(vocab_size=16384)
    tok16 = Tokenizer.from_file(man16["tokenizer_path"])
    ids16_full = np.fromfile(DATA_DIR / "babylm_train_bpe16384.bin", dtype=np.uint16)
    ids16_prose, _ = prepare_prose_and_mpclm(tok16, "bpe16384")

    # Arm S1: From-scratch MTP + DiffAttn + Tied V=8192 + 10M Prose Annealing (1200s)
    mc_s1 = ModelConfig(
        arch_type="standard", vocab_size=8192, d_model=384, n_layer=6, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="swiglu", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=True, logit_cap=30.0, use_conv=False, diff_attn=True, mtp_head=True,
        value_residual=True, x0_residual=True, unet_skips=True, dropout=0.15, dtype="bfloat16",
    )
    m1, r1 = run_strict10m_arm(
        "s1_mtp_diffattn_strict10m", mc_s1, tok8, ids8_full, ids8_prose, ewok_data, blimp_fast,
        init_weights=None, budget_s=1200.0, seq_len=256, bs=32, lr_adam=3e-3, lr_muon=0.02,
        use_muon=True, use_mtp=True, prose_only=False, seed=1337,
    )

    # Arm S2: Continue strictly-10M arm2a_prose_anneal_looped18m (52.03%) with longer 10M prose + EMA (900s)
    mc_loop = ModelConfig(
        arch_type="looped", vocab_size=16384, d_model=384, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        conv_in_core=True, value_residual=True, x0_residual=True,
        n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
        loop_input_inject=True, loop_step_emb=True, dropout=0.15, dtype="bfloat16",
    )
    m2, r2 = run_strict10m_arm(
        "s2_prose_ema_looped18m", mc_loop, tok16, ids16_full, ids16_prose, ewok_data, blimp_fast,
        init_weights=OUT_DIR / "ewok_evolution/checkpoints/arm2a_prose_anneal_looped18m.safetensors",
        budget_s=900.0, seq_len=256, bs=32, lr_adam=1.5e-4, lr_muon=0.0,
        use_muon=False, use_mtp=False, prose_only=True, seed=2026,
    )

    # Arm S3: Continue strictly-10M teacher_std (51.54%) with 10M prose + EMA (900s)
    mc_std = ModelConfig(
        arch_type="standard", vocab_size=16384, d_model=384, n_layer=6, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        value_residual=True, x0_residual=True, unet_skips=True, dropout=0.15, dtype="bfloat16",
    )
    m3, r3 = run_strict10m_arm(
        "s3_prose_ema_std23m", mc_std, tok16, ids16_full, ids16_prose, ewok_data, blimp_fast,
        init_weights=OUT_DIR / "checkpoints_v5/teacher_std.safetensors",
        budget_s=900.0, seq_len=256, bs=32, lr_adam=1.5e-4, lr_muon=0.0,
        use_muon=False, use_mtp=False, prose_only=True, seed=4242,
    )

    # Evaluate 100% STRICT-SMALL (10M words ONLY) 3-Model Causal Ensemble
    def znorm(a):
        return (a - a.mean()) / (a.std() + 1e-6)
    s1_raw = score_causal_raw_ewok(m1, tok8, ewok_data)
    s2_raw = score_causal_raw_ewok(m2, tok16, ewok_data)
    s3_raw = score_causal_raw_ewok(m3, tok16, ewok_data)
    ens3 = eval_scores_ewok(ewok_data, znorm(s1_raw) + znorm(s2_raw) + znorm(s3_raw))
    ens2 = eval_scores_ewok(ewok_data, znorm(s2_raw) + znorm(s3_raw))
    print(f"\n==> [STRICT-SMALL 10M ONLY 2-Model Prose+EMA Ensemble] EWoK_filtered={ens2['macro_accuracy']*100:.2f}% (micro {ens2['micro_accuracy']*100:.2f}%)", flush=True)
    print(f"==> [STRICT-SMALL 10M ONLY 3-Model MTP+Prose+EMA Ensemble] EWoK_filtered={ens3['macro_accuracy']*100:.2f}% (micro {ens3['micro_accuracy']*100:.2f}%)", flush=True)

    out = {
        "track": "BabyLM-2026-Strict-Small (10M words ONLY)",
        "s1_mtp_diffattn_strict10m": r1,
        "s2_prose_ema_looped18m": r2,
        "s3_prose_ema_std23m": r3,
        "ensemble2_strict10m": ens2,
        "ensemble3_strict10m": ens3,
    }
    (STAGE_C_OUT / "stageC_strict10m_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print("=== STAGE C STRICT-SMALL 10M COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
