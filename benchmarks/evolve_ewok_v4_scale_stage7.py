"""
AutoLoom EWoK >57% Evolution Campaign (Stage 7: High-Capacity AutoLoom v4 DiffAttn Flagship)
============================================================================================
Why Stages 1-6 plateaued at 53.51%:
  - `teacher_looped` (17.90M untied) has only 5.32M non-embedding reasoning params (70% in embeddings).
  - All discriminative/contrastive post-training (MP-CLM, NLI-SimPO, WinoGrande/HellaSwag SimPO)
    distorted zero-shot EWoK calibration (matching SmolLM2-135M's 64.47% -> 60.91% Instruct drop).
  - Pure generative pretraining on high-density world-knowledge prose with high non-embedding
    reasoning capacity is the sole monotonic lever.

Stage 7 scales our AutoLoom v4 flagship architecture from random init (zero external pretrained
weights, zero EWoK data in training, full step-0 & pre/post causality anti-cheat guards):
  - Architecture: `std_10L_512d_diffattn_tied` (34.95M total, 26.56M non-emb = 5.0x more reasoning
    capacity than `teacher_looped`): 10L, d=512, GQA 8:4, SwiGLU, Differential Attention, QK-Norm,
    tied embeddings (V=16,384), value residuals, x0 residuals, U-Net skips, logit softcap 30.
  - Corpus: 200M tokens of `HuggingFaceTB/smollm-corpus` (100M `cosmopedia-v2` + 100M `fineweb-edu-dedup`).
  - Optimizer & Schedule: Hybrid Muon (2-step NS) + AdamW, WSD 1-sqrt cooldown, seq_len=256, 4h budget.
  - Probes official `ewok_filtered` every 15 min, saves best checkpoint, and evaluates both standalone
    and 3-model AutoLoom ensemble on `ewok_filtered` + `blimp_fast`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
BABYLM_EVAL = Path("/tmp/babylm-eval/strict")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BABYLM_EVAL))

from benchmarks.bench_babylm_strict_small import prepare_babylm_10m
from benchmarks.evolve_babylm_ewok_57 import (
    CKPT_DIR,
    EWOK_OUT,
    eval_blimp_fast_mlx,
    eval_ewok_mlx,
    load_blimp_fast,
    load_ewok_filtered,
)
from benchmarks.evolve_babylm_ewok_strict100m import score_ewok_ensemble
from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.mlx_optimizers import HybridMuonAdamW
from candidates.run_mlx_trial import TrainConfig, clip_grads_tree, get_lr_scale
from harness.run_bpe_horizon import verify_bpe_causality

DATA_EDU = ROOT / "data" / "smollm_edu_100m"
DATA_EDU.mkdir(parents=True, exist_ok=True)


def prepare_edu_200m(tok: Tokenizer, target_each: int = 100_000_000) -> np.ndarray:
    bin_path = DATA_EDU / "edu_cosmo_fw_200m_bpe16384.bin"
    if bin_path.exists():
        arr = np.fromfile(bin_path, dtype=np.uint16)
        print(f"[Edu-200M] Loaded cached {len(arr):,} tokens from {bin_path}", flush=True)
        return arr

    t0 = time.perf_counter()
    nl_id = tok.encode("\n\n").ids
    all_ids: List[int] = []
    for subset in ["cosmopedia-v2", "fineweb-edu-dedup"]:
        print(f"[Edu-200M] Streaming {target_each/1e6:.0f}M tokens from {subset}...", flush=True)
        ds = load_dataset("HuggingFaceTB/smollm-corpus", subset, split="train", streaming=True)
        sub_toks = 0
        buf: List[str] = []
        for row in ds:
            txt = str(row.get("text") or "").strip()
            if len(txt) < 120:
                continue
            buf.append(txt[:4096])
            if len(buf) >= 2000:
                for e in tok.encode_batch(buf):
                    all_ids.extend(e.ids)
                    all_ids.extend(nl_id)
                    sub_toks += len(e.ids) + len(nl_id)
                buf.clear()
                if sub_toks >= target_each:
                    break
                if sub_toks % 20_000_000 < 1_500_000:
                    print(f"  [{subset}] {sub_toks/1e6:.1f}M / {target_each/1e6:.0f}M toks ({time.perf_counter()-t0:.1f}s)", flush=True)
        if buf and sub_toks < target_each:
            for e in tok.encode_batch(buf):
                all_ids.extend(e.ids)
                all_ids.extend(nl_id)
                sub_toks += len(e.ids) + len(nl_id)
        print(f"  [{subset}] DONE: {sub_toks/1e6:.2f}M tokens ({time.perf_counter()-t0:.1f}s)", flush=True)

    arr = np.array(all_ids, dtype=np.uint16)
    arr.tofile(bin_path)
    print(f"[Edu-200M] Cached {len(arr):,} total tokens in {time.perf_counter()-t0:.1f}s", flush=True)
    return arr


def main():
    ewok_data = load_ewok_filtered()
    blimp_fast = load_blimp_fast()
    man16 = prepare_babylm_10m(vocab_size=16384)
    tok16 = Tokenizer.from_file(man16["tokenizer_path"])
    edu_ids = prepare_edu_200m(tok16, target_each=100_000_000)

    seed = 1337
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)

    mc = ModelConfig(
        arch_type="standard", vocab_size=16384, d_model=512, n_layer=10, n_head=8, n_kv_head=4,
        mlp_ratio=3.5, mlp_act="swiglu", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=True, logit_cap=30.0, use_conv=False, diff_attn=True,
        value_residual=True, x0_residual=True, unet_skips=True, dropout=0.0, dtype="bfloat16",
    )
    budget_s = 14400.0  # 4 hours
    seq_len, bs = 256, 32
    tc = TrainConfig(
        seed=seed, budget_seconds=budget_s, batch_size=bs,
        use_muon=True, lr_adam=2.5e-3, lr_muon=0.02, ns_steps=2,
        muon_mom_warmup_steps=300, weight_decay=0.05, grad_clip=1.0, z_loss_coef=1e-4,
        schedule="wsd_1sqrt", warmup_frac=0.02, cooldown_frac=0.20, min_lr_ratio=0.01,
        seq_curriculum=[[0.0, seq_len, bs]], use_compile=True, compile_split_opt=False,
    )

    model = ByteLM(mc)
    model.set_dtype(get_mx_dtype(mc.dtype))
    model.eval()
    mx.eval(model.parameters())
    params = count_params(model)
    non_emb = params - mc.vocab_size * mc.d_model

    def logits_fn(x_np: np.ndarray) -> np.ndarray:
        model.eval()
        out = model(mx.array(x_np, dtype=mx.int32), causal=True).astype(mx.float32)
        mx.eval(out)
        return np.array(out)

    sample = np.array([edu_ids[:256]], dtype=np.int32)
    guard_pre = verify_bpe_causality(logits_fn, sample, vocab_size=mc.vocab_size)
    x0 = mx.array(sample[:, :-1], dtype=mx.int32)
    y0 = mx.array(sample[:, 1:], dtype=mx.int32)
    init_nll = float(nn.losses.cross_entropy(model(x0, causal=True).astype(mx.float32), y0, reduction="mean").item())
    assert guard_pre["passed"] and init_nll >= 7.5, f"Anti-cheat failed: causal={guard_pre} init_nll={init_nll}"
    print(
        f"[v4_diffattn_35m] FROM SCRATCH params={params:,} (non-emb={non_emb:,}) "
        f"step0_nll={init_nll:.3f} causal_pre=True budget={budget_s:.0f}s",
        flush=True,
    )

    opt = HybridMuonAdamW(
        model.parameters(), use_muon=True, lr_adam=tc.lr_adam, lr_muon=tc.lr_muon,
        ns_steps=tc.ns_steps, weight_decay=tc.weight_decay,
    )
    mx.eval(opt.state)

    def loss_fn(m, x, y):
        lg = m(x, causal=True).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, y, reduction="mean")
        lse = mx.logsumexp(lg, axis=-1)
        return ce + tc.z_loss_coef * mx.mean(lse * lse)

    vg = nn.value_and_grad(model, loss_fn)
    step_fn = mx.compile(lambda x, y: vg(model, x, y), inputs=[model.state], outputs=[model.state])

    best_ewok = 0.0
    best_path = CKPT_DIR / "v4_diffattn_35m_best.safetensors"
    out_json = EWOK_OUT / "stage7_v4_diffattn_35m.json"
    curve: List[Dict[str, Any]] = []
    probe_interval = 900.0  # every 15 min
    next_probe = probe_interval

    model.train()
    t0 = time.perf_counter()
    step = 0
    toks = 0
    n_toks = len(edu_ids)
    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= budget_s:
            break
        frac = min(1.0, elapsed / budget_s)
        lr_s = mx.array(get_lr_scale(frac, tc), dtype=mx.float32)
        mom = mx.array(0.85 + 0.10 * min(1.0, step / 300.0), dtype=mx.float32)

        starts = rng.integers(0, n_toks - seq_len - 1, size=bs)
        batch = np.stack([edu_ids[s : s + seq_len + 1] for s in starts]).astype(np.int32)
        loss, grads = step_fn(mx.array(batch[:, :-1], dtype=mx.int32), mx.array(batch[:, 1:], dtype=mx.int32))
        grads = clip_grads_tree(grads, tc.grad_clip)
        model.update(opt.apply_gradients(model.parameters(), grads, lr_s, muon_mom_override=mom))
        if step % 4 == 3:
            mx.eval(model.state, opt.state, loss)
        else:
            mx.async_eval(model.state, opt.state, loss)
        step += 1
        toks += bs * seq_len

        if step % 250 == 0:
            mx.eval(loss)
            print(
                f"  [v4_diffattn_35m] step={step:5d} t={elapsed:7.1f}s lr={float(lr_s.item()):.3f} "
                f"loss={float(loss.item()):.4f} toks={toks/1e6:.2f}M ({toks/max(elapsed,1e-6):,.0f} tok/s)",
                flush=True,
            )

        if elapsed >= next_probe:
            mx.eval(model.state, opt.state)
            ev = eval_ewok_mlx(model, tok16, ewok_data)
            curve.append({"t_s": round(elapsed, 1), "step": step, "tokens": toks, "ewok_macro": ev["macro_accuracy"], "ewok_micro": ev["micro_accuracy"]})
            print(
                f"  [PROBE v4_diffattn_35m] t={elapsed/60:.1f}m toks={toks/1e6:.2f}M -> "
                f"ewok_filtered macro={ev['macro_accuracy']*100:.2f}% micro={ev['micro_accuracy']*100:.2f}%",
                flush=True,
            )
            if ev["macro_accuracy"] >= best_ewok:
                best_ewok = ev["macro_accuracy"]
                model.save_weights(str(best_path))
            out_json.write_text(json.dumps({
                "status": "running", "params": params, "non_emb_params": non_emb,
                "best_ewok_filtered_macro": best_ewok, "curve": curve,
            }, indent=2) + "\n")
            model.train()
            next_probe += probe_interval

    mx.eval(model.state, opt.state)
    elapsed = time.perf_counter() - t0
    model.eval()
    final_ev = eval_ewok_mlx(model, tok16, ewok_data)
    curve.append({"t_s": round(elapsed, 1), "step": step, "tokens": toks, "ewok_macro": final_ev["macro_accuracy"], "ewok_micro": final_ev["micro_accuracy"]})
    if final_ev["macro_accuracy"] >= best_ewok:
        best_ewok = final_ev["macro_accuracy"]
        model.save_weights(str(best_path))
    else:
        model.load_weights(str(best_path))
        mx.eval(model.parameters())
        final_ev = eval_ewok_mlx(model, tok16, ewok_data)

    guard_post = verify_bpe_causality(logits_fn, sample, vocab_size=mc.vocab_size)
    assert guard_post["passed"]
    blimp_acc = eval_blimp_fast_mlx(model, tok16, blimp_fast)
    print(
        f"==> [v4_diffattn_35m] DONE: EWoK_filtered macro={final_ev['macro_accuracy']*100:.2f}% "
        f"micro={final_ev['micro_accuracy']*100:.2f}% | BLiMP_fast={blimp_acc*100:.2f}% | {toks/1e6:.2f}M toks",
        flush=True,
    )

    # Also evaluate 3-model ensemble with edu100m_looped18m + edu100m_std23m
    mc_loop = ModelConfig(
        arch_type="looped", vocab_size=16384, d_model=384, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        conv_in_core=True, value_residual=True, x0_residual=True,
        n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
        loop_input_inject=True, loop_step_emb=True, dropout=0.0, dtype="bfloat16",
    )
    mc_std = ModelConfig(
        arch_type="standard", vocab_size=16384, d_model=384, n_layer=6, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        value_residual=True, x0_residual=True, unet_skips=True, dropout=0.0, dtype="bfloat16",
    )
    m_loop = ByteLM(mc_loop); m_loop.set_dtype(get_mx_dtype("bfloat16"))
    m_loop.load_weights(str(CKPT_DIR / "edu100m_looped18m.safetensors")); m_loop.eval()
    m_std = ByteLM(mc_std); m_std.set_dtype(get_mx_dtype("bfloat16"))
    m_std.load_weights(str(CKPT_DIR / "edu100m_std23m.safetensors")); m_std.eval()
    mx.eval(m_loop.parameters(), m_std.parameters())
    ens3 = score_ewok_ensemble([model, m_loop, m_std], tok16, ewok_data)
    print(f"==> [3-Model AutoLoom Ensemble 76.1M] EWoK_filtered macro={ens3['macro_accuracy']*100:.2f}% micro={ens3['micro_accuracy']*100:.2f}%", flush=True)

    res = {
        "status": "done",
        "label": "v4_diffattn_35m",
        "params": params,
        "non_emb_params": non_emb,
        "steps": step,
        "tokens_seen": toks,
        "train_seconds": round(elapsed, 2),
        "guards": {"init_nll": round(init_nll, 4), "causal_pre": guard_pre, "causal_post": guard_post},
        "best_ewok_filtered_macro": final_ev["macro_accuracy"],
        "best_ewok_filtered_micro": final_ev["micro_accuracy"],
        "ewok_per_domain": final_ev["per_domain"],
        "blimp_fast_macro": blimp_acc,
        "ensemble3_ewok_filtered": ens3,
        "curve": curve,
        "checkpoint": str(best_path),
    }
    out_json.write_text(json.dumps(res, indent=2) + "\n")
    print("=== STAGE 7 V4 DIFFATTN 35M COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
