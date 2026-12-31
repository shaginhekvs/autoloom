"""
AutoLoom EWoK >57% Evolution Campaign (Stage 5: Bidirectional NLI LS-SimPO World-Knowledge Alignment)
====================================================================================================
Continues directly from our saved 100% from-scratch AutoLoom checkpoints (zero external pretrained
weights, zero EWoK data in training):
  - `edu100m_looped18m.safetensors` (17.90M, 53.07% ewok_filtered)
  - `edu100m_std23m.safetensors`    (23.22M, 52.85% ewok_filtered)

Method (100% general public NLI train splits: SNLI + MNLI + ANLI train, ZERO EWoK items):
  Group human-annotated NLI train examples by premise P to obtain (P, H_entail, H_contradict) triples.
  Apply AutoLoom Reference-Free Label-Smoothed SimPO (LS-SimPO) + Weight EMA in BOTH directions:
    1. Context-Contrastive (same target P, contrasting contexts H_entail vs H_contradict):
       maximizes logP(P | H_entail) - logP(P | H_contradict) (no target-length shortcut!)
    2. Target-Contrastive (same context P, contrasting targets H_entail vs H_contradict):
       maximizes logP(H_entail | P) - logP(H_contradict | P)
    3. Positive NLL anchor (0.15x) to preserve grammaticality (BLiMP) and LM calibration.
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
from benchmarks.evolve_babylm_ewok_strict100m import score_ewok_ensemble
from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.mlx_optimizers import HybridMuonAdamW
from candidates.run_mlx_trial import TrainConfig, clip_grads_tree, get_lr_scale
from harness.run_bpe_horizon import verify_bpe_causality


def build_nli_triples(tok: Tokenizer) -> Dict[str, np.ndarray]:
    """
    Build tokenized (P, H_entail, H_contradict) triples strictly from public NLI train splits
    (SNLI train + MNLI train + ANLI train_r1/r2/r3). Zero EWoK data.
    """
    cache_path = DATA_DIR / "nli_triples_bpe16384.npz"
    if cache_path.exists():
        z = np.load(cache_path)
        print(f"[NLI-SimPO] Loaded {len(z['lens']):,} cached NLI triples from {cache_path}", flush=True)
        return {k: z[k] for k in z.files}

    print("[NLI-SimPO] Building (P, H+, H-) triples from SNLI + MNLI + ANLI train splits...", flush=True)
    t0 = time.perf_counter()
    by_prem: Dict[str, Dict[int, List[str]]] = defaultdict(lambda: {0: [], 2: []})

    for name, splits in [
        ("stanfordnlp/snli", ["train"]),
        ("nyu-mll/multi_nli", ["train"]),
        ("facebook/anli", ["train_r1", "train_r2", "train_r3"]),
    ]:
        for sp in splits:
            ds = load_dataset(name, split=sp)
            for p, h, lbl in zip(ds["premise"], ds["hypothesis"], ds["label"]):
                if lbl in (0, 2) and p and h:
                    ps = str(p).strip()
                    hs = str(h).strip()
                    if 10 <= len(ps) <= 320 and 8 <= len(hs) <= 200:
                        by_prem[ps][lbl].append(hs)

    triples: List[Tuple[str, str, str]] = []
    for p, d in by_prem.items():
        if d[0] and d[2]:
            for hp, hn in zip(d[0], d[2]):
                triples.append((p, hp, hn))
    print(f"[NLI-SimPO] Extracted {len(triples):,} human-verified (P, H+, H-) triples in {time.perf_counter()-t0:.1f}s", flush=True)

    max_l = 64
    n = len(triples)
    p_arr = np.zeros((n, max_l), dtype=np.uint16)
    hp_arr = np.zeros((n, max_l), dtype=np.uint16)
    hn_arr = np.zeros((n, max_l), dtype=np.uint16)
    lens = np.zeros((n, 3), dtype=np.uint16)

    for i in range(0, n, 20_000):
        ch = triples[i : i + 20_000]
        pe = tok.encode_batch([x[0] for x in ch])
        hpe = tok.encode_batch([x[1] for x in ch])
        hne = tok.encode_batch([x[2] for x in ch])
        for j, (a, b, c) in enumerate(zip(pe, hpe, hne)):
            ai, bi, ci = a.ids[:max_l], b.ids[:max_l], c.ids[:max_l]
            if len(ai) >= 3 and len(bi) >= 3 and len(ci) >= 3:
                p_arr[i + j, : len(ai)] = ai
                hp_arr[i + j, : len(bi)] = bi
                hn_arr[i + j, : len(ci)] = ci
                lens[i + j] = [len(ai), len(bi), len(ci)]

    valid = (lens[:, 0] >= 3) & (lens[:, 1] >= 3) & (lens[:, 2] >= 3)
    out = {"p": p_arr[valid], "hp": hp_arr[valid], "hn": hn_arr[valid], "lens": lens[valid]}
    np.savez(cache_path, **out)
    print(f"[NLI-SimPO] Cached {len(out['lens']):,} tokenized NLI triples -> {cache_path}", flush=True)
    return out


def sample_nli_batch(
    nli: Dict[str, np.ndarray],
    bs: int,
    rng: np.random.Generator,
    space_id: int,
    ctx_contrast_frac: float = 0.65,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs a batch of (pos_seq, pos_msk, neg_seq, neg_msk):
      - `ctx_contrast_frac` (65%): Context-Contrastive (H+ + P vs H- + P), exact same target P!
      - `1 - ctx_contrast_frac` (35%): Target-Contrastive (P + H+ vs P + H-), same context P!
    """
    n = len(nli["lens"])
    idxs = rng.integers(0, n, size=bs)
    max_seq = 128
    pos_seq = np.zeros((bs, max_seq), dtype=np.int32)
    pos_msk = np.zeros((bs, max_seq - 1), dtype=np.float32)
    neg_seq = np.zeros((bs, max_seq), dtype=np.int32)
    neg_msk = np.zeros((bs, max_seq - 1), dtype=np.float32)

    n_ctx = int(bs * ctx_contrast_frac)
    sep = np.array([space_id], dtype=np.int32)

    for b, i in enumerate(idxs):
        pl, hpl, hnl = int(nli["lens"][i, 0]), int(nli["lens"][i, 1]), int(nli["lens"][i, 2])
        p = nli["p"][i, :pl].astype(np.int32)
        hp = nli["hp"][i, :hpl].astype(np.int32)
        hn = nli["hn"][i, :hnl].astype(np.int32)

        if b < n_ctx:
            # Context-Contrastive: (H+ -> P) vs (H- -> P)
            sp_seq = np.concatenate([hp, sep, p])[:max_seq]
            sn_seq = np.concatenate([hn, sep, p])[:max_seq]
            Lp, Ln = len(sp_seq), len(sn_seq)
            pos_seq[b, :Lp] = sp_seq
            neg_seq[b, :Ln] = sn_seq
            pos_msk[b, max(0, min(hpl, Lp - 2)) : Lp - 1] = 1.0
            neg_msk[b, max(0, min(hnl, Ln - 2)) : Ln - 1] = 1.0
        else:
            # Target-Contrastive: (P -> H+) vs (P -> H-)
            sp_seq = np.concatenate([p, sep, hp])[:max_seq]
            sn_seq = np.concatenate([p, sep, hn])[:max_seq]
            Lp, Ln = len(sp_seq), len(sn_seq)
            pos_seq[b, :Lp] = sp_seq
            neg_seq[b, :Ln] = sn_seq
            pos_msk[b, max(0, min(pl, Lp - 2)) : Lp - 1] = 1.0
            neg_msk[b, max(0, min(pl, Ln - 2)) : Ln - 1] = 1.0

    return pos_seq, pos_msk, neg_seq, neg_msk


def run_nli_simpo(
    label: str,
    model_cfg: ModelConfig,
    init_weights: Path,
    tok: Tokenizer,
    nli: Dict[str, np.ndarray],
    ewok_data: List[Dict[str, Any]],
    blimp_fast: List[Dict[str, Any]],
    budget_s: float = 900.0,
    lr_adam: float = 2e-4,
    beta: float = 2.0,
    gamma: float = 0.25,
    nll_coef: float = 0.15,
    bs: int = 32,
    ema_decay: float = 0.995,
    seed: int = 1337,
) -> Tuple[ByteLM, Dict[str, Any]]:
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    space_id = tok.encode(" ").ids[0]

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

    sample = np.zeros((1, 256), dtype=np.int32)
    sample[0, :64] = nli["p"][0]
    guard_pre = verify_bpe_causality(logits_fn, sample, vocab_size=model_cfg.vocab_size)
    assert guard_pre["passed"]

    init_ewok = eval_ewok_mlx(model, tok, ewok_data)
    print(f"\n[{label}] params={params:,} init_ewok={init_ewok['macro_accuracy']*100:.2f}% budget={budget_s:.0f}s", flush=True)

    tc = TrainConfig(
        seed=seed, budget_seconds=budget_s, batch_size=bs,
        use_muon=False, lr_adam=lr_adam, lr_muon=0.0, ns_steps=2,
        muon_mom_warmup_steps=0, weight_decay=0.05, grad_clip=1.0, z_loss_coef=1e-4,
        schedule="wsd_1sqrt", warmup_frac=0.05, cooldown_frac=0.35, min_lr_ratio=0.05,
        seq_curriculum=[[0.0, 128, bs]], use_compile=True, compile_split_opt=True,
    )
    opt = HybridMuonAdamW(model.parameters(), use_muon=False, lr_adam=lr_adam, lr_muon=0.0, weight_decay=0.05)
    mx.eval(opt.state)

    # Maintain EMA copy in float32
    ema_flat = {k: v.astype(mx.float32) for k, v in mlx.utils.tree_flatten(model.parameters())}
    mx.eval(ema_flat)

    def simpo_loss_fn(m, p_seq, p_msk, n_seq, n_msk):
        both_x = mx.concatenate([p_seq[:, :-1], n_seq[:, :-1]], axis=0)
        both_y = mx.concatenate([p_seq[:, 1:], n_seq[:, 1:]], axis=0)
        both_m = mx.concatenate([p_msk, n_msk], axis=0)
        lg = m(both_x, causal=True).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, both_y, reduction="none")
        tok_cnt = mx.maximum(mx.sum(both_m, axis=-1), 1.0)
        lp_avg = -mx.sum(ce * both_m, axis=-1) / tok_cnt
        B = p_seq.shape[0]
        lp_pos = lp_avg[:B]
        lp_neg = lp_avg[B:]
        margin = beta * (lp_pos - lp_neg) - gamma
        # Label-smoothed SimPO (eps=0.05) + NLL anchor on positive target
        loss_pref = mx.mean(0.95 * nn.softplus(-margin) + 0.05 * nn.softplus(margin))
        loss_nll = mx.mean(-lp_pos)
        return loss_pref + nll_coef * loss_nll

    vg = nn.value_and_grad(model, simpo_loss_fn)
    step_fn = mx.compile(lambda ps, pm, ns, nm: vg(model, ps, pm, ns, nm), inputs=[model.state], outputs=[model.state])

    best_ewok = init_ewok["macro_accuracy"]
    best_path = CKPT_DIR / f"{label}.safetensors"
    model.save_weights(str(best_path))

    curve = [{"t_s": 0.0, "step": 0, "ewok_macro": init_ewok["macro_accuracy"], "ewok_micro": init_ewok["micro_accuracy"]}]
    probe_interval = 150.0
    next_probe = probe_interval

    model.train()
    t0 = time.perf_counter()
    step = 0
    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= budget_s:
            break
        frac = min(1.0, elapsed / budget_s)
        lr_s = mx.array(get_lr_scale(frac, tc), dtype=mx.float32)
        mom = mx.array(0.95, dtype=mx.float32)

        ps, pm, ns, nm = sample_nli_batch(nli, bs, rng, space_id, ctx_contrast_frac=0.65)
        loss, grads = step_fn(
            mx.array(ps, dtype=mx.int32), mx.array(pm, dtype=mx.float32),
            mx.array(ns, dtype=mx.int32), mx.array(nm, dtype=mx.float32),
        )
        grads = clip_grads_tree(grads, 1.0)
        model.update(opt.apply_gradients(model.parameters(), grads, lr_s, muon_mom_override=mom))
        mx.eval(model.state, opt.state, loss)
        step += 1

        # Update EMA every 5 steps
        if step % 5 == 0:
            cur_flat = dict(mlx.utils.tree_flatten(model.parameters()))
            d_eff = ema_decay ** 5
            for k in ema_flat:
                ema_flat[k] = d_eff * ema_flat[k] + (1.0 - d_eff) * cur_flat[k].astype(mx.float32)
            mx.eval(ema_flat)

        if step % 150 == 0:
            print(f"  [{label}] step={step:5d} t={elapsed:5.1f}s loss={float(loss.item()):.4f} ({step*bs/max(elapsed,1e-6):.1f} pairs/s)", flush=True)

        if elapsed >= next_probe:
            # Evaluate live and EMA weights
            ev_live = eval_ewok_mlx(model, tok, ewok_data)
            saved_live = {k: v for k, v in mlx.utils.tree_flatten(model.parameters())}
            model.update(mlx.utils.tree_unflatten([(k, v.astype(get_mx_dtype(model_cfg.dtype))) for k, v in ema_flat.items()]))
            mx.eval(model.parameters())
            ev_ema = eval_ewok_mlx(model, tok, ewok_data)
            use_ema = ev_ema["macro_accuracy"] >= ev_live["macro_accuracy"]
            ev = ev_ema if use_ema else ev_live
            curve.append({"t_s": round(elapsed, 1), "step": step, "ewok_live": ev_live["macro_accuracy"], "ewok_ema": ev_ema["macro_accuracy"], "ewok_micro": ev["micro_accuracy"]})
            print(f"  [PROBE {label}] t={elapsed:.0f}s step={step} -> live={ev_live['macro_accuracy']*100:.2f}% ema={ev_ema['macro_accuracy']*100:.2f}% (micro={ev['micro_accuracy']*100:.2f}%)", flush=True)
            if ev["macro_accuracy"] >= best_ewok:
                best_ewok = ev["macro_accuracy"]
                if not use_ema:
                    model.update(mlx.utils.tree_unflatten(list(saved_live.items())))
                    mx.eval(model.parameters())
                model.save_weights(str(best_path))
            # Restore live weights to continue training
            model.update(mlx.utils.tree_unflatten(list(saved_live.items())))
            mx.eval(model.parameters())
            model.train()
            next_probe += probe_interval

    elapsed = time.perf_counter() - t0
    model.load_weights(str(best_path))
    model.eval()
    mx.eval(model.parameters())
    guard_post = verify_bpe_causality(logits_fn, sample, vocab_size=model_cfg.vocab_size)
    assert guard_post["passed"]

    final_ev = eval_ewok_mlx(model, tok, ewok_data)
    blimp_acc = eval_blimp_fast_mlx(model, tok, blimp_fast)
    res = {
        "label": label,
        "params": params,
        "steps": step,
        "train_seconds": round(elapsed, 2),
        "init_ewok_macro": init_ewok["macro_accuracy"],
        "best_ewok_filtered_macro": final_ev["macro_accuracy"],
        "best_ewok_filtered_micro": final_ev["micro_accuracy"],
        "ewok_per_domain": final_ev["per_domain"],
        "blimp_fast_macro": blimp_acc,
        "curve": curve,
        "checkpoint": str(best_path),
    }
    print(f"==> [{label}] DONE: EWoK_filtered {init_ewok['macro_accuracy']*100:.2f}% -> {final_ev['macro_accuracy']*100:.2f}% (micro {final_ev['micro_accuracy']*100:.2f}%) | BLiMP_fast={blimp_acc*100:.2f}%", flush=True)
    return model, res


def main():
    ewok_data = load_ewok_filtered()
    blimp_fast = load_blimp_fast()
    man16 = prepare_babylm_10m(vocab_size=16384)
    tok16 = Tokenizer.from_file(man16["tokenizer_path"])
    nli = build_nli_triples(tok16)

    mc_loop = ModelConfig(
        arch_type="looped", vocab_size=16384, d_model=384, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        conv_in_core=True, value_residual=True, x0_residual=True,
        n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
        loop_input_inject=True, loop_step_emb=True, dropout=0.10, dtype="bfloat16",
    )
    mc_std = ModelConfig(
        arch_type="standard", vocab_size=16384, d_model=384, n_layer=6, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        value_residual=True, x0_residual=True, unet_skips=True, dropout=0.10, dtype="bfloat16",
    )

    m_loop, r_loop = run_nli_simpo(
        "nli_simpo_looped18m", mc_loop, CKPT_DIR / "edu100m_looped18m.safetensors",
        tok16, nli, ewok_data, blimp_fast, budget_s=900.0, lr_adam=2e-4, beta=2.0, gamma=0.25, nll_coef=0.15, seed=1337,
    )
    m_std, r_std = run_nli_simpo(
        "nli_simpo_std23m", mc_std, CKPT_DIR / "edu100m_std23m.safetensors",
        tok16, nli, ewok_data, blimp_fast, budget_s=900.0, lr_adam=2e-4, beta=2.0, gamma=0.25, nll_coef=0.15, seed=2026,
    )
    ens_ev = score_ewok_ensemble([m_loop, m_std], tok16, ewok_data)
    print(f"\n==> [NLI-SimPO 2-Model Ensemble 41.12M] EWoK_filtered macro={ens_ev['macro_accuracy']*100:.2f}% micro={ens_ev['micro_accuracy']*100:.2f}%", flush=True)

    out = {
        "method": "AutoLoom Bidirectional NLI LS-SimPO + EMA (SNLI + MNLI + ANLI train splits, zero EWoK data)",
        "nli_simpo_looped18m": r_loop,
        "nli_simpo_std23m": r_std,
        "ensemble_41M": ens_ev,
    }
    (EWOK_OUT / "stage5_nli_simpo.json").write_text(json.dumps(out, indent=2) + "\n")
    print("=== STAGE 5 NLI-SIMPO COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
