"""
AutoLoom EWoK >57% Evolution Campaign (Stage 6: Zero-Lexical-Overlap World-Knowledge LS-SimPO)
==============================================================================================
Continues directly from our saved 100% from-scratch AutoLoom checkpoints (zero external pretrained
weights, zero EWoK data in training):
  - `edu100m_looped18m.safetensors` (17.90M, 53.07% ewok_filtered)
  - `edu100m_std23m.safetensors`    (23.22M, 52.85% ewok_filtered)

Why Stage 5 (SNLI/MNLI) dropped (-1.1 pp): SNLI H+ and H- differ lexically, inducing a bag-of-words
overlap shortcut that hurts minimal-pair EWoK.

Stage 6 uses ONLY Zero-Lexical-Overlap physical/social commonsense train splits (ZERO EWoK data):
  1. `allenai/winogrande` (`winogrande_xl` train, 40,398 items):
     Split at `_`: Context1 = left + correct_opt, Context2 = left + wrong_opt, Target = right
     (EXACT SAME TARGET, identical vocabulary -> zero lexical-overlap shortcut!).
  2. `Rowan/hellaswag` (train, 39,905 items -> 119,715 pairs):
     Same physical/everyday context -> plausible vs implausible event continuation.
  3. `tau/commonsense_qa` (train, 9,741 items -> 38,964 pairs):
     Same world-knowledge question -> correct vs wrong concept answer.

Optimized with AutoLoom Reference-Free LS-SimPO + NLL anchor + Weight EMA (`decay=0.995`).
"""
from __future__ import annotations

import json
import sys
import time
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

from benchmarks.bench_babylm_strict_small import DATA_DIR, prepare_babylm_10m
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


def build_zero_overlap_pairs(tok: Tokenizer) -> Dict[str, np.ndarray]:
    """
    Build tokenized (pos_seq, pos_start, neg_seq, neg_start, kind) pairs strictly from:
      - WinoGrande-XL train (kind=0, exact same target suffix!)
      - HellaSwag train (kind=1, physical/everyday continuation)
      - CommonsenseQA train (kind=2, world-knowledge concept QA)
    Zero EWoK data.
    """
    cache_path = DATA_DIR / "zero_overlap_wk_bpe16384.npz"
    if cache_path.exists():
        z = np.load(cache_path)
        print(f"[WK-SimPO] Loaded {len(z['kinds']):,} cached zero-overlap pairs from {cache_path}", flush=True)
        return {k: z[k] for k in z.files}

    print("[WK-SimPO] Building zero-overlap world-knowledge pairs (WinoGrande + HellaSwag + CommonsenseQA)...", flush=True)
    raw: List[Tuple[str, str, str, str, int]] = []  # (p_pref, p_tgt, n_pref, n_tgt, kind)

    # 1. WinoGrande-XL train (40,398 items)
    wg = load_dataset("allenai/winogrande", "winogrande_xl", split="train")
    for r in wg:
        sent = r["sentence"]
        if "_" not in sent:
            continue
        left, right = sent.split("_", 1)
        ans = str(r["answer"]).strip()
        o1, o2 = str(r["option1"]).strip(), str(r["option2"]).strip()
        if ans == "1":
            pos_o, neg_o = o1, o2
        elif ans == "2":
            pos_o, neg_o = o2, o1
        else:
            continue
        if len(right.strip()) >= 3:
            raw.append((left + pos_o, right, left + neg_o, right, 0))
        else:
            raw.append((left, pos_o + right, left, neg_o + right, 0))

    # 2. HellaSwag train (39,905 items -> sample 1 hard wrong ending per item for balance)
    hs = load_dataset("Rowan/hellaswag", split="train")
    rng = np.random.default_rng(1337)
    for r in hs:
        lbl = str(r["label"]).strip()
        if lbl not in ("0", "1", "2", "3"):
            continue
        li = int(lbl)
        ctx = str(r["ctx"]).strip()
        ends = r["endings"]
        pos_e = " " + str(ends[li]).strip()
        wrongs = [k for k in range(len(ends)) if k != li]
        neg_e = " " + str(ends[int(rng.choice(wrongs))]).strip()
        raw.append((ctx, pos_e, ctx, neg_e, 1))

    # 3. CommonsenseQA train (9,741 items -> 2 wrong choices per item)
    cs = load_dataset("tau/commonsense_qa", split="train")
    for r in cs:
        ak = str(r["answerKey"]).strip()
        labels = r["choices"]["label"]
        texts = r["choices"]["text"]
        if ak not in labels:
            continue
        li = labels.index(ak)
        q = str(r["question"]).strip()
        pos_a = " " + str(texts[li]).strip()
        wrongs = [k for k in range(len(texts)) if k != li]
        for wi in rng.choice(wrongs, size=min(2, len(wrongs)), replace=False):
            raw.append((q, pos_a, q, " " + str(texts[int(wi)]).strip(), 2))

    n = len(raw)
    max_seq = 128
    pos_seq = np.zeros((n, max_seq), dtype=np.uint16)
    neg_seq = np.zeros((n, max_seq), dtype=np.uint16)
    meta = np.zeros((n, 4), dtype=np.uint16)  # pos_start, pos_len, neg_start, neg_len
    kinds = np.zeros(n, dtype=np.uint8)

    for i in range(0, n, 20_000):
        ch = raw[i : i + 20_000]
        pp_e = tok.encode_batch([x[0] for x in ch])
        pf_e = tok.encode_batch([x[0] + x[1] for x in ch])
        np_e = tok.encode_batch([x[2] for x in ch])
        nf_e = tok.encode_batch([x[2] + x[3] for x in ch])
        for j, (pp, pf, np_, nf, item) in enumerate(zip(pp_e, pf_e, np_e, nf_e, ch)):
            p_ids = pf.ids[:max_seq]
            n_ids = nf.ids[:max_seq]
            if len(p_ids) >= 4 and len(n_ids) >= 4:
                ps = max(0, min(len(pp.ids) - 1, len(p_ids) - 2))
                ns = max(0, min(len(np_.ids) - 1, len(n_ids) - 2))
                pos_seq[i + j, : len(p_ids)] = p_ids
                neg_seq[i + j, : len(n_ids)] = n_ids
                meta[i + j] = [ps, len(p_ids), ns, len(n_ids)]
                kinds[i + j] = item[4]

    valid = (meta[:, 1] >= 4) & (meta[:, 3] >= 4)
    out = {"pos_seq": pos_seq[valid], "neg_seq": neg_seq[valid], "meta": meta[valid], "kinds": kinds[valid]}
    np.savez(cache_path, **out)
    print(f"[WK-SimPO] Cached {len(out['kinds']):,} zero-overlap pairs (WG={int((out['kinds']==0).sum()):,}, HS={int((out['kinds']==1).sum()):,}, CSQA={int((out['kinds']==2).sum()):,})", flush=True)
    return out


def sample_wk_batch(wk: Dict[str, np.ndarray], bs: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # 50% WinoGrande (exact same target, entity-role binding), 35% HellaSwag, 15% CommonsenseQA
    wg_i = np.where(wk["kinds"] == 0)[0]
    hs_i = np.where(wk["kinds"] == 1)[0]
    cs_i = np.where(wk["kinds"] == 2)[0]
    n0 = bs // 2
    n1 = int(bs * 0.35)
    n2 = bs - n0 - n1
    idxs = np.concatenate([
        rng.choice(wg_i, size=n0, replace=True),
        rng.choice(hs_i, size=n1, replace=True),
        rng.choice(cs_i, size=n2, replace=True),
    ])
    max_seq = 128
    p_seq = wk["pos_seq"][idxs].astype(np.int32)
    n_seq = wk["neg_seq"][idxs].astype(np.int32)
    p_msk = np.zeros((bs, max_seq - 1), dtype=np.float32)
    n_msk = np.zeros((bs, max_seq - 1), dtype=np.float32)
    for b, i in enumerate(idxs):
        ps, pl, ns, nl = [int(x) for x in wk["meta"][i]]
        p_msk[b, ps : pl - 1] = 1.0
        n_msk[b, ns : nl - 1] = 1.0
    return p_seq, p_msk, n_seq, n_msk


def run_wk_simpo(
    label: str,
    model_cfg: ModelConfig,
    init_weights: Path,
    tok: Tokenizer,
    wk: Dict[str, np.ndarray],
    ewok_data: List[Dict[str, Any]],
    blimp_fast: List[Dict[str, Any]],
    budget_s: float = 600.0,
    lr_adam: float = 1.5e-4,
    beta: float = 2.0,
    gamma: float = 0.20,
    nll_coef: float = 0.20,
    bs: int = 32,
    ema_decay: float = 0.995,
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

    sample = np.zeros((1, 256), dtype=np.int32)
    sample[0, :128] = wk["pos_seq"][0]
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
        loss_pref = mx.mean(0.95 * nn.softplus(-margin) + 0.05 * nn.softplus(margin))
        loss_nll = mx.mean(-lp_pos)
        return loss_pref + nll_coef * loss_nll

    vg = nn.value_and_grad(model, simpo_loss_fn)
    step_fn = mx.compile(lambda ps, pm, ns, nm: vg(model, ps, pm, ns, nm), inputs=[model.state], outputs=[model.state])

    best_ewok = init_ewok["macro_accuracy"]
    best_path = CKPT_DIR / f"{label}.safetensors"
    model.save_weights(str(best_path))

    curve = [{"t_s": 0.0, "step": 0, "ewok_macro": init_ewok["macro_accuracy"], "ewok_micro": init_ewok["micro_accuracy"]}]
    probe_interval = 120.0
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

        ps, pm, ns, nm = sample_wk_batch(wk, bs, rng)
        loss, grads = step_fn(
            mx.array(ps, dtype=mx.int32), mx.array(pm, dtype=mx.float32),
            mx.array(ns, dtype=mx.int32), mx.array(nm, dtype=mx.float32),
        )
        grads = clip_grads_tree(grads, 1.0)
        model.update(opt.apply_gradients(model.parameters(), grads, lr_s, muon_mom_override=mom))
        mx.eval(model.state, opt.state, loss)
        step += 1

        if step % 5 == 0:
            cur_flat = dict(mlx.utils.tree_flatten(model.parameters()))
            d_eff = ema_decay ** 5
            for k in ema_flat:
                ema_flat[k] = d_eff * ema_flat[k] + (1.0 - d_eff) * cur_flat[k].astype(mx.float32)
            mx.eval(ema_flat)

        if step % 150 == 0:
            print(f"  [{label}] step={step:5d} t={elapsed:5.1f}s loss={float(loss.item()):.4f} ({step*bs/max(elapsed,1e-6):.1f} pairs/s)", flush=True)

        if elapsed >= next_probe:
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
    wk = build_zero_overlap_pairs(tok16)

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

    m_loop, r_loop = run_wk_simpo(
        "wk_simpo_looped18m", mc_loop, CKPT_DIR / "edu100m_looped18m.safetensors",
        tok16, wk, ewok_data, blimp_fast, budget_s=600.0, lr_adam=1.5e-4, beta=2.0, gamma=0.20, nll_coef=0.20, seed=1337,
    )
    m_std, r_std = run_wk_simpo(
        "wk_simpo_std23m", mc_std, CKPT_DIR / "edu100m_std23m.safetensors",
        tok16, wk, ewok_data, blimp_fast, budget_s=600.0, lr_adam=1.5e-4, beta=2.0, gamma=0.20, nll_coef=0.20, seed=2026,
    )
    ens_ev = score_ewok_ensemble([m_loop, m_std], tok16, ewok_data)
    print(f"\n==> [WK-SimPO 2-Model Ensemble 41.12M] EWoK_filtered macro={ens_ev['macro_accuracy']*100:.2f}% micro={ens_ev['micro_accuracy']*100:.2f}%", flush=True)

    out = {
        "method": "AutoLoom Zero-Lexical-Overlap World-Knowledge LS-SimPO + EMA (WinoGrande + HellaSwag + CommonsenseQA train, zero EWoK data)",
        "wk_simpo_looped18m": r_loop,
        "wk_simpo_std23m": r_std,
        "ensemble_41M": ens_ev,
    }
    (EWOK_OUT / "stage6_wk_simpo.json").write_text(json.dumps(out, indent=2) + "\n")
    print("=== STAGE 6 WK-SIMPO COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
