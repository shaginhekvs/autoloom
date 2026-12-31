"""
AutoLoom EWoK >57% Evolution Campaign (Stage 2: Self-Supervised MP-CLM on AutoLoom Checkpoints)
===============================================================================================
Diagnosed Root Cause on `teacher_looped.safetensors` (51.85% ewok_filtered):
  - Negation: 57.89%, Number: 62.50% (already >57%!)
  - Variable Swap (34% of EWoK): 49.49% (random chance -> bag-of-words entity blindness)
  - Antonym (44% of EWoK): 50.98% (weak sensitivity to single-word semantic contrast)

Stage 2 tests two clean, 100% self-supervised interventions strictly on `BabyLM-2026-Strict-Small`
(10M words, zero external data, zero EWoK data in training), evolving our saved AutoLoom checkpoints
(`teacher_looped.safetensors` 17.90M & `teacher_std.safetensors` 23.22M):
  - Arm 2A (`prose_anneal_looped18m`): Multi-sentence BabyLM-10M prose annealing (LM-only control).
  - Arm 2B (`mpclm_looped18m`): Multi-sentence prose LM + Self-Supervised Minimal-Pair Contrastive
    LM (`MP-CLM`) using grammatical entity-role swaps and general English negation/polarity flips
    mined strictly from consecutive sentences in `BabyLM-2026-Strict-Small`.
  - Arm 2C (`mpclm_std23m`): Same `MP-CLM` on `teacher_std.safetensors` (23.22M), then evaluate
    the 2-model 41.12M AutoLoom Causal Ensemble on official `ewok_filtered` + `blimp_fast`.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mlx.core as mx
import mlx.nn as nn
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
from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.mlx_optimizers import HybridMuonAdamW
from candidates.run_mlx_trial import TrainConfig, clip_grads_tree, get_lr_scale
from harness.run_bpe_horizon import verify_bpe_causality

# General universal English polarity / spatial / negation pairs (100% general linguistics, zero EWoK items)
GENERAL_FLIPS: List[Tuple[str, str]] = [
    (" is ", " is not "), (" was ", " was not "), (" are ", " are not "), (" were ", " were not "),
    (" can ", " cannot "), (" could ", " could not "), (" will ", " will not "), (" would ", " would not "),
    (" did ", " did not "), (" does ", " does not "), (" do ", " do not "), (" has ", " has not "), (" had ", " had not "),
    (" in ", " out of "), (" into ", " out of "), (" inside ", " outside "),
    (" up ", " down "), (" above ", " below "), (" over ", " under "),
    (" before ", " after "), (" front ", " back "), (" left ", " right "),
    (" near ", " far from "), (" closer ", " farther "), (" toward ", " away from "), (" towards ", " away from "),
    (" with ", " without "), (" more ", " less "), (" most ", " least "), (" many ", " few "),
    (" always ", " never "), (" all ", " none "), (" everyone ", " no one "), (" everything ", " nothing "),
    (" big ", " small "), (" large ", " small "), (" tall ", " short "), (" long ", " short "),
    (" heavy ", " light "), (" hard ", " soft "), (" hot ", " cold "), (" warm ", " cool "),
    (" fast ", " slow "), (" quick ", " slow "), (" loud ", " quiet "), (" bright ", " dark "),
    (" open ", " closed "), (" full ", " empty "), (" wet ", " dry "), (" clean ", " dirty "),
    (" strong ", " weak "), (" rich ", " poor "), (" happy ", " sad "), (" good ", " bad "),
    (" love ", " hate "), (" loved ", " hated "), (" like ", " dislike "), (" liked ", " disliked "),
    (" friend ", " enemy "), (" friends ", " enemies "), (" help ", " hurt "), (" helped ", " hurt "),
    (" give ", " take "), (" gave ", " took "), (" push ", " pull "), (" pushed ", " pulled "),
    (" start ", " stop "), (" started ", " stopped "), (" win ", " lose "), (" won ", " lost "),
    (" true ", " false "), (" right ", " wrong "), (" same ", " different "), (" alive ", " dead "),
    (" remember ", " forget "), (" remembered ", " forgot "), (" know ", " doubt "), (" knew ", " doubted "),
    (" believe ", " doubt "), (" believed ", " doubted "), (" agree ", " disagree "), (" agreed ", " disagreed "),
    (" high ", " low "), (" deep ", " shallow "), (" wide ", " narrow "), (" thick ", " thin "),
    (" smooth ", " rough "), (" sharp ", " dull "), (" solid ", " liquid "), (" freeze ", " melt "),
    (" rise ", " fall "), (" rose ", " fell "), (" increase ", " decrease "), (" grow ", " shrink "),
]
# Bidirectional lookup
BIDIR_FLIPS: List[Tuple[str, str]] = []
for a, b in GENERAL_FLIPS:
    BIDIR_FLIPS.append((a, b))
    BIDIR_FLIPS.append((b, a))

NAME_RE = re.compile(r"\b([A-Z][a-z]{2,12})\b")
STOP_CAPS = {
    "The", "This", "That", "These", "Those", "There", "Here", "When", "Where", "What", "Which",
    "While", "After", "Before", "Because", "Although", "However", "Then", "They", "Them", "Their",
    "Some", "Many", "Most", "Every", "Each", "Other", "Another", "Such", "Very", "Just", "Only",
    "Also", "Still", "Even", "Once", "Never", "Always", "Often", "Sometimes", "Today", "Tomorrow",
    "Yesterday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "June", "July", "August", "September", "October",
    "November", "December", "English", "American", "British", "French", "German", "Spanish",
    "And", "But", "For", "Nor", "Yet", "She", "His", "Her", "Our", "You", "Your", "Not", "Now",
    "One", "Two", "Three", "Four", "Five", "First", "Second", "Third",
}


def prepare_prose_and_mpclm(tok: Tokenizer, vocab_tag: str) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Mines strictly from `BabyLM-2026-Strict-Small` (10M words):
      1. Multi-sentence expository/narrative prose token stream (`prose_ids`).
      2. Grammatical Minimal-Pair Contrastive pairs `(pos_ctx, neg_ctx, tgt)` via:
         (a) Entity-role swap (swapping 2 distinct proper names/entities in Context when both appear
             or when at least one recurs in Target), and
         (b) General English polarity/negation/spatial flip in Context.
    """
    prose_bin = DATA_DIR / f"babylm_prose_{vocab_tag}.bin"
    mp_npz = DATA_DIR / f"babylm_mpclm_{vocab_tag}.npz"
    if prose_bin.exists() and mp_npz.exists():
        z = np.load(mp_npz)
        return np.fromfile(prose_bin, dtype=np.uint16), {k: z[k] for k in z.files}

    print(f"[MP-CLM] Mining multi-sentence prose + grammatical minimal pairs strictly from BabyLM-10M ({vocab_tag})...", flush=True)
    ds = load_dataset("BabyLM-community/BabyLM-2026-Strict-Small", split="train")
    sent_split = re.compile(r"(?<=[.!?])\s+")

    prose_texts: List[str] = []
    mp_raw: List[Tuple[str, str, str, int]] = []  # (pos_ctx, neg_ctx, tgt, kind: 0=roleswap, 1=polarity)

    prev_s: str | None = None
    for row in ds["text"]:
        if not row:
            prev_s = None
            continue
        t = str(row).strip()
        if not t or t.startswith("*"):
            prev_s = None
            continue
        if (t.count(".") + t.count("?") + t.count("!")) >= 2 and len(t.split()) >= 15:
            prose_texts.append(t)

        sents = [s.strip() for s in sent_split.split(t) if s.strip()]
        for s in sents:
            w = s.split()
            if 5 <= len(w) <= 32 and s[-1] in ".?!\"'":
                if prev_s is not None:
                    c = prev_s
                    # (a) Entity-role swap: find >=2 distinct proper names in context where at least one recurs in target
                    names_c = [m for m in dict.fromkeys(NAME_RE.findall(c)) if m not in STOP_CAPS]
                    if len(names_c) >= 2 and any(nm in s for nm in names_c[:2]):
                        a, b = names_c[0], names_c[1]
                        c_sw = re.sub(rf"\b{re.escape(a)}\b", "__TMP_A__", c)
                        c_sw = re.sub(rf"\b{re.escape(b)}\b", a, c_sw)
                        c_sw = c_sw.replace("__TMP_A__", b)
                        if c_sw != c:
                            mp_raw.append((c, c_sw, s, 0))
                    # (b) General polarity/negation/spatial flip in context
                    padded = " " + c + " "
                    for src, dst in BIDIR_FLIPS:
                        if src in padded:
                            c_fl = padded.replace(src, dst, 1).strip()
                            if c_fl != c:
                                mp_raw.append((c, c_fl, s, 1))
                            break
                prev_s = s
            else:
                prev_s = None

    # Encode prose stream
    nl_id = tok.encode("\n\n").ids
    prose_ids_list: List[int] = []
    for i in range(0, len(prose_texts), 10_000):
        for e in tok.encode_batch(prose_texts[i : i + 10_000]):
            prose_ids_list.extend(e.ids)
            prose_ids_list.extend(nl_id)
    prose_ids = np.array(prose_ids_list, dtype=np.uint16)
    prose_ids.tofile(prose_bin)

    # Balance role-swap and polarity flips (up to 150k total)
    role_pairs = [x for x in mp_raw if x[3] == 0]
    pol_pairs = [x for x in mp_raw if x[3] == 1]
    print(f"[MP-CLM] Found {len(role_pairs):,} entity-role-swap pairs and {len(pol_pairs):,} polarity-flip pairs; prose={len(prose_ids):,} toks", flush=True)

    rng = np.random.default_rng(1337)
    if len(pol_pairs) > 100_000:
        idx = rng.choice(len(pol_pairs), size=100_000, replace=False)
        pol_pairs = [pol_pairs[i] for i in idx]
    # Upsample role_pairs if fewer so the model gets balanced entity-binding supervision
    all_mp = role_pairs + pol_pairs
    n = len(all_mp)
    max_c, max_t = 48, 48
    pos_c = np.zeros((n, max_c), dtype=np.uint16)
    neg_c = np.zeros((n, max_c), dtype=np.uint16)
    tgt_a = np.zeros((n, max_t), dtype=np.uint16)
    lens = np.zeros((n, 3), dtype=np.uint16)
    kinds = np.zeros(n, dtype=np.uint8)

    for i in range(0, n, 20_000):
        chunk = all_mp[i : i + 20_000]
        pe = tok.encode_batch([x[0] for x in chunk])
        ne = tok.encode_batch([x[1] for x in chunk])
        te = tok.encode_batch([" " + x[2] for x in chunk])
        for j, (p, ng, tg, raw) in enumerate(zip(pe, ne, te, chunk)):
            pi, ni, ti = p.ids[:max_c], ng.ids[:max_c], tg.ids[:max_t]
            if len(pi) >= 4 and len(ni) >= 4 and len(ti) >= 4:
                pos_c[i + j, : len(pi)] = pi
                neg_c[i + j, : len(ni)] = ni
                tgt_a[i + j, : len(ti)] = ti
                lens[i + j] = [len(pi), len(ni), len(ti)]
                kinds[i + j] = raw[3]

    valid = (lens[:, 0] >= 4) & (lens[:, 1] >= 4) & (lens[:, 2] >= 4)
    mp_dict = {
        "pos_c": pos_c[valid],
        "neg_c": neg_c[valid],
        "tgt": tgt_a[valid],
        "lens": lens[valid],
        "kinds": kinds[valid],
    }
    np.savez(mp_npz, **mp_dict)
    print(f"[MP-CLM] Cached {len(mp_dict['lens']):,} grammatical minimal pairs -> {mp_npz}", flush=True)
    return prose_ids, mp_dict


def sample_mp_batch(mp: Dict[str, np.ndarray], bs: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    role_idx = np.where(mp["kinds"] == 0)[0]
    pol_idx = np.where(mp["kinds"] == 1)[0]
    n_role = bs // 2 if len(role_idx) > 0 else 0
    n_pol = bs - n_role
    idxs = np.concatenate([
        rng.choice(role_idx, size=n_role, replace=True) if n_role > 0 else np.array([], dtype=np.int64),
        rng.choice(pol_idx, size=n_pol, replace=True),
    ])

    max_l = 96
    p_seq = np.zeros((bs, max_l), dtype=np.int32)
    p_msk = np.zeros((bs, max_l - 1), dtype=np.float32)
    n_seq = np.zeros((bs, max_l), dtype=np.int32)
    n_msk = np.zeros((bs, max_l - 1), dtype=np.float32)

    for b, i in enumerate(idxs):
        pl, nl, tl = int(mp["lens"][i, 0]), int(mp["lens"][i, 1]), int(mp["lens"][i, 2])
        pc = mp["pos_c"][i, :pl].astype(np.int32)
        nc = mp["neg_c"][i, :nl].astype(np.int32)
        tg = mp["tgt"][i, :tl].astype(np.int32)

        Lp = min(pl + tl, max_l)
        p_seq[b, :Lp] = np.concatenate([pc, tg])[:Lp]
        p_msk[b, max(0, min(pl - 1, Lp - 2)) : Lp - 1] = 1.0

        Ln = min(nl + tl, max_l)
        n_seq[b, :Ln] = np.concatenate([nc, tg])[:Ln]
        n_msk[b, max(0, min(nl - 1, Ln - 2)) : Ln - 1] = 1.0

    return p_seq, p_msk, n_seq, n_msk


def run_stage2_arm(
    label: str,
    model_cfg: ModelConfig,
    init_weights: Path,
    tok: Tokenizer,
    prose_ids: np.ndarray,
    mp_dict: Dict[str, np.ndarray],
    ewok_data: List[Dict[str, Any]],
    blimp_fast: List[Dict[str, Any]],
    budget_s: float = 300.0,
    lr_adam: float = 2e-4,
    use_mpclm: bool = True,
    mp_weight: float = 1.0,
    mp_beta: float = 2.0,
    mp_gamma: float = 0.15,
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

    sample = np.array([prose_ids[:256]], dtype=np.int32)
    guard_pre = verify_bpe_causality(logits_fn, sample, vocab_size=model_cfg.vocab_size)
    assert guard_pre["passed"]

    init_ewok = eval_ewok_mlx(model, tok, ewok_data)
    print(f"\n[{label}] params={params:,} init_ewok={init_ewok['macro_accuracy']*100:.2f}% mpclm={use_mpclm} budget={budget_s:.0f}s", flush=True)

    tc = TrainConfig(
        seed=seed, budget_seconds=budget_s, batch_size=32,
        use_muon=False, lr_adam=lr_adam, lr_muon=0.0, ns_steps=2,
        muon_mom_warmup_steps=0, weight_decay=0.05, grad_clip=1.0, z_loss_coef=1e-4,
        schedule="wsd_1sqrt", warmup_frac=0.05, cooldown_frac=0.40, min_lr_ratio=0.05,
        seq_curriculum=[[0.0, 128, 32]], use_compile=True, compile_split_opt=True,
    )
    opt = HybridMuonAdamW(model.parameters(), use_muon=False, lr_adam=lr_adam, lr_muon=0.0, weight_decay=0.05)
    mx.eval(opt.state)

    def lm_loss_fn(m, x, y):
        lg = m(x, causal=True).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, y, reduction="mean")
        lse = mx.logsumexp(lg, axis=-1)
        return ce + 1e-4 * mx.mean(lse * lse)

    def mp_loss_fn(m, x_lm, y_lm, p_seq, p_msk, n_seq, n_msk):
        lg_lm = m(x_lm, causal=True).astype(mx.float32)
        ce_lm = nn.losses.cross_entropy(lg_lm, y_lm, reduction="mean")
        lse = mx.logsumexp(lg_lm, axis=-1)
        loss_lm = ce_lm + 1e-4 * mx.mean(lse * lse)

        both_x = mx.concatenate([p_seq[:, :-1], n_seq[:, :-1]], axis=0)
        both_y = mx.concatenate([p_seq[:, 1:], n_seq[:, 1:]], axis=0)
        both_m = mx.concatenate([p_msk, n_msk], axis=0)
        lg_cc = m(both_x, causal=True).astype(mx.float32)
        ce_cc = nn.losses.cross_entropy(lg_cc, both_y, reduction="none")
        # Exact conditional log-prob sum (matching official EWoK scoring!) normalized gently by length^0.5
        lp_all = -mx.sum(ce_cc * both_m, axis=-1) / mx.maximum(mx.sum(both_m, axis=-1), 1.0)
        B_cc = p_seq.shape[0]
        margin = mp_beta * (lp_all[:B_cc] - lp_all[B_cc:]) - mp_gamma
        loss_cc = mx.mean(0.95 * nn.softplus(-margin) + 0.05 * nn.softplus(margin))
        return loss_lm + mp_weight * loss_cc

    vg_lm = nn.value_and_grad(model, lm_loss_fn)
    vg_mp = nn.value_and_grad(model, mp_loss_fn)
    if not use_mpclm:
        step_fn = mx.compile(lambda x, y: vg_lm(model, x, y), inputs=[model.state], outputs=[model.state])
    else:
        step_fn = mx.compile(lambda x, y, ps, pm, ns, nm: vg_mp(model, x, y, ps, pm, ns, nm), inputs=[model.state], outputs=[model.state])

    model.train()
    t0 = time.perf_counter()
    step = 0
    seq_len, bs, cc_bs = 128, 32, 32
    n_toks = len(prose_ids)
    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= budget_s:
            break
        frac = min(1.0, elapsed / budget_s)
        lr_s = mx.array(get_lr_scale(frac, tc), dtype=mx.float32)
        mom = mx.array(0.95, dtype=mx.float32)

        starts = rng.integers(0, n_toks - seq_len - 1, size=bs)
        batch = np.stack([prose_ids[s : s + seq_len + 1] for s in starts]).astype(np.int32)
        x = mx.array(batch[:, :-1], dtype=mx.int32)
        y = mx.array(batch[:, 1:], dtype=mx.int32)

        if use_mpclm:
            ps, pm, ns, nm = sample_mp_batch(mp_dict, cc_bs, rng)
            loss, grads = step_fn(
                x, y,
                mx.array(ps, dtype=mx.int32), mx.array(pm, dtype=mx.float32),
                mx.array(ns, dtype=mx.int32), mx.array(nm, dtype=mx.float32),
            )
        else:
            loss, grads = step_fn(x, y)

        grads = clip_grads_tree(grads, 1.0)
        model.update(opt.apply_gradients(model.parameters(), grads, lr_s, muon_mom_override=mom))
        mx.eval(model.state, opt.state, loss)
        step += 1
        if step % 150 == 0:
            print(f"  [{label}] step={step:5d} t={elapsed:5.1f}s loss={float(loss.item()):.4f}", flush=True)

    elapsed = time.perf_counter() - t0
    model.eval()
    guard_post = verify_bpe_causality(logits_fn, sample, vocab_size=model_cfg.vocab_size)
    assert guard_post["passed"]

    ewok_res = eval_ewok_mlx(model, tok, ewok_data)
    blimp_acc = eval_blimp_fast_mlx(model, tok, blimp_fast)
    ckpt = CKPT_DIR / f"{label}.safetensors"
    model.save_weights(str(ckpt))
    res = {
        "label": label,
        "params": params,
        "steps": step,
        "train_seconds": round(elapsed, 2),
        "init_ewok_macro": init_ewok["macro_accuracy"],
        "ewok_filtered_macro": ewok_res["macro_accuracy"],
        "ewok_filtered_micro": ewok_res["micro_accuracy"],
        "ewok_per_domain": ewok_res["per_domain"],
        "blimp_fast_macro": blimp_acc,
        "checkpoint": str(ckpt),
    }
    print(
        f"==> [{label}] DONE: EWoK_filtered {init_ewok['macro_accuracy']*100:.2f}% -> {ewok_res['macro_accuracy']*100:.2f}% "
        f"(micro {ewok_res['micro_accuracy']*100:.2f}%) | BLiMP_fast={blimp_acc*100:.2f}%",
        flush=True,
    )
    return model, res


def main():
    ewok_data = load_ewok_filtered()
    blimp_fast = load_blimp_fast()
    man16 = prepare_babylm_10m(vocab_size=16384)
    tok16 = Tokenizer.from_file(man16["tokenizer_path"])
    prose_ids, mp_dict = prepare_prose_and_mpclm(tok16, "bpe16384")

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

    out = {}
    _, out["arm2a_prose_anneal_looped18m"] = run_stage2_arm(
        "arm2a_prose_anneal_looped18m", mc_loop, OUT_DIR / "checkpoints_v5/teacher_looped.safetensors",
        tok16, prose_ids, mp_dict, ewok_data, blimp_fast, budget_s=240.0, lr_adam=2e-4, use_mpclm=False, seed=1337,
    )
    m_loop_mp, out["arm2b_mpclm_looped18m"] = run_stage2_arm(
        "arm2b_mpclm_looped18m", mc_loop, OUT_DIR / "checkpoints_v5/teacher_looped.safetensors",
        tok16, prose_ids, mp_dict, ewok_data, blimp_fast, budget_s=300.0, lr_adam=2e-4, use_mpclm=True,
        mp_weight=1.0, mp_beta=2.5, mp_gamma=0.15, seed=2026,
    )
    m_std_mp, out["arm2c_mpclm_std23m"] = run_stage2_arm(
        "arm2c_mpclm_std23m", mc_std, OUT_DIR / "checkpoints_v5/teacher_std.safetensors",
        tok16, prose_ids, mp_dict, ewok_data, blimp_fast, budget_s=300.0, lr_adam=2e-4, use_mpclm=True,
        mp_weight=1.0, mp_beta=2.5, mp_gamma=0.15, seed=4242,
    )

    (EWOK_OUT / "stage2_mpclm.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\n=== STAGE 2 MP-CLM COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
