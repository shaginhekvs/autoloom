"""
Experiment B — Controlled 4-Way Nathan Lambert (2025-2026) RLVR Algorithm Comparison + Weight-Space Souping.

Part 1 (Track 1 — TinyStoriesInstruct, 6.83M from-scratch SFT checkpoint):
  Compares 4 frontier on-policy RLVR algorithms at equal 360 s wall-clock budget:
    1. GRPO    (Shao et al., 2024)
    2. Dr. GRPO (Liu et al., 2025 — removes std-norm & length-norm biases)
    3. DAPO    (Yu et al., 2025 — Clip-Higher [0.20, 0.28] + Dynamic Sampling + Token Loss + low KL)
    4. GSPO    (Zheng et al., 2025 — Sequence-Level Geometric-Mean Importance Ratio)
  Plus Arm 5: Weight-Space Model Souping (Lambert / Tulu 3 / Olmo 2) merging the top checkpoints
  in weight space with ZERO extra inference parameters or latency.

Part 2 (Track 2 — UltraFeedback, 17.90M from-scratch Looped BabyLM checkpoints):
  Evaluates Weight-Space Model Souping over our diverse LS-SimPO checkpoints (v3, v4, v6),
  selecting soup weights strictly on `dev_prefs` and evaluating ONCE on sealed `test_prefs`.
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, Any, List

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype
from candidates.mlx_optimizers import HybridMuonAdamW
from candidates.run_mlx_trial import clip_grads_tree
from harness.run_bpe_horizon import verify_bpe_causality
from posttrain.rlhf_algorithms import compute_advantages, rlvr_policy_loss, weight_soup
from posttrain.evolve_tinystories_instruct_grpo import (
    generate_batch_mlx,
    eval_autoloom_ts_instruct,
    ngram_repetition_ratio,
)
from posttrain.evolve_ultrafeedback_simpo import eval_autoloom_ultrafeedback

OUT_DIR = ROOT / "research" / "posttrain-benchmarks" / "lambert_rlvr_suite"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TS_DIR = ROOT / "research" / "posttrain-benchmarks" / "tinystories_instruct"
UF_DIR = ROOT / "research" / "posttrain-benchmarks" / "ultrafeedback"
DATA_DIR = ROOT / "data" / "posttrain"


def run_rlvr_arm(
    algo: str,
    mc: ModelConfig,
    sft_ckpt: Path,
    tok: Tokenizer,
    sft_ids_all: np.ndarray,
    sft_mask_all: np.ndarray,
    prompts_pool: List[Dict[str, Any]],
    val_examples: List[Dict[str, Any]],
    eos_id: int,
    budget_s: float = 360.0,
) -> Dict[str, Any]:
    mx.random.seed(1337)
    np.random.seed(1337)
    rng = np.random.default_rng(1337)

    model = ByteLM(mc); model.set_dtype(get_mx_dtype(mc.dtype))
    model.load_weights(str(sft_ckpt))
    ref_model = ByteLM(mc); ref_model.set_dtype(get_mx_dtype(mc.dtype))
    ref_model.load_weights(str(sft_ckpt)); ref_model.eval()
    mx.eval(model.parameters(), ref_model.parameters())

    kl_coef = 0.01 if algo == "dapo" else 0.03
    sft_coef = 0.12
    opt = HybridMuonAdamW(model.parameters(), use_muon=True, lr_adam=1.5e-4, lr_muon=1.2e-3, ns_steps=2, weight_decay=0.01)
    mx.eval(opt.state)

    def loss_fn(m, roll_ids, roll_msk, advs, old_lp, ref_lp, sft_ids, sft_msk):
        return rlvr_policy_loss(
            m, roll_ids, roll_msk, advs, old_lp, ref_lp,
            sft_ids=sft_ids, sft_mask=sft_msk, algo=algo,
            eps_low=0.20, eps_high=0.28, kl_coef=kl_coef, sft_coef=sft_coef, max_gen_len=140.0,
        )

    vg = nn.value_and_grad(model, loss_fn)

    N_p = len(prompts_pool)
    N_sft = len(sft_ids_all)
    B_p, G = 4, 6
    elapsed, steps, rollouts, skipped_groups = 0.0, 0, 0, 0
    marks = [120.0, 240.0, 360.0]
    mi = 0
    curve = []
    best_acc = 0.0
    best_ckpt = OUT_DIR / f"ts_{algo}_best.safetensors"
    model.save_weights(str(best_ckpt))

    while elapsed < budget_s:
        t0 = time.perf_counter()
        p_idxs = rng.integers(0, N_p, size=B_p)
        chosen_p = [prompts_pool[int(i)] for i in p_idxs]
        flat_p = [p["p_ids"] for p in chosen_p for _ in range(G)]

        gens = generate_batch_mlx(model, flat_p, max_new_tokens=140, eos_id=eos_id, temperature=0.85)
        rewards, seqs, p_lens = [], [], []
        for idx_r, g_ids in enumerate(gens):
            p_obj = chosen_p[idx_r // G]
            txt = tok.decode(g_ids).lower()
            hits = sum(1 for w in p_obj["words"] if re.search(r"\b" + re.escape(w), txt))
            recall = hits / max(1, len(p_obj["words"]))
            all_w = 1.0 if hits == len(p_obj["words"]) else 0.0
            n_words = len(txt.split())
            len_ok = 1.0 if 35 <= n_words <= 220 else 0.0
            rep = ngram_repetition_ratio(txt, 4)
            r = 0.45 * recall + 0.55 * all_w + 0.10 * len_ok - 0.60 * max(0.0, rep - 0.15)
            rewards.append(r)
            seqs.append((p_obj["p_ids"] + g_ids + [eos_id])[:320])
            p_lens.append(len(p_obj["p_ids"]))

        rew_arr = np.array(rewards, dtype=np.float32).reshape(B_p, G)
        adv_flat, keep_mask = compute_advantages(rew_arr, algo=algo)
        kept_idx = np.where(keep_mask)[0]
        skipped_groups += int((B_p * G - len(kept_idx)) // G)

        if len(kept_idx) > 0:
            sel_seqs = [seqs[i] for i in kept_idx]
            sel_pl = [p_lens[i] for i in kept_idx]
            sel_adv = adv_flat[kept_idx]
            max_l = max(len(s) for s in sel_seqs)
            r_ids_np = np.full((len(sel_seqs), max_l), eos_id, dtype=np.int32)
            r_msk_np = np.zeros((len(sel_seqs), max_l - 1), dtype=np.float32)
            for i, (seq, pl) in enumerate(zip(sel_seqs, sel_pl)):
                r_ids_np[i, : len(seq)] = seq
                if len(seq) > pl:
                    r_msk_np[i, pl - 1 : len(seq) - 1] = 1.0

            roll_ids = mx.array(r_ids_np, dtype=mx.int32)
            roll_msk = mx.array(r_msk_np, dtype=mx.float32)
            advs = mx.array(sel_adv, dtype=mx.float32)

            # Old policy logp (before update) & reference logp
            model.eval()
            old_lg = model(roll_ids[:, :-1], causal=True).astype(mx.float32)
            old_lp = mx.stop_gradient(mx.take_along_axis(old_lg - mx.logsumexp(old_lg, axis=-1, keepdims=True), roll_ids[:, 1:, None], axis=-1).squeeze(-1))
            ref_lg = ref_model(roll_ids[:, :-1], causal=True).astype(mx.float32)
            ref_lp = mx.stop_gradient(mx.take_along_axis(ref_lg - mx.logsumexp(ref_lg, axis=-1, keepdims=True), roll_ids[:, 1:, None], axis=-1).squeeze(-1))

            s_idx = rng.integers(0, N_sft, size=16)
            sft_ids = mx.array(sft_ids_all[s_idx], dtype=mx.int32)
            sft_msk = mx.array(sft_mask_all[s_idx], dtype=mx.float32)

            model.train()
            # 2 PPO/GRPO inner epochs on the same on-policy batch for DAPO/GSPO/GRPO sample efficiency!
            frac = min(1.0, elapsed / budget_s)
            lr_s = 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * frac))
            for _ in range(2):
                l, g = vg(model, roll_ids, roll_msk, advs, old_lp, ref_lp, sft_ids, sft_msk)
                g = clip_grads_tree(g, 1.0)
                model.update(opt.apply_gradients(model.parameters(), g, mx.array(lr_s, dtype=mx.float32)))
                mx.eval(l, model.state, opt.state)

        elapsed += time.perf_counter() - t0
        steps += 1
        rollouts += B_p * G

        if mi < len(marks) and elapsed >= marks[mi]:
            ev = eval_autoloom_ts_instruct(model, tok, val_examples, n_gen=100, eos_id=eos_id)
            curve.append({"t": round(elapsed, 1), "steps": steps, "rollouts": rollouts, "mean_r": round(float(rew_arr.mean()), 3), **ev})
            mark = ""
            if ev["exact_all_words_acc"] >= best_acc:
                best_acc = ev["exact_all_words_acc"]
                model.save_weights(str(best_ckpt))
                mark = " *BEST*"
            print(f"[RLVR:{algo.upper():7s}] t={elapsed:5.1f}s step={steps:3d} skip_grp={skipped_groups:2d} | "
                  f"all_words={ev['exact_all_words_acc']*100:5.1f}% recall={ev['per_word_recall']*100:5.1f}% "
                  f"bpb={ev['response_bpb']:.4f} 4g_rep={ev['mean_4gram_rep']:.3f}{mark}", flush=True)
            while mi < len(marks) and elapsed >= marks[mi]:
                mi += 1

    model.load_weights(str(best_ckpt)); model.eval(); mx.eval(model.parameters())
    sample = sft_ids_all[:1, :128]
    guard = verify_bpe_causality(lambda arr: np.array(model(mx.array(arr, dtype=mx.int32), causal=True).astype(mx.float32)), sample, vocab_size=mc.vocab_size)
    assert guard["passed"]
    final_ev = eval_autoloom_ts_instruct(model, tok, val_examples, n_gen=100, eos_id=eos_id)
    res = {
        "algo": algo, "seconds": round(elapsed, 1), "steps": steps, "rollouts": rollouts,
        "skipped_zero_var_groups": skipped_groups, "causal_guard": guard,
        "best_eval": final_ev, "checkpoint": str(best_ckpt.relative_to(ROOT)), "curve": curve,
    }
    (OUT_DIR / f"ts_{algo}.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def main():
    # =========================================================================
    # PART 1: Track 1 (TinyStoriesInstruct) 4-Way Lambert RLVR + Weight Soup
    # =========================================================================
    tok = Tokenizer.from_file(str(ROOT / "data/tinystories_hf/ts_hf_bpe4096.json"))
    eos_id = tok.token_to_id("<|endoftext|>") or 0
    val_examples = json.loads((DATA_DIR / "ts_instruct_val_256.json").read_text())
    prompts_pool = json.loads((DATA_DIR / "ts_instruct_train_prompts.json").read_text())
    d_sft = np.load(DATA_DIR / "ts_instruct_train_bpe4k_L384.npz")
    sft_ids_all, sft_mask_all = d_sft["ids"], d_sft["mask"]

    mc_ts = ModelConfig(
        arch_type="standard", vocab_size=4096, d_model=256, n_layer=6, n_head=4, n_kv_head=4,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        value_residual=True, x0_residual=True, dropout=0.0, dtype="bfloat16",
    )
    sft_ckpt = TS_DIR / "stage2_sft.safetensors"

    arms = {}
    for algo in ("grpo", "dr_grpo", "dapo", "gspo"):
        print(f"\n--- Running Lambert RLVR Arm: {algo.upper()} (360s) ---", flush=True)
        arms[algo] = run_rlvr_arm(algo, mc_ts, sft_ckpt, tok, sft_ids_all, sft_mask_all, prompts_pool, val_examples, eos_id, budget_s=360.0)

    # Weight-Space Model Soup over top 3 RLVR checkpoints (zero extra inference cost!)
    ranked = sorted(arms.values(), key=lambda x: x["best_eval"]["exact_all_words_acc"], reverse=True)
    top3_paths = [ROOT / r["checkpoint"] for r in ranked[:3]]
    souped_w = weight_soup([mx.load(str(p)) for p in top3_paths])
    soup_ckpt = OUT_DIR / "ts_rlvr_weight_soup.safetensors"
    mx.save_safetensors(str(soup_ckpt), souped_w)
    m_soup = ByteLM(mc_ts); m_soup.set_dtype(get_mx_dtype("bfloat16")); m_soup.load_weights(str(soup_ckpt)); m_soup.eval(); mx.eval(m_soup.parameters())
    soup_ev = eval_autoloom_ts_instruct(m_soup, tok, val_examples, n_gen=100, eos_id=eos_id)
    print(f"\n[RLVR:WEIGHT_SOUP (top-3: {[r['algo'] for r in ranked[:3]]})] "
          f"all_words={soup_ev['exact_all_words_acc']*100:.1f}% recall={soup_ev['per_word_recall']*100:.1f}% "
          f"bpb={soup_ev['response_bpb']:.4f} 4g_rep={soup_ev['mean_4gram_rep']:.3f}", flush=True)

    # =========================================================================
    # PART 2: Track 2 (UltraFeedback) Weight-Space Model Souping (17.90M Looped)
    # =========================================================================
    tok_uf = Tokenizer.from_file(str(ROOT / "data/babylm_10m/babylm_bpe16384.json"))
    dev_pairs = json.loads((DATA_DIR / "uf_dev_500.json").read_text())
    test_pairs = json.loads((DATA_DIR / "ultrafeedback_test_500.json").read_text())
    mc_uf = ModelConfig(
        arch_type="looped", vocab_size=16384, d_model=384, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False,
        conv_in_core=True, value_residual=True, x0_residual=True,
        n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
        loop_input_inject=True, loop_step_emb=True, dropout=0.15, dtype="bfloat16",
    )
    ck_v3 = mx.load(str(UF_DIR / "v3_looped_18M_ls_simpo_600s_best.safetensors"))
    ck_v4 = mx.load(str(UF_DIR / "v4_looped_18M_L384_ema_1200s_best.safetensors"))
    ck_v6 = mx.load(str(UF_DIR / "v6_looped_18M_clean_fresh_L384_720s_best.safetensors"))

    # Select best soup weights strictly on dev_prefs (zero test leakage!)
    candidates_w = [
        ("v4_only", [0.0, 1.0, 0.0]),
        ("soup_equal_v3_v4_v6", [1/3, 1/3, 1/3]),
        ("soup_v4_v6_60_40", [0.0, 0.6, 0.4]),
        ("soup_v3_v4_v6_20_50_30", [0.2, 0.5, 0.3]),
    ]
    best_dev, best_name, best_w_dict = -1.0, "", None
    dev_results = {}
    m_uf = ByteLM(mc_uf); m_uf.set_dtype(get_mx_dtype("bfloat16"))
    for name, wts in candidates_w:
        sw = weight_soup([ck_v3, ck_v4, ck_v6], wts)
        tmp_p = OUT_DIR / f"uf_{name}.safetensors"
        mx.save_safetensors(str(tmp_p), sw)
        m_uf.load_weights(str(tmp_p)); m_uf.eval(); mx.eval(m_uf.parameters())
        ev_d = eval_autoloom_ultrafeedback(m_uf, tok_uf, dev_pairs)
        dev_results[name] = ev_d
        print(f"[UF-SOUP DEV] {name:24s} -> DevPrefAcc={ev_d['pref_acc_length_norm']*100:.2f}% margin={ev_d['mean_logp_margin']:+.4f}", flush=True)
        if ev_d["pref_acc_length_norm"] > best_dev:
            best_dev, best_name, best_w_dict = ev_d["pref_acc_length_norm"], name, tmp_p

    m_uf.load_weights(str(best_w_dict)); m_uf.eval(); mx.eval(m_uf.parameters())
    uf_test_ev = eval_autoloom_ultrafeedback(m_uf, tok_uf, test_pairs)
    print(f"[UF-SOUP SEALED TEST] Selected={best_name} (Dev {best_dev*100:.2f}%) -> "
          f"Sealed Test={uf_test_ev['pref_acc_length_norm']*100:.2f}% margin={uf_test_ev['mean_logp_margin']:+.4f}", flush=True)

    summary = {
        "track1_lambert_rlvr": arms,
        "track1_weight_soup": {"members": [r["algo"] for r in ranked[:3]], "eval": soup_ev},
        "track2_uf_weight_soup": {
            "dev_selection": dev_results,
            "selected_name": best_name,
            "sealed_test_eval": uf_test_ev,
        },
    }
    (OUT_DIR / "summary_lambert_rlvr.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== NATHAN LAMBERT RLVR SUITE + WEIGHT SOUP COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
