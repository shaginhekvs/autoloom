"""
AutoLoom Strictly-10M (`BabyLM-2026-Strict-Small`) EWoK Campaign — Stage D: Converged v4 Diverse Architectures
==============================================================================================================
HARD CONSTRAINTS (100% ENFORCED):
  - Data: STRICTLY `BabyLM-community/BabyLM-2026-Strict-Small` (10,000,000 words ONLY).
    Zero external data, zero 100M data, zero EWoK data, zero external pretrained weights.

Motivation from Stage C (`stageC_strict10m_summary.json`):
  - `s1_mtp_diffattn_strict10m` (16.92M, DiffAttn + MTP + Tied V=8,192) ALREADY hit 57.79% on
    `material-dynamics` and lifted the 10M ensemble to 52.38% (+0.44 pp) after ONLY 1.09 epochs!
  - Stage D trains TWO converged AutoLoom v4 architectures strictly on BabyLM-10M (3,600s each):
      1. `d1_mtp_diffattn_6ep` (16.92M): Continues `s1_mtp_diffattn_strict10m` to ~5.5 epochs
         strictly on BabyLM-10M (50% full -> 50% multi-sentence 10M prose, Weight EMA 0.995).
      2. `d2_deltanet_strict10m` (17.5M): From-scratch AutoLoom v4 Gated DeltaNet 3:1 Hybrid
         (tied V=8,192, seq_len=256, dropout=0.15, Weight EMA 0.995) strictly on BabyLM-10M.
  - Then evaluates the 100% Strictly-10M 4-Architecture AutoLoom v4 Ensemble
    (`DiffAttn+MTP` + `Gated DeltaNet 3:1` + `Looped 1+1x4+1` + `Std Hybrid 6L`) on official
    `ewok_filtered` (7,618 pairs) + `blimp_fast`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
BABYLM_EVAL = Path("/tmp/babylm-eval/strict")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BABYLM_EVAL))

from benchmarks.bench_babylm_strict_small import DATA_DIR, OUT_DIR, prepare_babylm_10m
from benchmarks.evolve_babylm_ewok_57 import load_blimp_fast, load_ewok_filtered
from benchmarks.evolve_babylm_ewok_stage2 import prepare_prose_and_mpclm
from benchmarks.evolve_strict_small_amlm_stageB import eval_scores_ewok, score_causal_raw_ewok
from benchmarks.evolve_strict_small_mtp_prose import STAGE_C_OUT, run_strict10m_arm
from candidates.mlx_architectures import ByteLM, ModelConfig, get_mx_dtype

STAGE_D_OUT = OUT_DIR / "strict_small_stageD"
STAGE_D_OUT.mkdir(parents=True, exist_ok=True)


def main():
    ewok_data = load_ewok_filtered()
    blimp_fast = load_blimp_fast()

    man8 = prepare_babylm_10m(vocab_size=8192)
    tok8 = Tokenizer.from_file(man8["tokenizer_path"])
    ids8_full = np.fromfile(DATA_DIR / "babylm_train_bpe8192.bin", dtype=np.uint16)
    ids8_prose, _ = prepare_prose_and_mpclm(tok8, "bpe8192")

    tok16 = Tokenizer.from_file(str(DATA_DIR / "babylm_bpe16384.json"))

    # 1. Converge DiffAttn + MTP + Tied V=8,192 strictly on BabyLM-10M (3,600s -> ~5.5 total epochs)
    mc_d1 = ModelConfig(
        arch_type="standard", vocab_size=8192, d_model=384, n_layer=6, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="swiglu", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=True, logit_cap=30.0, use_conv=False, diff_attn=True, mtp_head=True,
        value_residual=True, x0_residual=True, unet_skips=True, dropout=0.15, dtype="bfloat16",
    )
    m_d1, r_d1 = run_strict10m_arm(
        "d1_mtp_diffattn_strict10m_1h", mc_d1, tok8, ids8_full, ids8_prose, ewok_data, blimp_fast,
        init_weights=STAGE_C_OUT / "checkpoints/s1_mtp_diffattn_strict10m.safetensors",
        budget_s=3600.0, seq_len=256, bs=32, lr_adam=2e-3, lr_muon=0.015,
        use_muon=True, use_mtp=True, prose_only=False, seed=1337,
    )

    # 2. From-scratch AutoLoom v4 Gated DeltaNet 3:1 Hybrid + Tied V=8,192 strictly on BabyLM-10M (3,600s)
    mc_d2 = ModelConfig(
        arch_type="standard", vocab_size=8192, d_model=384, n_layer=6, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="swiglu", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=True, logit_cap=30.0, use_conv=False, diff_attn=False, deltanet_ratio=3,
        value_residual=True, x0_residual=True, unet_skips=True, dropout=0.15, dtype="bfloat16",
    )
    m_d2, r_d2 = run_strict10m_arm(
        "d2_deltanet31_strict10m_1h", mc_d2, tok8, ids8_full, ids8_prose, ewok_data, blimp_fast,
        init_weights=None,
        budget_s=3600.0, seq_len=256, bs=32, lr_adam=2.5e-3, lr_muon=0.02,
        use_muon=True, use_mtp=False, prose_only=False, seed=2026,
    )

    # 3. Load our best strictly-10M Looped (52.03%) & Std (52.07%) checkpoints and score 4-Architecture Ensemble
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
    m_loop.load_weights(str(STAGE_C_OUT / "checkpoints/s2_prose_ema_looped18m.safetensors")); m_loop.eval()
    m_std = ByteLM(mc_std); m_std.set_dtype(get_mx_dtype("bfloat16"))
    m_std.load_weights(str(STAGE_C_OUT / "checkpoints/s3_prose_ema_std23m.safetensors")); m_std.eval()
    mx.eval(m_loop.parameters(), m_std.parameters())

    def znorm(a):
        return (a - a.mean()) / (a.std() + 1e-6)

    s_d1 = score_causal_raw_ewok(m_d1, tok8, ewok_data)
    s_d2 = score_causal_raw_ewok(m_d2, tok8, ewok_data)
    s_lp = score_causal_raw_ewok(m_loop, tok16, ewok_data)
    s_st = score_causal_raw_ewok(m_std, tok16, ewok_data)

    ens4 = eval_scores_ewok(ewok_data, znorm(s_d1) + znorm(s_d2) + znorm(s_lp) + znorm(s_st))
    print(f"\n==> [STRICT-SMALL 10M ONLY 4-Arch Ensemble (DiffAttn+MTP + DeltaNet + Looped + Std)] EWoK_filtered={ens4['macro_accuracy']*100:.2f}% (micro {ens4['micro_accuracy']*100:.2f}%)", flush=True)

    out = {
        "track": "BabyLM-2026-Strict-Small (10M words ONLY)",
        "d1_mtp_diffattn_strict10m_1h": r_d1,
        "d2_deltanet31_strict10m_1h": r_d2,
        "ensemble4_strict10m": ens4,
    }
    (STAGE_D_OUT / "stageD_strict10m_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print("=== STAGE D STRICT-SMALL 10M COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
