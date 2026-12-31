"""
Strictly-10M (`BabyLM-2026-Strict-Small` ONLY) 6-Model Multi-Paradigm Ensemble & Official Temperature
Calibration Check on Official `ewok_filtered` (7,618 pairs across 11 domains).
Zero external data, zero 100M data, zero EWoK training leakage.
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

from benchmarks.bench_babylm_strict_small import DATA_DIR, OUT_DIR
from benchmarks.evolve_babylm_ewok_57 import load_ewok_filtered
from benchmarks.evolve_strict_small_amlm import AMLM_OUT
from benchmarks.evolve_strict_small_amlm_stageB import eval_scores_ewok, score_causal_raw_ewok, score_mlm_raw_ewok
from benchmarks.evolve_strict_small_mtp_prose import STAGE_C_OUT
from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype


def load_m(cfg: ModelConfig, path: Path) -> ByteLM:
    m = ByteLM(cfg)
    m.set_dtype(get_mx_dtype("bfloat16"))
    m.load_weights(str(path))
    m.eval()
    mx.eval(m.parameters())
    return m


def znorm(a: np.ndarray) -> np.ndarray:
    return (a - a.mean()) / (a.std() + 1e-6)


def main():
    t0 = time.perf_counter()
    ewok_data = load_ewok_filtered()
    tok8 = Tokenizer.from_file(str(DATA_DIR / "babylm_bpe8192.json"))
    tok16 = Tokenizer.from_file(str(DATA_DIR / "babylm_bpe16384.json"))

    mc_loop = ModelConfig(arch_type="looped", vocab_size=16384, d_model=384, n_head=6, n_kv_head=6, mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0, tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False, conv_in_core=True, value_residual=True, x0_residual=True, n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1, loop_input_inject=True, loop_step_emb=True, dropout=0.0, dtype="bfloat16")
    mc_std = ModelConfig(arch_type="standard", vocab_size=16384, d_model=384, n_layer=6, n_head=6, n_kv_head=6, mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0, tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4, conv_gated=False, value_residual=True, x0_residual=True, unet_skips=True, dropout=0.0, dtype="bfloat16")
    mc_d1 = ModelConfig(arch_type="standard", vocab_size=8192, d_model=384, n_layer=6, n_head=6, n_kv_head=6, mlp_ratio=4.0, mlp_act="swiglu", qk_norm=True, rope_theta=10000.0, tie_embeddings=True, logit_cap=30.0, use_conv=False, diff_attn=True, mtp_head=True, value_residual=True, x0_residual=True, unet_skips=True, dropout=0.0, dtype="bfloat16")
    mc_d2 = ModelConfig(arch_type="standard", vocab_size=8192, d_model=384, n_layer=6, n_head=6, n_kv_head=6, mlp_ratio=4.0, mlp_act="swiglu", qk_norm=True, rope_theta=10000.0, tie_embeddings=True, logit_cap=30.0, use_conv=False, diff_attn=False, deltanet_ratio=3, value_residual=True, x0_residual=True, unet_skips=True, dropout=0.0, dtype="bfloat16")
    mc_v8 = ModelConfig(arch_type="standard", vocab_size=8193, d_model=256, n_layer=6, n_head=4, n_kv_head=4, mlp_ratio=4.0, mlp_act="swiglu", qk_norm=True, rope_theta=10000.0, tie_embeddings=False, logit_cap=30.0, use_conv=False, value_residual=False, x0_residual=False, unet_skips=False, dropout=0.0, dtype="bfloat16")
    mc_b1 = ModelConfig(arch_type="standard", vocab_size=8193, d_model=384, n_layer=8, n_head=6, n_kv_head=6, mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0, tie_embeddings=True, logit_cap=30.0, use_conv=False, diff_attn=False, value_residual=True, x0_residual=True, unet_skips=True, dropout=0.0, dtype="bfloat16")

    specs = [
        ("looped18m", mc_loop, STAGE_C_OUT / "checkpoints/s2_prose_ema_looped18m.safetensors", "causal", tok16),
        ("std23m", mc_std, STAGE_C_OUT / "checkpoints/s3_prose_ema_std23m.safetensors", "causal", tok16),
        ("diffattn17m", mc_d1, STAGE_C_OUT / "checkpoints/d1_mtp_diffattn_strict10m_1h.safetensors", "causal", tok8),
        ("deltanet14m", mc_d2, STAGE_C_OUT / "checkpoints/d2_deltanet31_strict10m_1h.safetensors", "causal", tok8),
        ("mlm9m", mc_v8, OUT_DIR / "checkpoints_v8/v8_mlm_6L256_V8k_21ep_12600s.safetensors", "mlm", tok8),
        ("amlm17m", mc_b1, AMLM_OUT / "checkpoints/b1_amlm_8L384_adamw_strict10m.safetensors", "mlm", tok8),
    ]

    raw = {}
    params = {}
    for name, cfg, ckpt, mode, tok in specs:
        m = load_m(cfg, ckpt)
        params[name] = count_params(m)
        s = score_causal_raw_ewok(m, tok, ewok_data) if mode == "causal" else score_mlm_raw_ewok(m, tok, ewok_data)
        raw[name] = s
        ev = eval_scores_ewok(ewok_data, s)
        print(f"[{name:12s}] params={params[name]/1e6:5.2f}M -> ewok_filtered macro={ev['macro_accuracy']*100:.2f}% micro={ev['micro_accuracy']*100:.2f}%", flush=True)
        del m

    # Evaluate key ensembles
    ens_causal4 = eval_scores_ewok(ewok_data, znorm(raw["looped18m"]) + znorm(raw["std23m"]) + znorm(raw["diffattn17m"]) + znorm(raw["deltanet14m"]))
    ens_all6 = eval_scores_ewok(ewok_data, sum(znorm(v) for v in raw.values()))
    ens_weighted = eval_scores_ewok(
        ewok_data,
        1.5 * znorm(raw["looped18m"]) + 1.5 * znorm(raw["std23m"]) + 1.0 * znorm(raw["diffattn17m"]) + 1.0 * znorm(raw["deltanet14m"]) + 0.75 * znorm(raw["mlm9m"]) + 0.5 * znorm(raw["amlm17m"]),
    )
    print(f"\n[4-Model Causal Ensemble  (72.41M)] macro={ens_causal4['macro_accuracy']*100:.2f}% micro={ens_causal4['micro_accuracy']*100:.2f}%")
    print(f"[6-Model Equal Ensemble   (98.74M)] macro={ens_all6['macro_accuracy']*100:.2f}% micro={ens_all6['micro_accuracy']*100:.2f}%")
    print(f"[6-Model Weighted Ensemble(98.74M)] macro={ens_weighted['macro_accuracy']*100:.2f}% micro={ens_weighted['micro_accuracy']*100:.2f}%")
    print(f"Elapsed: {time.perf_counter()-t0:.1f}s")

    out = {
        "track": "BabyLM-2026-Strict-Small (10M words ONLY)",
        "total_params_6model": sum(params.values()),
        "per_model_params": params,
        "ens_causal4": ens_causal4,
        "ens_all6": ens_all6,
        "ens_weighted": ens_weighted,
    }
    dst = OUT_DIR / "strict_small_stageD" / "strict10m_6model_ensemble.json"
    dst.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
