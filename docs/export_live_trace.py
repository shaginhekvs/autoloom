"""
Export 100% REAL forward-pass telemetry (attention matrices across 6 heads, per-loop logit-lens
next-token distributions, learned alpha_r / x0 scalars, ReLU^2 sparsity, and hidden-state norms)
from our actual trained AutoLoom `strict100m_looped18m.safetensors` (17.90M Looped 1+1x4+1)
checkpoint for the interactive Transformer-Explainer visualization on `docs/index.html`.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from candidates.mlx_architectures import ByteLM, ModelConfig, count_params, get_mx_dtype

PROMPTS = [
    {
        "id": "ewok",
        "label": "EWoK World Knowledge",
        "text": "The magnet is moving closer to the knife. The knife is",
    },
    {
        "id": "blimp",
        "label": "BLiMP Syntax",
        "text": "The dogs that the young boy saw in the park",
    },
    {
        "id": "story",
        "label": "TinyStories Narrative",
        "text": "Once upon a time, a little fox found a shiny",
    },
    {
        "id": "science",
        "label": "Physical Reasoning",
        "text": "When ice is placed in warm water, it begins to",
    },
]


def run_block_with_telemetry(blk, x, v0=None):
    """Run one TransformerBlock and extract exact 6-head causal attention weights + ReLU^2 sparsity."""
    h_in = blk.norm1(x)
    conv = getattr(blk, "conv", None)
    if conv is not None:
        h_conv = h_in + conv(h_in)
    else:
        h_conv = h_in

    attn = blk.attn
    B, T, C = h_conv.shape
    q = attn.wq(h_conv).reshape(B, T, attn.n_head, attn.head_dim).transpose(0, 2, 1, 3)
    k = attn.wk(h_conv).reshape(B, T, attn.n_kv_head, attn.head_dim).transpose(0, 2, 1, 3)
    v = attn.wv(h_conv).reshape(B, T, attn.n_kv_head, attn.head_dim).transpose(0, 2, 1, 3)
    v_first = v
    if attn.use_v_res and v0 is not None:
        lam = mx.sigmoid(attn.v_lambda).astype(v.dtype)
        v = (1.0 - lam) * v + lam * v0
        v_lam_val = float(lam.item())
    else:
        v_lam_val = 0.0

    if attn.qk_norm:
        q = mx.fast.rms_norm(q, attn.q_norm_w.astype(q.dtype), 1e-6)
        k = mx.fast.rms_norm(k, attn.k_norm_w.astype(k.dtype), 1e-6)
    q = mx.fast.rope(q, attn.head_dim, traditional=False, base=attn.rope_theta, scale=1.0, offset=0)
    k = mx.fast.rope(k, attn.head_dim, traditional=False, base=attn.rope_theta, scale=1.0, offset=0)

    # Explicit causal attention weights (B, H, T, T) in float32 for exact inspection
    scale = 1.0 / math.sqrt(attn.head_dim)
    scores = (q.astype(mx.float32) @ k.astype(mx.float32).transpose(0, 1, 3, 2)) * scale
    mask = mx.triu(mx.full((T, T), -1e9, dtype=mx.float32), k=1)
    weights = mx.softmax(scores + mask[None, None, :, :], axis=-1)  # (1, 6, T, T)
    out = (weights.astype(v.dtype) @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
    x = x + attn.wo(out)

    # MLP with ReLU^2 sparsity measurement
    h_mlp_in = blk.norm2(x)
    h_act = nn.relu(blk.mlp.w1(h_mlp_in))
    h_act = h_act * h_act
    sparsity = float(mx.mean((h_act == 0).astype(mx.float32)).item())
    x = x + blk.mlp.w3(h_act)

    mx.eval(x, weights, v_first)
    # Round attention weights to 3 decimals for compact JSON
    w_np = np.round(np.array(weights[0]), 3).tolist()
    h_norm = [round(float(v), 2) for v in np.array(mx.sqrt(mx.mean(x[0].astype(mx.float32) ** 2, axis=-1)))]
    return x, v_first, w_np, round(sparsity, 4), round(v_lam_val, 3), h_norm


def project_logit_lens(model: ByteLM, x: mx.array, tok: Tokenizer, top_k: int = 8):
    h = model.norm_f(x)
    logits = model.lm_head(h)
    cap = model.cfg.logit_cap
    if cap and cap > 0.0:
        logits = cap * mx.tanh(logits / cap)
    last = logits[0, -1].astype(mx.float32)
    mx.eval(last)
    arr = np.array(last)
    top_idx = np.argsort(arr)[-top_k:][::-1]
    out = []
    for tid in top_idx:
        raw_s = tok.decode([int(tid)])
        disp = raw_s.replace("\n", "\\n")
        if not disp:
            disp = f"<{tid}>"
        out.append({"id": int(tid), "token": disp, "logit": round(float(arr[tid]), 3)})
    return out


def main():
    tok = Tokenizer.from_file(str(ROOT / "data/babylm_10m/babylm_bpe16384.json"))
    cfg = ModelConfig(
        arch_type="looped", vocab_size=16384, d_model=384, n_head=6, n_kv_head=6,
        mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
        tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4,
        conv_gated=False, conv_in_core=True, value_residual=True, x0_residual=True,
        n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
        loop_input_inject=True, loop_step_emb=True, dropout=0.0, dtype="bfloat16",
    )
    model = ByteLM(cfg)
    model.set_dtype(get_mx_dtype("bfloat16"))
    ckpt = ROOT / "research/hf-benchmarks/babylm-strict-small/ewok_evolution/checkpoints/strict100m_looped18m.safetensors"
    model.load_weights(str(ckpt))
    model.eval()
    mx.eval(model.parameters())

    alphas = [round(float(a.item()), 3) for a in model.inject_alpha]
    x0_coda = round(float(model.x0_coda_alpha.item()), 3)

    traces = []
    for p in PROMPTS:
        enc = tok.encode(p["text"])
        ids = enc.ids
        tok_strs = [tok.decode([i]).replace("\n", "\\n") for i in ids]
        idx = mx.array([ids], dtype=mx.int32)

        emb = model.wte(idx)
        x = model.emb_norm(emb)
        x0 = x
        v0 = None

        stages = []
        # 1. Prelude (Layer 0)
        x, v0, w_pre, sp_pre, vlam_pre, hn_pre = run_block_with_telemetry(model.prelude[0], x, v0=None)
        h_pre = x
        stages.append({
            "key": "prelude",
            "name": "Prelude (Layer 0)",
            "alpha": 0.0,
            "v_lambda": vlam_pre,
            "mlp_sparsity": sp_pre,
            "hidden_rms": hn_pre,
            "attn": w_pre,
            "top_logits": project_logit_lens(model, x, tok, top_k=8),
        })

        # 2. Recurrent Core (Loops r = 1..4)
        for r in range(cfg.n_loops):
            if cfg.loop_input_inject and r > 0:
                alpha = model.inject_alpha[r].astype(x.dtype)
                x = model.inject_norm(x + alpha * h_pre)
            if cfg.loop_step_emb:
                x = x + model.loop_embs[r].astype(x.dtype)
            x, _, w_r, sp_r, vlam_r, hn_r = run_block_with_telemetry(model.core[0], x, v0=v0)
            stages.append({
                "key": f"loop_{r+1}",
                "name": f"Shared Core · Loop {r+1}/4",
                "alpha": alphas[r] if r > 0 else 0.0,
                "v_lambda": vlam_r,
                "mlp_sparsity": sp_r,
                "hidden_rms": hn_r,
                "attn": w_r,
                "top_logits": project_logit_lens(model, x, tok, top_k=8),
            })

        # 3. Coda (Layer 5)
        if cfg.x0_residual:
            x = x + model.x0_coda_alpha.astype(x.dtype) * x0
        x, _, w_coda, sp_coda, vlam_coda, hn_coda = run_block_with_telemetry(model.coda[0], x, v0=v0)
        stages.append({
            "key": "coda",
            "name": "Coda (Layer 5)",
            "alpha": x0_coda,
            "v_lambda": vlam_coda,
            "mlp_sparsity": sp_coda,
            "hidden_rms": hn_coda,
            "attn": w_coda,
            "top_logits": project_logit_lens(model, x, tok, top_k=8),
        })

        traces.append({
            "id": p["id"],
            "label": p["label"],
            "text": p["text"],
            "token_ids": ids,
            "tokens": tok_strs,
            "stages": stages,
        })
        top1 = stages[-1]["top_logits"][0]
        print(f"[{p['id']:7s}] {len(ids):2d} toks -> Coda top-1: {top1['token']!r} (logit={top1['logit']:.2f}) | Loop1->4 sparsity: {[s['mlp_sparsity'] for s in stages[1:5]]}")

    payload = {
        "model": "AutoLoom Looped Recurrent-Depth (1+1x4+1)",
        "checkpoint": "babylm_strict100m_looped18m.safetensors",
        "params": count_params(model),
        "vocab_size": cfg.vocab_size,
        "d_model": cfg.d_model,
        "n_head": cfg.n_head,
        "n_loops": cfg.n_loops,
        "inject_alpha": alphas,
        "x0_coda_alpha": x0_coda,
        "prompts": traces,
    }
    out_path = ROOT / "docs" / "assets" / "autoloom_live_trace.json"
    out_path.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"Saved live trace JSON -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
