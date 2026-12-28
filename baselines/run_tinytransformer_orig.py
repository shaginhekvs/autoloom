"""
Baseline A: Faithful port of alexcpn/tinytransformer/multiheadattentionv3.py
to Apple Silicon MPS on frozen byte-level enwik8 (vocab_size=256, seq_len=512).
Preserves the original architecture (1-layer Post-LN MultiheadAttention, sinusoidal PE,
no FFN, LayerNorm on logits, AdamW lr=1e-4, grad_clip=5.0, per-step gc.collect/empty_cache).
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluator.eval_frozen import (
    DEFAULT_EVAL_SEQ_LEN,
    DEV_NUM_WINDOWS,
    evaluate_logits_fn,
    load_verified_split,
    verify_causality,
    verify_random_init_bpb,
)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1), :].unsqueeze(0)


class TinyTransformerOrig(nn.Module):
    def __init__(self, vocab_size: int = 256, d_model: int = 512, num_heads: int = 8, max_len: int = 512):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_len)
        self.multihead_attention = nn.MultiheadAttention(d_model, num_heads, dropout=0.1, batch_first=True)
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.prediction_layer2 = nn.Linear(d_model, vocab_size)
        self.layer_norm2 = nn.LayerNorm(vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.token_embedding(x)
        pos_emb = self.pos_encoding(emb)
        seq_len = pos_emb.shape[1]
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1)
        causal_mask = causal_mask.masked_fill(causal_mask == 1, float("-inf"))
        score, _ = self.multihead_attention(pos_emb, pos_emb, pos_emb, attn_mask=causal_mask)
        hidden1 = self.layer_norm1(score + pos_emb)
        logits = self.layer_norm2(self.prediction_layer2(hidden1))
        return logits


def main(budget_seconds: float = 180.0, seed: int = 1337) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    train_data = load_verified_split("train")
    seq_len = DEFAULT_EVAL_SEQ_LEN
    batch_size = 20

    model = TinyTransformerOrig(vocab_size=256, d_model=512, num_heads=8, max_len=seq_len).to(device)
    params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    def logits_fn(x_np: np.ndarray) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            xt = torch.from_numpy(x_np.astype(np.int64)).to(device)
            out = model(xt).float().cpu().numpy()
        return out

    # Anti-cheat checks before training
    init_eval = evaluate_logits_fn(logits_fn, split="val", seq_len=seq_len, num_windows=DEV_NUM_WINDOWS)
    guard_init = verify_random_init_bpb(init_eval["bpb"])
    guard_causal = verify_causality(logits_fn, seq_len=seq_len, tol=1e-4)
    print(f"[tinytrans] params={params:,} device={device} step0_bpb={init_eval['bpb']:.4f} "
          f"init_ok={guard_init['passed']} causal_ok={guard_causal['passed']}", flush=True)
    assert guard_init["passed"] and guard_causal["passed"], (guard_init, guard_causal)

    rng = np.random.default_rng(seed)
    max_start = len(train_data) - seq_len - 1
    eval_marks = [15.0, 30.0, 60.0, 120.0, budget_seconds]
    next_mark_idx = 0
    curve = [{"train_seconds": 0.0, "step": 0, "tokens_seen": 0, "val_bpb": init_eval["bpb"]}]

    train_elapsed = 0.0
    step = 0
    tokens_seen = 0

    while train_elapsed < budget_seconds:
        model.train()
        t0 = time.perf_counter()
        starts = rng.integers(0, max_start, size=batch_size)
        batch_np = np.stack([train_data[s : s + seq_len + 1] for s in starts], axis=0)
        x = torch.from_numpy(batch_np[:, :-1].astype(np.int64)).to(device)
        y = torch.from_numpy(batch_np[:, 1:].astype(np.int64)).to(device)

        logits = model(x)
        loss = loss_fn(logits.reshape(-1, 256), y.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        # Faithful to original multiheadattentionv3.py
        del x, y, logits
        gc.collect()
        if device.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()

        train_elapsed += time.perf_counter() - t0
        step += 1
        tokens_seen += batch_size * seq_len

        if next_mark_idx < len(eval_marks) and train_elapsed >= eval_marks[next_mark_idx]:
            ev = evaluate_logits_fn(logits_fn, split="val", seq_len=seq_len, num_windows=DEV_NUM_WINDOWS)
            curve.append({
                "train_seconds": round(train_elapsed, 3),
                "step": step,
                "tokens_seen": tokens_seen,
                "val_bpb": ev["bpb"],
                "val_bpb_ci95": ev["bpb_ci95"],
            })
            print(f"[tinytrans] t={train_elapsed:6.1f}s step={step:5d} tok={tokens_seen:9,d} "
                  f"val_bpb={ev['bpb']:.4f} tok/s={tokens_seen/train_elapsed:,.0f}", flush=True)
            while next_mark_idx < len(eval_marks) and train_elapsed >= eval_marks[next_mark_idx]:
                next_mark_idx += 1

    final_ev = evaluate_logits_fn(logits_fn, split="val", seq_len=seq_len, num_windows=DEV_NUM_WINDOWS)
    result = {
        "name": "baseline_a_tinytransformer_orig",
        "backend": f"pytorch-{torch.__version__}-{device}",
        "seed": seed,
        "params": params,
        "budget_seconds": budget_seconds,
        "train_seconds": round(train_elapsed, 3),
        "steps": step,
        "tokens_seen": tokens_seen,
        "tokens_per_sec": round(tokens_seen / max(train_elapsed, 1e-6), 1),
        "guards": {"random_init": guard_init, "causality": guard_causal},
        "final_val_bpb": final_ev["bpb"],
        "final_val_bpb_ci95": final_ev["bpb_ci95"],
        "final_val_ppl": final_ev["perplexity"],
        "evaluator_sha256": final_ev["evaluator_sha256"],
        "curve": curve,
    }
    out_dir = ROOT / "research" / "enwik8-10x-campaign" / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tinytransformer_orig.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"[tinytrans] DONE final_val_bpb={final_ev['bpb']:.4f} in {train_elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
