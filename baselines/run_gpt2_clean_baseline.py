"""
Baseline B: Clean, bug-free PyTorch MPS GPT-2-style Transformer baseline on enwik8.
6 layers, d_model=384, n_head=6, d_ff=1536 (GELU), Pre-LN, learned PE, tied embeddings,
PyTorch SDPA causal attention, AdamW(lr=3e-4, betas=(0.9, 0.95), wd=0.1) + cosine schedule,
fast numpy memmap batching, fp32 on Apple M1 Pro MPS.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.c_attn = nn.Linear(d_model, 3 * d_model)
        self.c_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class Block(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class CleanGPT2(nn.Module):
    def __init__(self, vocab_size: int = 256, d_model: int = 384, n_layer: int = 6, n_head: int = 6, max_len: int = 512):
        super().__init__()
        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight
        self.apply(self._init_weights)
        # GPT-2 residual scaling
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight") or pn.endswith("mlp.2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        return self.lm_head(x)


def main(budget_seconds: float = 180.0, seed: int = 1337) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    train_data = load_verified_split("train")
    seq_len = DEFAULT_EVAL_SEQ_LEN
    batch_size = 16

    model = CleanGPT2(vocab_size=256, d_model=384, n_layer=6, n_head=6, max_len=seq_len).to(device)
    params = sum(p.numel() for p in model.parameters())
    base_lr = 3e-4
    min_lr = 3e-5
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.1)

    def logits_fn(x_np: np.ndarray) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            xt = torch.from_numpy(x_np.astype(np.int64)).to(device)
            out = model(xt).float().cpu().numpy()
        return out

    init_eval = evaluate_logits_fn(logits_fn, split="val", seq_len=seq_len, num_windows=DEV_NUM_WINDOWS)
    guard_init = verify_random_init_bpb(init_eval["bpb"])
    guard_causal = verify_causality(logits_fn, seq_len=seq_len, tol=1e-4)
    print(f"[gpt2-clean] params={params:,} device={device} step0_bpb={init_eval['bpb']:.4f} "
          f"init_ok={guard_init['passed']} causal_ok={guard_causal['passed']}", flush=True)
    assert guard_init["passed"] and guard_causal["passed"], (guard_init, guard_causal)

    rng = np.random.default_rng(seed)
    max_start = len(train_data) - seq_len - 1
    eval_marks = [15.0, 30.0, 60.0, 90.0, 120.0, 150.0, budget_seconds]
    next_mark_idx = 0
    curve = [{"train_seconds": 0.0, "step": 0, "tokens_seen": 0, "val_bpb": init_eval["bpb"]}]

    train_elapsed = 0.0
    step = 0
    tokens_seen = 0
    offsets = np.arange(seq_len + 1)[None, :]

    while train_elapsed < budget_seconds:
        model.train()
        # Time-based cosine schedule with 5% warmup
        frac = min(1.0, train_elapsed / budget_seconds)
        if frac < 0.05:
            lr = base_lr * (frac / 0.05)
        else:
            p = (frac - 0.05) / 0.95
            lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * p))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        t0 = time.perf_counter()
        starts = rng.integers(0, max_start, size=batch_size)[:, None]
        batch_np = train_data[starts + offsets]
        x = torch.from_numpy(batch_np[:, :-1].astype(np.int64)).to(device)
        y = torch.from_numpy(batch_np[:, 1:].astype(np.int64)).to(device)

        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if device.type == "mps":
            torch.mps.synchronize()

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
            print(f"[gpt2-clean] t={train_elapsed:6.1f}s step={step:5d} tok={tokens_seen:9,d} "
                  f"val_bpb={ev['bpb']:.4f} tok/s={tokens_seen/train_elapsed:,.0f}", flush=True)
            while next_mark_idx < len(eval_marks) and train_elapsed >= eval_marks[next_mark_idx]:
                next_mark_idx += 1

    final_ev = evaluate_logits_fn(logits_fn, split="val", seq_len=seq_len, num_windows=DEV_NUM_WINDOWS)
    result = {
        "name": "baseline_b_gpt2_clean",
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
    (out_dir / "gpt2_clean.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"[gpt2-clean] DONE final_val_bpb={final_ev['bpb']:.4f} in {train_elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
