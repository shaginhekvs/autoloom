"""
Secondary Cross-Domain Transfer Check on TinyStories (from alexcpn/tinytransformer/data/train.zip).
Zero hyperparameter tuning: runs Baseline B (PyTorch MPS CleanGPT2) vs our winning
Looped Recurrent-Depth Finalist (2.50M params) for 60s each on TinyStories byte splits
and evaluates on sealed ts_test.bin (512 windows = 262,144 bytes).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines.run_gpt2_clean_baseline import CleanGPT2
from candidates.mlx_architectures import ByteLM, ModelConfig, count_params
from candidates.mlx_optimizers import HybridMuonAdamW
from candidates.run_mlx_trial import TrainConfig, clip_grads_tree, get_lr_scale
from evaluator.eval_frozen import bootstrap_ci, verify_random_init_bpb

TS_DIR = ROOT / "data" / "tinystories"
SEQ_LEN = 512


def eval_ts_bytes(logits_fn, data: np.ndarray, num_windows: int = 256, batch_size: int = 16):
    max_start = len(data) - SEQ_LEN - 1
    stride = max(SEQ_LEN + 1, max_start // num_windows)
    starts = np.arange(0, num_windows * stride, stride)[:num_windows]
    x = np.stack([data[s : s + SEQ_LEN] for s in starts], axis=0).astype(np.int32)
    y = np.stack([data[s + 1 : s + 1 + SEQ_LEN] for s in starts], axis=0).astype(np.int32)
    bpbs = np.empty(num_windows, dtype=np.float64)
    inv_ln2 = 1.0 / math.log(2.0)
    for start in range(0, num_windows, batch_size):
        end = min(start + batch_size, num_windows)
        logits = np.asarray(logits_fn(x[start:end]), dtype=np.float32)
        m = logits.max(axis=-1, keepdims=True)
        sh = logits - m
        lse = np.log(np.exp(sh).sum(axis=-1))
        tl = sh[np.arange(end - start)[:, None], np.arange(SEQ_LEN)[None, :], y[start:end]]
        bpbs[start:end] = (lse - tl).mean(axis=-1) * inv_ln2
    lo, hi = bootstrap_ci(bpbs)
    return {"bpb": float(bpbs.mean()), "ci95": [lo, hi], "ppl": float(2.0 ** bpbs.mean())}


def run_gpt2_ts(train_data, val_data, test_data, budget=60.0, seed=1337):
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("mps")
    model = CleanGPT2(vocab_size=256, d_model=384, n_layer=6, n_head=6, max_len=SEQ_LEN).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)

    def logits_fn(x_np):
        model.eval()
        with torch.no_grad():
            return model(torch.from_numpy(x_np.astype(np.int64)).to(device)).float().cpu().numpy()

    step0 = eval_ts_bytes(logits_fn, val_data)["bpb"]
    rng = np.random.default_rng(seed)
    offsets = np.arange(SEQ_LEN + 1)[None, :]
    max_start = len(train_data) - SEQ_LEN - 1
    elapsed = 0.0; step = 0; toks = 0
    while elapsed < budget:
        model.train()
        t0 = time.perf_counter()
        starts = rng.integers(0, max_start, size=16)[:, None]
        b = train_data[starts + offsets]
        x = torch.from_numpy(b[:, :-1].astype(np.int64)).to(device)
        y = torch.from_numpy(b[:, 1:].astype(np.int64)).to(device)
        loss = F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        torch.mps.synchronize()
        elapsed += time.perf_counter() - t0; step += 1; toks += 16 * SEQ_LEN
    val_ev = eval_ts_bytes(logits_fn, val_data)
    test_ev = eval_ts_bytes(logits_fn, test_data, num_windows=512)
    return {"name": "gpt2_clean_ts", "step0_bpb": step0, "train_s": round(elapsed, 2),
            "tokens_seen": toks, "val": val_ev, "sealed_test": test_ev}


def run_looped_ts(train_data, val_data, test_data, target_bpb, budget=60.0, seed=1337):
    mx.random.seed(seed); np.random.seed(seed)
    m_cfg = ModelConfig(
        arch_type="looped", d_model=256, n_head=4, n_kv_head=4,
        mlp_act="relu2", qk_norm=True, tie_embeddings=False, logit_cap=30.0,
        use_conv=True, conv_kernel=4, conv_gated=False, conv_in_core=True,
        value_residual=True, x0_residual=True,
        n_prelude=1, n_loop_layers=1, n_loops=4, n_coda=1,
        loop_input_inject=True, loop_step_emb=True, dtype="bfloat16",
    )
    t_cfg = TrainConfig(
        seed=seed, budget_seconds=budget, lr_adam=4e-3, lr_muon=0.035, ns_steps=3,
        weight_decay=0.02, z_loss_coef=1e-4, schedule="wsd",
        seq_curriculum=[[0.0, 128, 16], [0.10, 256, 16], [0.25, 512, 16]],
    )
    model = ByteLM(m_cfg); model.set_dtype(mx.bfloat16); mx.eval(model.parameters())
    opt = HybridMuonAdamW(model.parameters(), use_muon=True, lr_adam=t_cfg.lr_adam,
                          lr_muon=t_cfg.lr_muon, ns_steps=3, weight_decay=0.02)
    mx.eval(opt.state)

    def logits_fn(x_np):
        out = model(mx.array(x_np, dtype=mx.int32)).astype(mx.float32)
        mx.eval(out)
        return np.array(out)

    step0 = eval_ts_bytes(logits_fn, val_data)["bpb"]

    def loss_fn(m, x, y):
        lg = m(x).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, y, reduction="mean")
        lse = mx.logsumexp(lg, axis=-1)
        return ce + 1e-4 * mx.mean(lse * lse)

    lg_fn = nn.value_and_grad(model, loss_fn)
    def raw_fb(x, y):
        l, g = lg_fn(model, x, y)
        return l, clip_grads_tree(g, 1.0)
    compiled_fb = mx.compile(raw_fb, inputs=[model.state], outputs=[model.state])

    rng = np.random.default_rng(seed)
    elapsed = 0.0; step = 0; toks = 0
    offsets_cache = {}
    marks = [2.0, 3.5, 5.0, 7.5, 10.0, 15.0, 30.0, budget]
    mi = 0
    crossing_s = None; crossing_tok = None
    while elapsed < budget:
        frac = min(1.0, elapsed / budget)
        sl, bs = 512, 16
        for sf, s_l, b_s in t_cfg.seq_curriculum:
            if frac >= sf: sl, bs = s_l, b_s
        if sl not in offsets_cache: offsets_cache[sl] = np.arange(sl + 1)[None, :]
        t0 = time.perf_counter()
        starts = rng.integers(0, len(train_data) - sl - 1, size=bs)[:, None]
        b = train_data[starts + offsets_cache[sl]]
        l, g = compiled_fb(mx.array(b[:, :-1], dtype=mx.int32), mx.array(b[:, 1:], dtype=mx.int32))
        model.update(opt.apply_gradients(model.parameters(), g, mx.array(get_lr_scale(frac, t_cfg), dtype=mx.float32)))
        mx.eval(l, model.state, opt.state)
        elapsed += time.perf_counter() - t0; step += 1; toks += bs * sl
        if mi < len(marks) and elapsed >= marks[mi]:
            vb = eval_ts_bytes(logits_fn, val_data)["bpb"]
            print(f"[looped-ts] t={elapsed:5.1f}s tok={toks:9,d} val_bpb={vb:.4f}", flush=True)
            if crossing_s is None and vb <= target_bpb:
                crossing_s = round(elapsed, 3); crossing_tok = toks
            while mi < len(marks) and elapsed >= marks[mi]: mi += 1
    val_ev = eval_ts_bytes(logits_fn, val_data)
    test_ev = eval_ts_bytes(logits_fn, test_data, num_windows=512)
    return {
        "name": "looped_plc_finalist_ts", "params": count_params(model),
        "step0_bpb": step0, "train_s": round(elapsed, 2), "tokens_seen": toks,
        "crossing_s": crossing_s, "crossing_tok": crossing_tok,
        "speedup_vs_gpt2_ts": round(budget / crossing_s, 2) if crossing_s else None,
        "val": val_ev, "sealed_test": test_ev,
    }


def main():
    train_data = np.fromfile(TS_DIR / "ts_train.bin", dtype=np.uint8)
    val_data = np.fromfile(TS_DIR / "ts_val.bin", dtype=np.uint8)
    test_data = np.fromfile(TS_DIR / "ts_test.bin", dtype=np.uint8)
    g = run_gpt2_ts(train_data, val_data, test_data, budget=60.0)
    print("GPT-2 TinyStories:", json.dumps(g, indent=2), flush=True)
    l = run_looped_ts(train_data, val_data, test_data, target_bpb=g["val"]["bpb"], budget=60.0)
    print("Looped Finalist TinyStories:", json.dumps(l, indent=2), flush=True)
    out = ROOT / "research" / "enwik8-10x-campaign" / "tinystories_transfer.json"
    out.write_text(json.dumps({"gpt2_clean": g, "looped_plc_finalist": l}, indent=2) + "\n")


if __name__ == "__main__":
    main()
