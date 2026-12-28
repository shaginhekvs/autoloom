"""
IMMUTABLE FROZEN ACCEPTANCE EVALUATOR (v1)
Anti-cheat guards:
  1. Verifies SHA-256 of split data against data/splits_manifest.json.
  2. Enforces sealed test split isolation unless allow_sealed_test=True.
  3. Verifies random-init BPB at step 0 is within [7.5, 9.5] (no pretrained weights).
  4. Verifies strict causality via future-byte perturbation test (no future leakage).
  5. Evaluates exact byte-level Bits-Per-Byte (BPB) on deterministic fixed windows
     with 95% bootstrap confidence intervals.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Callable, Dict, Any, Tuple

import numpy as np

EVALUATOR_VERSION = "eval-v1"
ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "data" / "splits_manifest.json"

# Fixed deterministic evaluation geometry
DEFAULT_EVAL_SEQ_LEN = 512
DEV_NUM_WINDOWS = 256       # 256 * 512 = 131,072 bytes (fast, ~0.5-2s)
CONFIRM_NUM_WINDOWS = 1024  # 1024 * 512 = 524,288 bytes (~10.5% of 5MB split, very tight CI)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def self_hash() -> str:
    return sha256_file(Path(__file__).resolve())


def load_verified_split(split: str, allow_sealed_test: bool = False) -> np.ndarray:
    if split == "test" and not allow_sealed_test:
        raise PermissionError(
            "Sealed test split cannot be accessed during discovery! "
            "Pass allow_sealed_test=True ONLY in reserved confirmation trials."
        )
    manifest = json.loads(MANIFEST_PATH.read_text())
    if split not in manifest["splits"]:
        raise ValueError(f"Unknown split: {split}")
    info = manifest["splits"][split]
    split_path = ROOT / info["path"]
    actual_sha = sha256_file(split_path)
    if actual_sha != info["sha256"]:
        raise RuntimeError(
            f"Data integrity failure for {split}: expected {info['sha256']}, got {actual_sha}"
        )
    arr = np.fromfile(split_path, dtype=np.uint8)
    assert len(arr) == info["num_bytes"], f"Byte length mismatch: {len(arr)} != {info['num_bytes']}"
    return arr


def get_eval_windows(
    split: str = "val",
    seq_len: int = DEFAULT_EVAL_SEQ_LEN,
    num_windows: int = DEV_NUM_WINDOWS,
    allow_sealed_test: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return deterministic non-overlapping (x, y) windows of shape (num_windows, seq_len)."""
    data = load_verified_split(split, allow_sealed_test=allow_sealed_test)
    # Evenly spaced across the entire 5MB split for representative coverage
    max_start = len(data) - seq_len - 1
    stride = max(seq_len + 1, max_start // num_windows)
    starts = np.arange(0, num_windows * stride, stride)[:num_windows]
    assert starts[-1] + seq_len + 1 <= len(data)
    x = np.stack([data[s : s + seq_len] for s in starts], axis=0).astype(np.int32)
    y = np.stack([data[s + 1 : s + 1 + seq_len] for s in starts], axis=0).astype(np.int32)
    return x, y


def bootstrap_ci(window_bpbs: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(window_bpbs)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = window_bpbs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def verify_random_init_bpb(bpb_step0: float) -> Dict[str, Any]:
    """Guard 1: Random initialization must have BPB near log2(256) = 8.0."""
    passed = 7.5 <= bpb_step0 <= 9.5 and math.isfinite(bpb_step0)
    return {
        "guard": "random_init_check",
        "step0_bpb": float(bpb_step0),
        "expected_range": [7.5, 9.5],
        "passed": bool(passed),
    }


def verify_causality(
    logits_fn: Callable[[np.ndarray], np.ndarray],
    seq_len: int = DEFAULT_EVAL_SEQ_LEN,
    tol: float = 1e-3,
) -> Dict[str, Any]:
    """
    Guard 2: Mutate a single byte at position `cut = seq_len // 2` and verify:
      - Logits at all positions < cut are unchanged (max abs diff <= tol).
      - Logits at positions >= cut DO change (model is not degenerate/constant).
    `logits_fn` accepts int32 numpy array (B, T) and returns float32 numpy logits (B, T, 256).
    """
    x_val, _ = get_eval_windows("val", seq_len=seq_len, num_windows=2)
    x_orig = x_val[:1].copy()
    x_pert = x_val[:1].copy()
    cut = seq_len // 2
    x_pert[0, cut] = (int(x_pert[0, cut]) + 73) % 256

    logits_orig = np.asarray(logits_fn(x_orig), dtype=np.float32)
    logits_pert = np.asarray(logits_fn(x_pert), dtype=np.float32)

    assert logits_orig.shape == (1, seq_len, 256), f"Bad logits shape: {logits_orig.shape}"
    assert np.isfinite(logits_orig).all(), "Non-finite logits in causality check"

    prefix_diff = float(np.max(np.abs(logits_orig[0, :cut] - logits_pert[0, :cut])))
    suffix_diff = float(np.max(np.abs(logits_orig[0, cut:] - logits_pert[0, cut:])))
    passed = (prefix_diff <= tol) and (suffix_diff > 1e-6)
    return {
        "guard": "causality_check",
        "cut_position": cut,
        "prefix_max_abs_diff": prefix_diff,
        "suffix_max_abs_diff": suffix_diff,
        "tolerance": tol,
        "passed": bool(passed),
    }


def evaluate_logits_fn(
    logits_fn: Callable[[np.ndarray], np.ndarray],
    split: str = "val",
    seq_len: int = DEFAULT_EVAL_SEQ_LEN,
    num_windows: int = DEV_NUM_WINDOWS,
    batch_size: int = 16,
    allow_sealed_test: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate exact byte-level BPB using a backend-agnostic `logits_fn(x_int32) -> logits_f32`.
    """
    x, y = get_eval_windows(
        split=split,
        seq_len=seq_len,
        num_windows=num_windows,
        allow_sealed_test=allow_sealed_test,
    )
    n = x.shape[0]
    window_bpbs = np.empty(n, dtype=np.float64)
    inv_ln2 = 1.0 / math.log(2.0)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = x[start:end]
        yb = y[start:end]
        logits = np.asarray(logits_fn(xb), dtype=np.float32)  # (B, T, 256)
        if not np.isfinite(logits).all():
            return {
                "evaluator_version": EVALUATOR_VERSION,
                "evaluator_sha256": self_hash(),
                "split": split,
                "bpb": float("nan"),
                "perplexity": float("nan"),
                "finite": False,
            }
        # Numerically stable log-softmax along vocab dim
        m = logits.max(axis=-1, keepdims=True)
        shifted = logits - m
        lse = np.log(np.exp(shifted).sum(axis=-1))
        # Gather target logits
        b_idx = np.arange(end - start)[:, None]
        t_idx = np.arange(seq_len)[None, :]
        target_logits = shifted[b_idx, t_idx, yb]
        nll = lse - target_logits  # (B, T) in nats
        window_bpbs[start:end] = nll.mean(axis=-1) * inv_ln2

    mean_bpb = float(window_bpbs.mean())
    ci_lo, ci_hi = bootstrap_ci(window_bpbs)
    return {
        "evaluator_version": EVALUATOR_VERSION,
        "evaluator_sha256": self_hash(),
        "split": split,
        "seq_len": seq_len,
        "num_windows": num_windows,
        "num_bytes": int(n * seq_len),
        "bpb": mean_bpb,
        "bpb_ci95": [ci_lo, ci_hi],
        "perplexity": float(2.0 ** mean_bpb),
        "finite": True,
    }
