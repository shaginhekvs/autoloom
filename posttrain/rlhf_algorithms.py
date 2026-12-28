"""
Nathan Lambert's 2025-2026 Frontier RLHF / RLVR Policy Optimization Suite in MLX.

Implements four cleanly comparable on-policy RLVR algorithms plus Weight-Space Model Souping:
  1. `grpo`    — Standard Group Relative Policy Optimization (Shao et al., 2024):
                 group mean + std normalization, token-level mean, unbiased Schulman KL.
  2. `dr_grpo` — "GRPO Done Right" (Liu et al., 2025):
                 removes std-normalization bias (A = r - mean(r)) and length-normalization bias
                 (normalizes token sum by constant max_gen_len instead of variable |o_i|).
  3. `dapo`    — Decoupled Clip & Dynamic Sampling Policy Optimization (Yu et al., 2025):
                 Clip-Higher asymmetric PPO clipping [1 - eps_low, 1 + eps_high] (0.20, 0.28),
                 Dynamic Sampling (filters out zero-variance prompt groups), Token-Level Policy
                 Gradient Loss, and optional zero/low KL penalty.
  4. `gspo`    — Group Sequence Policy Optimization (Zheng et al., 2025):
                 replaces noisy token-level importance ratios with sequence-level geometric-mean
                 importance ratios s_i = exp(mean_t(log pi - log pi_old)) clipped at [1-eps, 1+eps].
  5. `weight_soup` — Merges multiple post-trained checkpoints in weight space (zero inference cost).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map
import numpy as np


def compute_advantages(
    rewards: np.ndarray,  # shape (B_p, G)
    algo: str = "dapo",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute per-rollout advantages and active-group mask (for DAPO Dynamic Sampling).
    Returns:
      adv_flat: (B_p * G,) float32
      keep_mask: (B_p * G,) bool (for DAPO, drops zero-variance prompt groups!)
    """
    B_p, G = rewards.shape
    mean_r = rewards.mean(axis=1, keepdims=True)
    std_r = rewards.std(axis=1, keepdims=True)

    if algo == "dr_grpo":
        # Liu et al. 2025: remove std-normalization distortion!
        adv = rewards - mean_r
        keep = np.ones((B_p, G), dtype=bool)
    elif algo == "dapo":
        # Yu et al. 2025: Dynamic Sampling skips prompts where std == 0 (all right or all wrong)
        non_zero = (std_r > 1e-5)
        keep = np.broadcast_to(non_zero, (B_p, G)).copy()
        adv = (rewards - mean_r) / np.where(non_zero, std_r + 1e-4, 1.0)
    else:
        # grpo / gspo
        adv = (rewards - mean_r) / (std_r + 1e-4)
        keep = np.ones((B_p, G), dtype=bool)

    return adv.reshape(-1).astype(np.float32), keep.reshape(-1)


def rlvr_policy_loss(
    model: nn.Module,
    roll_ids: mx.array,     # (N, L)
    roll_mask: mx.array,    # (N, L-1)
    advs: mx.array,         # (N,)
    old_logp: mx.array,     # (N, L-1) stopped gradient
    ref_logp: mx.array,     # (N, L-1) stopped gradient
    sft_ids: Optional[mx.array] = None,
    sft_mask: Optional[mx.array] = None,
    algo: str = "dapo",
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    kl_coef: float = 0.02,
    sft_coef: float = 0.10,
    max_gen_len: float = 140.0,
) -> mx.array:
    """Unified MLX RLVR objective supporting GRPO, Dr. GRPO, DAPO, and GSPO."""
    lg = model(roll_ids[:, :-1], causal=True).astype(mx.float32)
    logp_all = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    tok_logp = mx.take_along_axis(logp_all, roll_ids[:, 1:, None], axis=-1).squeeze(-1)

    # Unbiased Schulman KL estimator: exp(ref - pi) - (ref - pi) - 1
    kl_diff = mx.clip(ref_logp - tok_logp, -5.0, 5.0)
    kl_tok = mx.exp(kl_diff) - kl_diff - 1.0
    tok_denom = mx.maximum(mx.sum(roll_mask), mx.array(1.0, dtype=mx.float32))
    seq_denom = mx.maximum(mx.sum(roll_mask, axis=-1), mx.array(1.0, dtype=mx.float32))

    if algo == "grpo":
        # Standard GRPO: per-sequence length-normalized mean + KL
        ratio = mx.exp(mx.clip(tok_logp - old_logp, -5.0, 5.0))
        clipped = mx.clip(ratio, 1.0 - eps_low, 1.0 + eps_low)
        adv_b = advs[:, None]
        surr = mx.minimum(ratio * adv_b, clipped * adv_b)
        pg_loss = -mx.mean(mx.sum(surr * roll_mask, axis=-1) / seq_denom)
        kl_loss = mx.mean(mx.sum(kl_tok * roll_mask, axis=-1) / seq_denom)

    elif algo == "dr_grpo":
        # Dr. GRPO (Liu et al. 2025): constant-length denominator eliminates length bias!
        ratio = mx.exp(mx.clip(tok_logp - old_logp, -5.0, 5.0))
        clipped = mx.clip(ratio, 1.0 - eps_low, 1.0 + eps_low)
        adv_b = advs[:, None]
        surr = mx.minimum(ratio * adv_b, clipped * adv_b)
        pg_loss = -mx.mean(mx.sum(surr * roll_mask, axis=-1) / mx.array(max_gen_len, dtype=mx.float32))
        kl_loss = mx.sum(kl_tok * roll_mask) / tok_denom

    elif algo == "dapo":
        # DAPO (Yu et al. 2025): Clip-Higher asymmetric [1-eps_low, 1+eps_high] + Token-Level Loss!
        ratio = mx.exp(mx.clip(tok_logp - old_logp, -5.0, 5.0))
        clipped = mx.clip(ratio, 1.0 - eps_low, 1.0 + eps_high)
        adv_b = advs[:, None]
        surr = mx.minimum(ratio * adv_b, clipped * adv_b)
        pg_loss = -mx.sum(surr * roll_mask) / tok_denom
        kl_loss = mx.sum(kl_tok * roll_mask) / tok_denom

    elif algo == "gspo":
        # GSPO (Zheng et al. 2025): Sequence-level geometric-mean importance ratio!
        seq_log_ratio = mx.sum((tok_logp - old_logp) * roll_mask, axis=-1) / seq_denom
        s_i = mx.exp(mx.clip(seq_log_ratio, -5.0, 5.0))
        s_clip = mx.clip(s_i, 1.0 - eps_low, 1.0 + eps_high)
        pg_loss = -mx.mean(mx.minimum(s_i * advs, s_clip * advs))
        kl_loss = mx.mean(mx.sum(kl_tok * roll_mask, axis=-1) / seq_denom)

    else:
        raise ValueError(f"Unknown RLVR algo: {algo}")

    total = pg_loss + kl_coef * kl_loss

    if sft_ids is not None and sft_mask is not None and sft_coef > 0.0:
        lg_sft = model(sft_ids[:, :-1], causal=True).astype(mx.float32)
        ce_sft = nn.losses.cross_entropy(lg_sft, sft_ids[:, 1:], reduction="none")
        sft_anc = mx.sum(ce_sft * sft_mask) / mx.maximum(mx.sum(sft_mask), mx.array(1.0, dtype=mx.float32))
        total = total + sft_coef * sft_anc

    return total


def weight_soup(checkpoints: List[Dict[str, mx.array]], weights: Optional[List[float]] = None) -> Dict[str, mx.array]:
    """Linear weight-space model souping across checkpoints (Lambert / Tulu 3 / Olmo 2)."""
    if weights is None:
        weights = [1.0 / len(checkpoints)] * len(checkpoints)
    total_w = sum(weights)
    norm_w = [w / total_w for w in weights]
    keys = list(checkpoints[0].keys())
    souped = {}
    for k in keys:
        acc = checkpoints[0][k].astype(mx.float32) * norm_w[0]
        for ckpt, w in zip(checkpoints[1:], norm_w[1:]):
            acc = acc + ckpt[k].astype(mx.float32) * w
        souped[k] = acc.astype(checkpoints[0][k].dtype)
    return souped
