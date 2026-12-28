"""
Optimizers for MLX pretraining:
  - Tuned AdamW (decoupled weight decay, zero decay on 1D params & embeddings)
  - Muon + AdamW Hybrid: Newton-Schulz orthogonalized momentum for 2D hidden weight matrices
    + AdamW for embeddings, lm_head, 1D norms/scalars, and conv weights.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten


def zeropower_via_newtonschulz5(G: mx.array, steps: int = 5) -> mx.array:
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G.
    Runs in bfloat16 for speed on Apple Silicon GPU.
    """
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.astype(mx.bfloat16)
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.T
        transposed = True
    # Normalize spectral norm <= 1
    norm = mx.sqrt(mx.sum(X * X)) + 1e-7
    X = X / norm
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.astype(G.dtype)


class HybridMuonAdamW:
    """
    Functional-style optimizer compatible with mx.compile!
    State is stored in a plain dict of mx.arrays so mx.compile can trace & update it cleanly.
    """

    def __init__(
        self,
        params: Dict[str, Any],
        use_muon: bool = True,
        use_ademamix: bool = False,
        lr_adam: float = 1e-3,
        lr_muon: float = 0.02,
        beta1: float = 0.9,
        beta2: float = 0.95,
        beta3: float = 0.999,
        ademamix_alpha: float = 2.0,
        muon_momentum: float = 0.95,
        muon_nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.05,
        eps: float = 1e-8,
    ):
        self.use_muon = use_muon
        self.use_ademamix = use_ademamix
        self.lr_adam = lr_adam
        self.lr_muon = lr_muon
        self.beta1 = beta1
        self.beta2 = beta2
        self.beta3 = beta3
        self.ademamix_alpha = ademamix_alpha
        self.muon_momentum = muon_momentum
        self.muon_nesterov = muon_nesterov
        self.ns_steps = ns_steps
        self.weight_decay = weight_decay
        self.eps = eps

        self.param_meta: Dict[str, str] = {}
        self.state: Dict[str, Any] = {"step": mx.array(0, dtype=mx.float32)}

        flat = tree_flatten(params)
        for k, v in flat:
            is_2d_hidden = (
                use_muon
                and v.ndim == 2
                and "wte" not in k
                and "wbe" not in k
                and "lm_head" not in k
                and "conv" not in k
                and "loop_embs" not in k
                and min(v.shape) >= 32
            )
            if is_2d_hidden:
                self.param_meta[k] = "muon"
                self.state[f"m:{k}"] = mx.zeros_like(v)
            else:
                self.param_meta[k] = "adam"
                self.state[f"m:{k}"] = mx.zeros_like(v)
                self.state[f"v:{k}"] = mx.zeros_like(v)
                if use_ademamix:
                    self.state[f"m2:{k}"] = mx.zeros_like(v)

    def apply_gradients(
        self,
        params: Dict[str, Any],
        grads: Dict[str, Any],
        lr_scale: mx.array,
        muon_mom_override: Any = None,
    ) -> Dict[str, Any]:
        step = self.state["step"] + 1.0
        self.state["step"] = step
        bc1 = 1.0 - (self.beta1 ** step)
        bc2 = 1.0 - (self.beta2 ** step)
        mom = muon_mom_override if muon_mom_override is not None else self.muon_momentum

        flat_p = dict(tree_flatten(params))
        flat_g = dict(tree_flatten(grads))
        new_flat = []

        for k, p in flat_p.items():
            g = flat_g.get(k)
            if g is None:
                new_flat.append((k, p))
                continue
            kind = self.param_meta[k]
            if kind == "muon":
                buf = self.state[f"m:{k}"]
                buf = mom * buf + g
                self.state[f"m:{k}"] = buf
                if self.muon_nesterov:
                    upd = g + mom * buf
                else:
                    upd = buf
                orth = zeropower_via_newtonschulz5(upd, steps=self.ns_steps)
                # Aspect ratio scaling
                aspect = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                lr = self.lr_muon * lr_scale * aspect
                if self.weight_decay > 0.0:
                    p = p * (1.0 - lr * self.weight_decay)
                p = p - lr.astype(p.dtype) * orth.astype(p.dtype)
                new_flat.append((k, p))
            else:
                m = self.state[f"m:{k}"]
                v = self.state[f"v:{k}"]
                g32 = g.astype(mx.float32)
                m = self.beta1 * m + (1.0 - self.beta1) * g32
                v = self.beta2 * v + (1.0 - self.beta2) * (g32 * g32)
                self.state[f"m:{k}"] = m
                self.state[f"v:{k}"] = v
                m_hat = m / bc1
                if self.use_ademamix:
                    m2 = self.state[f"m2:{k}"]
                    m2 = self.beta3 * m2 + (1.0 - self.beta3) * g32
                    self.state[f"m2:{k}"] = m2
                    # Ramp alpha gently over first 200 steps for stability
                    alpha_eff = self.ademamix_alpha * mx.minimum(mx.array(1.0, dtype=mx.float32), step / 200.0)
                    m_hat = m_hat + alpha_eff * m2
                v_hat = v / bc2
                lr = self.lr_adam * lr_scale
                # Only apply weight decay to 2D weights (not norms, biases, scalars)
                if self.weight_decay > 0.0 and p.ndim >= 2 and "wte" not in k:
                    p = p * (1.0 - (lr * self.weight_decay).astype(p.dtype))
                step_upd = (lr * m_hat / (mx.sqrt(v_hat) + self.eps)).astype(p.dtype)
                p = p - step_upd
                new_flat.append((k, p))

        return tree_unflatten(new_flat)
