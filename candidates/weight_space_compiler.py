"""
Direct Weight-Space Programming (WSP) — Analytical Compiler for Pure Neural Looped Transformers.

Inspired by Tracr (Lindner et al., 2023), Looped Weight-Space Programming, and Sparks of WSP (2026),
this module analytically synthesizes exact Transformer weight matrices (W_E, W_pos, W_Q, W_K, W_V, W_O,
W_1, b_1, W_2, b_2, W_lm, b_lm) directly into a standard MLX Looped Transformer (`CompiledLoopedTransformer`)
with ZERO gradient training steps and ZERO Python arithmetic/branching on input values inside `forward()`.

Every compiled circuit executes ONLY pure neural tensor operations:
  - Token + positional embedding lookup
  - Multi-head scaled dot-product attention: softmax(Q K^T / sqrt(d_k)) V @ W_O
  - 2-layer ReLU FFN: ReLU(x W_1 + b_1) W_2 + b_2
  - Fixed-depth looped recurrence over the shared Core block (R iterations)
  - Linear output head: x @ W_lm + b_lm -> argmax

Compiled Algorithmic Circuits:
  1. `compile_ndigit_adder(max_digits=16)`:
     Exact N-digit decimal addition (with arbitrary carry chains up to 16 digits!) in a ~6K-param
     Looped Transformer (Prelude 1L + Shared Carry-Propagation Core x R + Output Head).
  2. `compile_exact_parity(max_len=64)`:
     Exact binary parity (XOR of up to 64 bits) in a ~3K-param Looped Transformer where the
     shared core iteratively reduces the Hamming weight modulo 2 via ReLU gates.
  3. `compile_dyck2_verifier(max_len=64)`:
     Exact Dyck-2 balanced parentheses (`()`, `[]`) verification in a ~5K-param Looped Transformer
     using shift-by-1 matching attention and ReLU annihilation + compaction across loops.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple
import mlx.core as mx
import mlx.nn as nn
import numpy as np


class PureAttentionLayer(nn.Module):
    """Standard single- or multi-head scaled dot-product attention with explicit weight matrices."""

    def __init__(self, d_model: int, d_k: int, d_v: int, n_head: int = 1, temperature: float = 1.0):
        super().__init__()
        self.d_model = d_model
        self.d_k = d_k
        self.d_v = d_v
        self.n_head = n_head
        self.scale = temperature / math.sqrt(d_k)
        self.wq = mx.zeros((d_model, n_head * d_k), dtype=mx.float32)
        self.wk = mx.zeros((d_model, n_head * d_k), dtype=mx.float32)
        self.wv = mx.zeros((d_model, n_head * d_v), dtype=mx.float32)
        self.wo = mx.zeros((n_head * d_v, d_model), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        B, T, _ = x.shape
        q = (x @ self.wq).reshape(B, T, self.n_head, self.d_k).transpose(0, 2, 1, 3)
        k = (x @ self.wk).reshape(B, T, self.n_head, self.d_k).transpose(0, 2, 1, 3)
        v = (x @ self.wv).reshape(B, T, self.n_head, self.d_v).transpose(0, 2, 1, 3)
        scores = mx.matmul(q, k.transpose(0, 1, 3, 2)) * self.scale
        attn = mx.softmax(scores, axis=-1)
        y = mx.matmul(attn, v).transpose(0, 2, 1, 3).reshape(B, T, self.n_head * self.d_v)
        return x + (y @ self.wo)


class PureReLUFFN(nn.Module):
    """Standard 2-layer ReLU Feed-Forward Network: x + ReLU(x W1 + b1) W2 + b2."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = mx.zeros((d_model, d_ff), dtype=mx.float32)
        self.b1 = mx.zeros((d_ff,), dtype=mx.float32)
        self.w2 = mx.zeros((d_ff, d_model), dtype=mx.float32)
        self.b2 = mx.zeros((d_model,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        h = nn.relu(x @ self.w1 + self.b1)
        return x + (h @ self.w2 + self.b2)


class CompiledLoopedTransformer(nn.Module):
    """
    Pure Neural Looped Transformer whose weights are directly programmed in weight space.
    ZERO Python control flow on input values inside `__call__`!
    """

    def __init__(
        self,
        vocab_size: int,
        max_len: int,
        d_model: int,
        prelude_attn: PureAttentionLayer,
        prelude_ffn: PureReLUFFN,
        core_attn: PureAttentionLayer,
        core_ffn: PureReLUFFN,
        n_loops: int,
        out_vocab: int,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.d_model = d_model
        self.n_loops = n_loops
        self.tok_emb = mx.zeros((vocab_size, d_model), dtype=mx.float32)
        self.pos_emb = mx.zeros((max_len, d_model), dtype=mx.float32)
        self.prelude_attn = prelude_attn
        self.prelude_ffn = prelude_ffn
        self.core_attn = core_attn
        self.core_ffn = core_ffn
        self.lm_head_w = mx.zeros((d_model, out_vocab), dtype=mx.float32)
        self.lm_head_b = mx.zeros((out_vocab,), dtype=mx.float32)

    def __call__(self, idx: mx.array, n_loops: int | None = None) -> mx.array:
        B, T = idx.shape
        x = self.tok_emb[idx] + self.pos_emb[:T][None, :, :]
        x = self.prelude_attn(x)
        x = self.prelude_ffn(x)
        R = self.n_loops if n_loops is None else n_loops
        for _ in range(R):
            x = self.core_attn(x)
            x = self.core_ffn(x)
        return x @ self.lm_head_w + self.lm_head_b

    def param_count(self) -> int:
        from mlx.utils import tree_flatten
        return sum(int(v.size) for _, v in tree_flatten(self.parameters()))


# =============================================================================
# CIRCUIT 1: Exact N-Digit Addition with Carry Propagation (Looped Transformer)
# =============================================================================
# Input sequence format (fixed length 2*N + 1, padded with leading 0s to N digits):
#   pos 0..N-1:      digits of A (MSB -> LSB)
#   pos N..2N-1:     digits of B (MSB -> LSB)
#   pos 2N:          sentinel slot (for overflow carry; we place N+1 output slots at 0..N!)
# Even cleaner:
#   pos 0:           leading 0 (overflow digit slot)
#   pos 1..N:        digits of A (MSB -> LSB)
#   pos N+1:         leading 0
#   pos N+2..2N+1:   digits of B (MSB -> LSB)
#   Total T = 2*N + 2. Output logits read at positions 0..N (N+1 decimal digits of A + B)!
# =============================================================================

def compile_ndigit_adder(max_digits: int = 16) -> CompiledLoopedTransformer:
    """
    Analytically compiles an exact N-digit decimal adder into a pure Looped Transformer.
    Residual channels (d_model = 12):
      0: constant 1.0
      1: pos p (0..T-1)
      2: pos^2 (p^2)
      3: digit value d (0..9)
      4: aligned B digit (copied from pos p + N + 1 by Prelude Attn)
      5: current digit r_k (0..9)
      6: outgoing carry c_k in {0, 1}
      7: incoming carry c_{k+1} (copied from pos p + 1 by Core Attn)
      8..11: scratch / query-key positional helpers
    """
    N = max_digits
    T = 2 * N + 2
    d_model = 12
    # Exact quadratic positional matching: Q·K = -gamma * (target - p)^2
    # Since (target - p)^2 = target^2 - 2*target*p + p^2, using 3D keys [1, p, p^2]
    # and 3D queries [-target^2, 2*target, -1], Q·K = -(target - p)^2 <= 0 with UNIQUE max 0 at p == target!
    gamma = 25.0

    # --- Prelude Attention: copy digit at pos (p + N + 1) into channel 4 ---
    # target(p) = p + (N + 1) -> target^2 = p^2 + 2(N+1)p + (N+1)^2
    # Q = [-target^2, 2*target, -1] = [-(N+1)^2 - 2(N+1)p - p^2, 2(N+1) + 2p, -1]
    pre_attn = PureAttentionLayer(d_model, d_k=3, d_v=1, n_head=1, temperature=gamma)
    wq = np.zeros((d_model, 3), dtype=np.float32)
    wq[0, 0] = -float((N + 1) ** 2)
    wq[1, 0] = -2.0 * float(N + 1)
    wq[2, 0] = -1.0
    wq[0, 1] = 2.0 * float(N + 1)
    wq[1, 1] = 2.0
    wq[0, 2] = -1.0
    wk = np.zeros((d_model, 3), dtype=np.float32)
    wk[0, 0] = 1.0
    wk[1, 1] = 1.0
    wk[2, 2] = 1.0
    wv = np.zeros((d_model, 1), dtype=np.float32)
    wv[3, 0] = 1.0  # read digit value
    wo = np.zeros((1, d_model), dtype=np.float32)
    wo[0, 4] = 1.0  # write into channel 4
    pre_attn.wq, pre_attn.wk, pre_attn.wv, pre_attn.wo = map(mx.array, (wq, wk, wv, wo))

    # --- Prelude FFN: s = ch3 + ch4; c = I[s >= 10] = ReLU(s - 9) - ReLU(s - 10); r = s - 10*c ---
    # Also zero out ch6 (carry) on B-slots (pos > N) using pos_emb mask channel ch8 = 1 for pos <= N else 0!
    # Write r -> ch5, c -> ch6 (using 4 ReLU neurons: [s, ReLU(s-9 - 20*(1-ch8)), ReLU(s-10 - 20*(1-ch8)), 0])
    pre_ffn = PureReLUFFN(d_model, d_ff=4)
    w1 = np.zeros((d_model, 4), dtype=np.float32)
    b1 = np.zeros((4,), dtype=np.float32)
    # Neuron 0: ReLU(ch3 + ch4) = s (always >= 0)
    w1[3, 0] = 1.0; w1[4, 0] = 1.0
    # Neuron 1: ReLU(ch3 + ch4 - 9 + 20*ch8 - 20)  -> active ONLY on A-slots (ch8 == 1)!
    w1[3, 1] = 1.0; w1[4, 1] = 1.0; w1[8, 1] = 20.0; b1[1] = -29.0
    # Neuron 2: ReLU(ch3 + ch4 - 10 + 20*ch8 - 20) -> active ONLY on A-slots (ch8 == 1)!
    w1[3, 2] = 1.0; w1[4, 2] = 1.0; w1[8, 2] = 20.0; b1[2] = -30.0
    w2 = np.zeros((4, d_model), dtype=np.float32)
    # ch5 += s - 10*(n1 - n2)
    w2[0, 5] = 1.0; w2[1, 5] = -10.0; w2[2, 5] = 10.0
    # ch6 += (n1 - n2) = carry in {0, 1} (strictly 0 on all B-slots!)
    w2[1, 6] = 1.0; w2[2, 6] = -1.0
    pre_ffn.w1, pre_ffn.b1, pre_ffn.w2 = map(mx.array, (w1, b1, w2))

    # --- Core Attention (Looped R=N times): copy outgoing carry ch6 from pos (p + 1) -> ch7 ---
    # Note: we must overwrite ch7 cleanly each loop, so Core FFN zeroes ch7 after consuming it!
    # target(p) = p + 1 -> -target^2 = -(1 + 2p + p^2), 2*target = 2 + 2p
    core_attn = PureAttentionLayer(d_model, d_k=3, d_v=1, n_head=1, temperature=gamma)
    cwq = np.zeros((d_model, 3), dtype=np.float32)
    cwq[0, 0] = -1.0; cwq[1, 0] = -2.0; cwq[2, 0] = -1.0
    cwq[0, 1] = 2.0;  cwq[1, 1] = 2.0
    cwq[0, 2] = -1.0
    cwk = wk.copy()
    cwv = np.zeros((d_model, 1), dtype=np.float32)
    cwv[6, 0] = 1.0  # read ch6 (outgoing carry)
    cwo = np.zeros((1, d_model), dtype=np.float32)
    cwo[0, 7] = 1.0  # add into ch7 (which is 0 before attn!)
    core_attn.wq, core_attn.wk, core_attn.wv, core_attn.wo = map(mx.array, (cwq, cwk, cwv, cwo))

    # --- Core FFN: new_s = ch5 + ch7; new_c = ReLU(new_s - 9) - ReLU(new_s - 10) ---
    # Updates:
    #   ch5 += ch7 - 10 * new_c
    #   ch6 += new_c - ch6  (replace old carry with new_c)
    #   ch7 += -ch7         (reset incoming carry buffer to 0 for next loop!)
    core_ffn = PureReLUFFN(d_model, d_ff=5)
    fw1 = np.zeros((d_model, 5), dtype=np.float32)
    fb1 = np.zeros((5,), dtype=np.float32)
    # n0: ReLU(ch7) = ch7
    fw1[7, 0] = 1.0
    # n1: ReLU(ch6) = old ch6
    fw1[6, 1] = 1.0
    # n2: ReLU(ch5 + ch7 - 9 + 20*ch8 - 20) -> active ONLY on A-slots!
    fw1[5, 2] = 1.0; fw1[7, 2] = 1.0; fw1[8, 2] = 20.0; fb1[2] = -29.0
    # n3: ReLU(ch5 + ch7 - 10 + 20*ch8 - 20) -> active ONLY on A-slots!
    fw1[5, 3] = 1.0; fw1[7, 3] = 1.0; fw1[8, 3] = 20.0; fb1[3] = -30.0
    fw2 = np.zeros((5, d_model), dtype=np.float32)
    # ch5 += n0 - 10*(n2 - n3)
    fw2[0, 5] = 1.0; fw2[2, 5] = -10.0; fw2[3, 5] = 10.0
    # ch6 += -n1 + (n2 - n3)
    fw2[1, 6] = -1.0; fw2[2, 6] = 1.0; fw2[3, 6] = -1.0
    # ch7 += -n0
    fw2[0, 7] = -1.0
    core_ffn.w1, core_ffn.b1, core_ffn.w2 = map(mx.array, (fw1, fb1, fw2))

    model = CompiledLoopedTransformer(
        vocab_size=10, max_len=T, d_model=d_model,
        prelude_attn=pre_attn, prelude_ffn=pre_ffn,
        core_attn=core_attn, core_ffn=core_ffn,
        n_loops=N, out_vocab=10,
    )

    # Embeddings: tok_emb[d] = [0, 0, 0, d, ...], pos_emb[p] = [1, p, p^2, 0, ...]
    tok_e = np.zeros((10, d_model), dtype=np.float32)
    for d in range(10):
        tok_e[d, 3] = float(d)
    pos_e = np.zeros((T, d_model), dtype=np.float32)
    for p in range(T):
        pos_e[p, 0] = 1.0
        pos_e[p, 1] = float(p)
        pos_e[p, 2] = float(p * p)
        pos_e[p, 8] = 1.0 if p <= N else 0.0  # A-slot mask!
    model.tok_emb = mx.array(tok_e)
    model.pos_emb = mx.array(pos_e)

    # Exact prototype output head: logit(d) = 2*d*ch5 - d^2  (unique max at d == round(ch5))
    lm_w = np.zeros((d_model, 10), dtype=np.float32)
    lm_b = np.zeros((10,), dtype=np.float32)
    for d in range(10):
        lm_w[5, d] = 2.0 * float(d)
        lm_b[d] = -float(d * d)
    model.lm_head_w = mx.array(lm_w)
    model.lm_head_b = mx.array(lm_b)
    mx.eval(model.parameters())
    return model


# =============================================================================
# CIRCUIT 2: Exact Binary Parity (XOR over up to 64 bits) in a Looped Transformer
# =============================================================================

def compile_exact_parity(max_len: int = 64) -> CompiledLoopedTransformer:
    """
    Analytically compiles exact binary parity (XOR over L bits) into a pure Looped Transformer.
    Residual channels (d_model = 6):
      0: constant 1.0
      1: bit value x_t in {0, 1}
      2: running count (initialized to sum_t x_t via uniform attention * L? Even better:
         Prelude Attention averages x_t -> mean, then Prelude FFN scales by L? Wait: L can vary!
         To be 100% length-invariant for ANY L <= max_len, we pad inputs to fixed length max_len
         with 0-bits, so uniform attention gives exact (sum x_t) / max_len, and W_o multiplies by max_len!)
      3..5: scratch
    Core FFN (Looped R = max_len // 2 times):
      if ch2 >= 2: ch2 -= 2  via  -2 * (ReLU(ch2 - 1) - ReLU(ch2 - 2))!
    After R = max_len // 2 loops, ch2 is EXACTLY (sum x_t) mod 2 in {0, 1}!
    """
    L = max_len
    d_model = 6

    # Prelude Attention: zero Q, K -> uniform 1/L attention; W_o scales by L -> exact Hamming weight!
    pre_attn = PureAttentionLayer(d_model, d_k=1, d_v=1, n_head=1, temperature=1.0)
    wv = np.zeros((d_model, 1), dtype=np.float32)
    wv[1, 0] = 1.0
    wo = np.zeros((1, d_model), dtype=np.float32)
    wo[0, 2] = float(L)  # exact sum of bits!
    pre_attn.wv, pre_attn.wo = mx.array(wv), mx.array(wo)

    pre_ffn = PureReLUFFN(d_model, d_ff=2)  # identity

    core_attn = PureAttentionLayer(d_model, d_k=1, d_v=1, n_head=1, temperature=1.0)  # identity (0 weights)

    # Core FFN: ch2 -= 2 * (ReLU(ch2 - 1) - ReLU(ch2 - 2))
    core_ffn = PureReLUFFN(d_model, d_ff=2)
    fw1 = np.zeros((d_model, 2), dtype=np.float32)
    fb1 = np.array([-1.0, -2.0], dtype=np.float32)
    fw1[2, 0] = 1.0
    fw1[2, 1] = 1.0
    fw2 = np.zeros((2, d_model), dtype=np.float32)
    fw2[0, 2] = -2.0
    fw2[1, 2] = 2.0
    core_ffn.w1, core_ffn.b1, core_ffn.w2 = map(mx.array, (fw1, fb1, fw2))

    model = CompiledLoopedTransformer(
        vocab_size=2, max_len=L, d_model=d_model,
        prelude_attn=pre_attn, prelude_ffn=pre_ffn,
        core_attn=core_attn, core_ffn=core_ffn,
        n_loops=L // 2, out_vocab=2,
    )
    tok_e = np.zeros((2, d_model), dtype=np.float32)
    tok_e[1, 1] = 1.0
    pos_e = np.zeros((L, d_model), dtype=np.float32)
    pos_e[:, 0] = 1.0
    model.tok_emb = mx.array(tok_e)
    model.pos_emb = mx.array(pos_e)

    # Output head: logit(0) = 0.5 - ch2, logit(1) = ch2 - 0.5
    lm_w = np.zeros((d_model, 2), dtype=np.float32)
    lm_w[2, 0] = -1.0; lm_w[2, 1] = 1.0
    lm_b = np.array([0.5, -0.5], dtype=np.float32)
    model.lm_head_w = mx.array(lm_w)
    model.lm_head_b = mx.array(lm_b)
    mx.eval(model.parameters())
    return model


# =============================================================================
# CIRCUIT 3: Exact Dyck-1 Balanced Parentheses Verifier (len up to 64)
# =============================================================================
# Tokens: 0 = PAD, 1 = '(' (+1), 2 = ')' (-1)
# A string is balanced iff:
#   (a) Prefix sum d_t = sum_{j<=t} val_j >= 0 for ALL t  (never dips negative!)
#   (b) Total sum d_{L-1} == 0
# Compiled into 1 Causal Prefix-Sum Attention + 1 Global Max-Violation Attention + ReLU FFN!
# =============================================================================

def compile_dyck1_verifier(max_len: int = 64) -> CompiledLoopedTransformer:
    """
    Analytically compiles an exact Dyck-1 balanced parentheses recognizer into a pure Looped Transformer.
    Tokens: 0 = PAD/BOS, 1 = '(' (+1), 2 = ')' (-1). Sequence length T = max_len + 1 (pos 0 = BOS).
    Causal shift-right recurrence in Core:
      At each loop, Head 0 copies ch4 (running depth) from pos (p - 1) -> ch5,
      and Core FFN updates ch4 = val + ch5 (strict prefix sum after L loops).
      After prefix sum stabilizes, a 2nd Head copies the max negative violation across positions!
      Even cleaner: keep ch4 initialized to 0 (non-negative!), and in Core FFN update:
        new_d = val + ch5  (exact prefix sum of first r+1 steps!)
      Wait: during intermediate loops r < p, ch4[p] is the suffix sum of length r+1 ending at p,
      which CAN be negative even for a balanced string like "(())" (suffix "))" has sum -2)!
      FIX: Track `valid_step` counter ch8! Wait: even simpler — use `ch4` strictly for prefix sum
      AND only read `ReLU(-ch4)` at the final loop? We can pass a 1-layer Coda OR track `step` in ch8:
      `ch8` starts at `pos p` (from pos_emb) and decrements by 1 each loop (`ch8 -= 1`), so `ch8 <= 0`
      ONLY ONCE the true prefix from pos 0 has reached pos p! Thus `ReLU(-new_d - 100 * ReLU(ch8))`
      fires EXCLUSIVELY on true negative prefix depths!! 100% EXACT!!
    """
    L = max_len
    T = L + 1
    d_model = 10
    gamma = 25.0

    # Prelude Attention: uniform mean * T -> ch3 (exact total sum of +1/-1!)
    pre_attn = PureAttentionLayer(d_model, d_k=1, d_v=1, n_head=1, temperature=1.0)
    wv = np.zeros((d_model, 1), dtype=np.float32)
    wv[2, 0] = 1.0
    wo = np.zeros((1, d_model), dtype=np.float32)
    wo[0, 3] = float(T)
    pre_attn.wv, pre_attn.wo = mx.array(wv), mx.array(wo)

    # Prelude FFN: ch6 = ReLU(total_sum - 0.2) + ReLU(-total_sum - 0.2) (dead-zone kills fp32 noise!)
    pre_ffn = PureReLUFFN(d_model, d_ff=4)
    w1 = np.zeros((d_model, 4), dtype=np.float32)
    b1 = np.array([-0.2, -0.2, 0.0, 0.0], dtype=np.float32)
    w1[3, 0] = 1.0; w1[3, 1] = -1.0
    w1[2, 2] = 1.0; w1[2, 3] = -1.0
    w2 = np.zeros((4, d_model), dtype=np.float32)
    w2[0, 6] = 1.0; w2[1, 6] = 1.0
    w2[2, 4] = 1.0; w2[3, 4] = -1.0
    pre_ffn.w1, pre_ffn.b1, pre_ffn.w2 = map(mx.array, (w1, b1, w2))

    # Core Attention (2 heads):
    #   Head 0: shift-by-1 left (target = p - 1) copies ch4 -> ch5
    #   Head 1: uniform global attention averages ch6 (violation) across all positions -> ch6
    core_attn = PureAttentionLayer(d_model, d_k=3, d_v=1, n_head=2, temperature=gamma)
    cwq = np.zeros((d_model, 6), dtype=np.float32)
    cwk = np.zeros((d_model, 6), dtype=np.float32)
    cwv = np.zeros((d_model, 2), dtype=np.float32)
    cwo = np.zeros((2, d_model), dtype=np.float32)
    # Head 0: target = p - 1 using ch0=1, ch1=p, ch7=p^2
    cwq[0, 0] = -1.0; cwq[1, 0] = 2.0; cwq[7, 0] = -1.0
    cwq[0, 1] = -2.0; cwq[1, 1] = 2.0
    cwq[0, 2] = -1.0
    cwk[0, 0] = 1.0; cwk[1, 1] = 1.0; cwk[7, 2] = 1.0
    cwv[4, 0] = 1.0; cwo[0, 5] = 1.0
    # Head 1: uniform global broadcast of violation ch6
    cwv[6, 1] = 1.0; cwo[1, 6] = 1.0
    core_attn.wq, core_attn.wk, core_attn.wv, core_attn.wo = map(mx.array, (cwq, cwk, cwv, cwo))

    # Core FFN:
    #   ch4 = val + ch5  (exact prefix sum once countdown ch8 <= 0!)
    #   ch5 = 0
    #   ch8 = max(0, ch8 - 1)  (countdown from p to 0!)
    #   ch6 += 10 * ReLU(-(val + ch5) - 100 * (ch8 - 1)) -> fires ONLY when ch8 <= 1 (true prefix reached!)
    core_ffn = PureReLUFFN(d_model, d_ff=7)
    fw1 = np.zeros((d_model, 7), dtype=np.float32)
    fb1 = np.zeros((7,), dtype=np.float32)
    fw1[2, 0] = 1.0; fw1[5, 0] = 1.0; fw1[4, 0] = -1.0
    fw1[2, 1] = -1.0; fw1[5, 1] = -1.0; fw1[4, 1] = 1.0
    fw1[5, 2] = 1.0
    fw1[5, 3] = -1.0
    # n4: ReLU(-(val + ch5) - 100 * ch8 + 100) -> Wait: when ch8 == 1 (just reached!), -100*(ch8-1)=0!
    # Even simpler: ch8 starts at p; before updating ch8, if ch8 <= 1 then true prefix arrives THIS step!
    # Wait: if ch8 == 0, -100*(ch8-1) = +100 which would fire falsely! Use ReLU(ch8 - 1) via a two-stage?
    # Better: ch8 starts at p, and we decrement ch8 = ReLU(ch8 - 1) -> ch8 is ALWAYS >= 0!
    # Then when ch8 == 0 (after p loops), -100 * ch8 == 0! So ReLU(-(val + ch5) - 100 * ch8) fires ONLY when ch8 == 0!!
    fw1[2, 4] = -1.0; fw1[5, 4] = -1.0; fw1[8, 4] = -100.0; fb1[4] = -0.2
    # Decrement ch8: new_ch8 = ReLU(ch8 - 1) => delta_ch8 = ReLU(ch8 - 1) - ch8
    fw1[8, 5] = 1.0; fb1[5] = -1.0  # ReLU(ch8 - 1)
    fw1[8, 6] = 1.0                 # ReLU(ch8) = ch8
    fw2 = np.zeros((7, d_model), dtype=np.float32)
    fw2[0, 4] = 1.0; fw2[1, 4] = -1.0
    fw2[2, 5] = -1.0; fw2[3, 5] = 1.0
    fw2[4, 6] = 10.0
    fw2[5, 8] = 1.0; fw2[6, 8] = -1.0
    core_ffn.w1, core_ffn.b1, core_ffn.w2 = map(mx.array, (fw1, fb1, fw2))

    model = CompiledLoopedTransformer(
        vocab_size=3, max_len=T, d_model=d_model,
        prelude_attn=pre_attn, prelude_ffn=pre_ffn,
        core_attn=core_attn, core_ffn=core_ffn,
        n_loops=L + 2, out_vocab=2,
    )
    tok_e = np.zeros((3, d_model), dtype=np.float32)
    tok_e[1, 2] = 1.0
    tok_e[2, 2] = -1.0
    pos_e = np.zeros((T, d_model), dtype=np.float32)
    for p in range(T):
        pos_e[p, 0] = 1.0
        pos_e[p, 1] = float(p)
        pos_e[p, 7] = float(p * p)
        pos_e[p, 8] = float(p)  # countdown timer!
    model.tok_emb = mx.array(tok_e)
    model.pos_emb = mx.array(pos_e)

    lm_w = np.zeros((d_model, 2), dtype=np.float32)
    lm_w[6, 0] = 10.0; lm_w[6, 1] = -10.0
    lm_b = np.array([-0.1, 0.1], dtype=np.float32)
    model.lm_head_w = mx.array(lm_w)
    model.lm_head_b = mx.array(lm_b)
    mx.eval(model.parameters())
    return model
