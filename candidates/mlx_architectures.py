"""
Modular, strict-causal MLX byte-level Language Model architectures (vocab=256).
Supports:
  - Standard Pre-RMSNorm Transformer with RoPE, GQA, QK-Norm, ReLU^2 / SwiGLU / GELU,
    Value Residuals, U-Net skips, x0 residual mixing, Logit Softcapping, Causal Depthwise Conv1d.
  - Looping / Recurrent-Depth Architectures (Prelude -> Shared Recurrent Core x R -> Coda)
    with input injection, per-loop step embeddings, and progressive loop-depth unrolling!
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Optional

import mlx.core as mx
import mlx.nn as nn


@dataclass
class ModelConfig:
    arch_type: str = "standard"        # "standard" | "looped"
    vocab_size: int = 256
    d_model: int = 384
    n_layer: int = 6                   # used for "standard"
    n_head: int = 6
    n_kv_head: int = 6                 # GQA if < n_head
    mlp_ratio: float = 4.0
    mlp_act: str = "relu2"             # "relu2" | "swiglu" | "gelu"
    qk_norm: bool = True
    rope_theta: float = 10000.0
    tie_embeddings: bool = True
    logit_cap: float = 30.0            # 0.0 to disable
    use_conv: bool = False             # strict causal depthwise Conv1d before attn
    conv_kernel: int = 4
    conv_gated: bool = True            # gated linear vs lightweight SiLU depthwise conv
    conv_first_only: bool = False      # apply causal conv only in layer 0 (fast + local n-grams)
    conv_dilated: bool = False         # exponential dilation 2^layer for hierarchical byte receptive field
    conv_in_core: bool = False         # also put causal conv inside looped core
    fused_qkv: bool = False            # fuse wq/wk/wv into single matmul when n_head == n_kv_head
    mtp_head: bool = False             # auxiliary next-2-byte training head (discarded at eval)
    bigram_vocab: int = 0              # optional strict-causal hashed byte-bigram embedding table (e.g. 4096)
    value_residual: bool = False       # ResFormer: mix layer-0 V into every layer's V
    x0_residual: bool = False          # mix initial embedding x0 into every layer
    unet_skips: bool = False           # U-Net skip connections (standard arch)
    # Looping / Recurrent-Depth specific parameters
    n_prelude: int = 1
    n_loop_layers: int = 2
    n_loops: int = 3
    n_coda: int = 1
    loop_input_inject: bool = True     # inject prelude state at each loop step
    loop_step_emb: bool = True         # add learnable step embedding per loop iteration
    dropout: float = 0.0               # optional residual dropout (used only when model.training is True)
    diff_attn: bool = False            # Differential Attention (Ye et al. 2024): noise-canceling paired softmax
    mhc_lanes: int = 0                 # Manifold-Constrained Hyper-Connections (DeepSeek 2026): 0=off, 2 or 4 lanes
    deltanet_ratio: int = 0            # Gated DeltaNet hybrid (e.g., 3 = 2 DeltaNet + 1 Full Attn every 3 layers)
    dtype: str = "bfloat16"            # "bfloat16" | "float32"

    def to_dict(self):
        return asdict(self)


def get_mx_dtype(name: str):
    if name == "bfloat16":
        return mx.bfloat16
    if name == "float16":
        return mx.float16
    return mx.float32


class RMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


class CausalDepthwiseConv1d(nn.Module):
    """Strict causal depthwise 1D convolution via fused elementwise shifts (optional exponential dilation)."""

    def __init__(self, d_model: int, kernel_size: int = 4, gated: bool = True, dilation: int = 1):
        super().__init__()
        self.d_model = d_model
        self.kernel_size = kernel_size
        self.gated = gated
        self.dilation = dilation
        scale = 1.0 / math.sqrt(kernel_size)
        self.weight = mx.random.normal((kernel_size, d_model)) * scale
        if gated:
            self.gate = nn.Linear(d_model, d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        # x: (B, T, C)
        k = self.kernel_size
        d = self.dilation
        pad_left = (k - 1) * d
        xp = mx.pad(x, [(0, 0), (pad_left, 0), (0, 0)])
        T = x.shape[1]
        w = self.weight.astype(x.dtype)
        out = xp[:, 0:T, :] * w[0]
        for i in range(1, k):
            off = i * d
            out = out + xp[:, off : off + T, :] * w[i]
        if self.gated:
            return out * nn.sigmoid(self.gate(x))
        return nn.silu(out)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.d_model // cfg.n_head
        assert cfg.d_model % cfg.n_head == 0
        assert cfg.n_head % cfg.n_kv_head == 0
        self.scale = self.head_dim ** -0.5
        self.qk_norm = cfg.qk_norm
        self.rope_theta = cfg.rope_theta

        self.fused_qkv = cfg.fused_qkv and (cfg.n_head == cfg.n_kv_head)
        if self.fused_qkv:
            self.wqkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        else:
            self.wq = nn.Linear(cfg.d_model, cfg.n_head * self.head_dim, bias=False)
            self.wk = nn.Linear(cfg.d_model, cfg.n_kv_head * self.head_dim, bias=False)
            self.wv = nn.Linear(cfg.d_model, cfg.n_kv_head * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_head * self.head_dim, cfg.d_model, bias=False)

        if self.qk_norm:
            self.q_norm_w = mx.ones((self.head_dim,))
            self.k_norm_w = mx.ones((self.head_dim,))

        self.use_v_res = cfg.value_residual
        if self.use_v_res:
            self.v_lambda = mx.array([0.5])

        self.diff_attn = cfg.diff_attn
        if self.diff_attn:
            assert self.head_dim % 2 == 0, "diff_attn requires even head_dim"
            self.diff_dim = self.head_dim // 2
            self.diff_scale = self.diff_dim ** -0.5
            self.lambda_init = 0.35
            self.lambda_q1 = mx.random.normal((self.diff_dim,)) * 0.1
            self.lambda_k1 = mx.random.normal((self.diff_dim,)) * 0.1
            self.lambda_q2 = mx.random.normal((self.diff_dim,)) * 0.1
            self.lambda_k2 = mx.random.normal((self.diff_dim,)) * 0.1
            self.diff_norm_w = mx.ones((self.head_dim,))

    def __call__(self, x: mx.array, v0: Optional[mx.array] = None, causal: bool = True, attn_mask: Optional[mx.array] = None):
        B, T, C = x.shape
        if self.fused_qkv:
            qkv = self.wqkv(x)
            q, k, v = mx.split(qkv, 3, axis=-1)
            q = q.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(B, T, self.n_kv_head, self.head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(B, T, self.n_kv_head, self.head_dim).transpose(0, 2, 1, 3)
        else:
            q = self.wq(x).reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
            k = self.wk(x).reshape(B, T, self.n_kv_head, self.head_dim).transpose(0, 2, 1, 3)
            v = self.wv(x).reshape(B, T, self.n_kv_head, self.head_dim).transpose(0, 2, 1, 3)

        if v0 is None:
            v_first = v
        else:
            v_first = v0
            if self.use_v_res:
                lam = mx.sigmoid(self.v_lambda).astype(v.dtype)
                v = (1.0 - lam) * v + lam * v0

        if self.qk_norm:
            q = mx.fast.rms_norm(q, self.q_norm_w.astype(q.dtype), 1e-6)
            k = mx.fast.rms_norm(k, self.k_norm_w.astype(k.dtype), 1e-6)

        sdpa_mask = "causal" if (causal and attn_mask is None) else attn_mask
        if self.diff_attn:
            q1, q2 = q[..., : self.diff_dim], q[..., self.diff_dim :]
            k1, k2 = k[..., : self.diff_dim], k[..., self.diff_dim :]
            q1 = mx.fast.rope(q1, self.diff_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
            k1 = mx.fast.rope(k1, self.diff_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
            q2 = mx.fast.rope(q2, self.diff_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
            k2 = mx.fast.rope(k2, self.diff_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
            y1 = mx.fast.scaled_dot_product_attention(q1, k1, v, scale=self.diff_scale, mask=sdpa_mask)
            y2 = mx.fast.scaled_dot_product_attention(q2, k2, v, scale=self.diff_scale, mask=sdpa_mask)
            lam1 = mx.exp(mx.sum(self.lambda_q1 * self.lambda_k1))
            lam2 = mx.exp(mx.sum(self.lambda_q2 * self.lambda_k2))
            lam = (lam1 - lam2 + self.lambda_init).astype(y1.dtype)
            y = (y1 - lam * y2) * (1.0 - self.lambda_init)
            y = mx.fast.rms_norm(y, self.diff_norm_w.astype(y.dtype), 1e-6)
        else:
            q = mx.fast.rope(q, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
            k = mx.fast.rope(k, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=sdpa_mask)
        y = y.transpose(0, 2, 1, 3).reshape(B, T, C)
        return self.wo(y), v_first


class GatedDeltaNetMixer(nn.Module):
    """Fast causal Gated Delta-Rule Linear Attention (Yang et al. 2024/2025) for hybrid SLMs."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_alpha = nn.Linear(cfg.d_model, cfg.n_head, bias=True)   # forget/decay gate
        self.w_beta = nn.Linear(cfg.d_model, cfg.n_head, bias=True)    # delta-rule write gate
        self.w_out_gate = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.norm_w = mx.ones((self.head_dim,))
        self.scale = self.head_dim ** -0.5

    def __call__(self, x: mx.array, v0: Optional[mx.array] = None, causal: bool = True, attn_mask: Optional[mx.array] = None):
        B, T, C = x.shape
        q = self.wq(x).reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        k = self.wk(x).reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        v = self.wv(x).reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        # L2-normalize q, k for delta-rule stability
        q = q * mx.rsqrt(mx.sum(q * q, axis=-1, keepdims=True) + 1e-6)
        k = k * mx.rsqrt(mx.sum(k * k, axis=-1, keepdims=True) + 1e-6)
        # Parallel gated-decay causal attention form (exact O(T^2) parallel matmul for short T<=512 on Metal!)
        # log_alpha in (-4, 0) via log_sigmoid
        log_alpha = -nn.softplus(-self.w_alpha(x)).transpose(0, 2, 1)  # (B, H, T)
        beta = nn.sigmoid(self.w_beta(x)).transpose(0, 2, 1)[..., None]  # (B, H, T, 1)
        cs = mx.cumsum(log_alpha, axis=-1)  # (B, H, T)
        # Decay matrix D[i, j] = exp(cs[i] - cs[j]) for i >= j, 0 for i < j
        diff = cs[:, :, :, None] - cs[:, :, None, :]  # (B, H, T, T)
        idx = mx.arange(T)
        tril = (idx[:, None] >= idx[None, :])
        decay = mx.where(tril[None, None, :, :], mx.exp(mx.clip(diff, -20.0, 0.0)), mx.array(0.0, dtype=diff.dtype))
        scores = mx.matmul(q, k.transpose(0, 1, 3, 2)) * decay.astype(q.dtype)
        y = mx.matmul(scores, v * beta.astype(v.dtype))
        y = mx.fast.rms_norm(y, self.norm_w.astype(y.dtype), 1e-6)
        y = y.transpose(0, 2, 1, 3).reshape(B, T, C)
        y = y * nn.silu(self.w_out_gate(x))
        return self.wo(y), (v if v0 is None else v0)


def sinkhorn_doubly_stochastic(logits: mx.array, n_iters: int = 5) -> mx.array:
    """Project (n, n) matrix onto the Birkhoff polytope (doubly stochastic) for mHC stability."""
    m = mx.exp(logits - mx.max(logits, axis=-1, keepdims=True))
    for _ in range(n_iters):
        m = m / (mx.sum(m, axis=-1, keepdims=True) + 1e-6)
        m = m / (mx.sum(m, axis=-2, keepdims=True) + 1e-6)
    return m


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.act = cfg.mlp_act
        if self.act == "swiglu":
            hidden = int(cfg.d_model * cfg.mlp_ratio * 2 / 3)
            hidden = ((hidden + 63) // 64) * 64
            self.w1 = nn.Linear(cfg.d_model, hidden, bias=False)
            self.w2 = nn.Linear(cfg.d_model, hidden, bias=False)
            self.w3 = nn.Linear(hidden, cfg.d_model, bias=False)
        else:
            hidden = int(cfg.d_model * cfg.mlp_ratio)
            hidden = ((hidden + 63) // 64) * 64
            self.w1 = nn.Linear(cfg.d_model, hidden, bias=False)
            self.w3 = nn.Linear(hidden, cfg.d_model, bias=False)
            if self.act == "xielu":
                # Apertus xIELU (Huang & Schlag 2025): learnable alpha_p, alpha_n via softplus
                self.alpha_p_raw = mx.array([0.8])
                self.alpha_n_raw = mx.array([0.8])

    def __call__(self, x: mx.array) -> mx.array:
        if self.act == "swiglu":
            return self.w3(nn.silu(self.w1(x)) * self.w2(x))
        elif self.act == "relu2":
            h = nn.relu(self.w1(x))
            return self.w3(h * h)
        elif self.act == "xielu":
            h = self.w1(x)
            ap = nn.softplus(self.alpha_p_raw).astype(h.dtype)
            an = nn.softplus(self.alpha_n_raw).astype(h.dtype)
            pos = ap * h * h + 0.5 * h
            neg = an * (mx.exp(mx.minimum(h, mx.array(0.0, dtype=h.dtype))) - 1.0 - h) + 0.5 * h
            y = mx.where(h > 0, pos, neg)
            return self.w3(y)
        else:
            return self.w3(nn.gelu(self.w1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, use_conv: bool = False, conv_dilation: int = 1, use_deltanet: bool = False):
        super().__init__()
        self.use_conv = use_conv
        self.mhc_lanes = cfg.mhc_lanes
        if use_conv:
            self.conv_norm = RMSNorm(cfg.d_model)
            self.conv = CausalDepthwiseConv1d(cfg.d_model, cfg.conv_kernel, gated=cfg.conv_gated, dilation=conv_dilation)
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = GatedDeltaNetMixer(cfg) if use_deltanet else CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg)
        self.drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else None
        if self.mhc_lanes > 1:
            n = self.mhc_lanes
            # Initialize near-identity doubly stochastic mixing (eye * 4.0) + uniform lane read/write
            self.mhc_res1 = mx.eye(n) * 4.0
            self.mhc_pre1 = mx.zeros((n,))
            self.mhc_post1 = mx.ones((n,)) / n
            self.mhc_res2 = mx.eye(n) * 4.0
            self.mhc_pre2 = mx.zeros((n,))
            self.mhc_post2 = mx.ones((n,)) / n

    def _mhc_step(self, H: mx.array, res_logits: mx.array, pre_logits: mx.array, post_w: mx.array, fn):
        # H: (B, T, n, C)
        M = sinkhorn_doubly_stochastic(res_logits).astype(H.dtype)   # (n, n)
        w_pre = mx.softmax(pre_logits, axis=-1).astype(H.dtype)      # (n,)
        x_in = mx.sum(H * w_pre[None, None, :, None], axis=2)        # (B, T, C)
        out = fn(x_in)
        if isinstance(out, tuple):
            y, extra = out
        else:
            y, extra = out, None
        # Mix lanes along Birkhoff manifold: H_mix[b,t,i,c] = sum_j M[i,j] H[b,t,j,c]
        H_mix = mx.einsum("ij,btjc->btic", M, H)
        w_post = nn.sigmoid(post_w).astype(H.dtype) * 2.0
        H_out = H_mix + y[:, :, None, :] * w_post[None, None, :, None]
        return (H_out, extra) if extra is not None else H_out

    def __call__(self, x: mx.array, v0: Optional[mx.array] = None, causal: bool = True, attn_mask: Optional[mx.array] = None):
        if self.mhc_lanes > 1:
            # x is H: (B, T, n, C)
            if self.use_conv:
                # Apply causal conv on lane-0 read and broadcast back
                x_c = mx.mean(x, axis=2)
                c_out = self.conv(self.conv_norm(x_c))
                x = x + c_out[:, :, None, :] / self.mhc_lanes
            def attn_fn(xin):
                ao, vf = self.attn(self.norm1(xin), v0=v0, causal=causal, attn_mask=attn_mask)
                if self.drop is not None:
                    ao = self.drop(ao)
                return ao, vf
            x, v_first = self._mhc_step(x, self.mhc_res1, self.mhc_pre1, self.mhc_post1, attn_fn)
            def mlp_fn(xin):
                mo = self.mlp(self.norm2(xin))
                if self.drop is not None:
                    mo = self.drop(mo)
                return mo
            x = self._mhc_step(x, self.mhc_res2, self.mhc_pre2, self.mhc_post2, mlp_fn)
            return x, v_first

        if self.use_conv:
            x = x + self.conv(self.conv_norm(x))
        attn_out, v_first = self.attn(self.norm1(x), v0=v0, causal=causal, attn_mask=attn_mask)
        if self.drop is not None:
            attn_out = self.drop(attn_out)
        x = x + attn_out
        mlp_out = self.mlp(self.norm2(x))
        if self.drop is not None:
            mlp_out = self.drop(mlp_out)
        x = x + mlp_out
        return x, v_first


class ByteLM(nn.Module):
    """Unified byte-level LM supporting both Standard and Looped (Recurrent-Depth) architectures."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if cfg.bigram_vocab > 0:
            self.wbe = nn.Embedding(cfg.bigram_vocab, cfg.d_model)
        self.emb_norm = RMSNorm(cfg.d_model)

        if cfg.arch_type == "standard":
            self.blocks = [
                TransformerBlock(
                    cfg,
                    use_conv=(cfg.use_conv and (i == 0 or not cfg.conv_first_only)),
                    conv_dilation=(2 ** i if cfg.conv_dilated else 1),
                    use_deltanet=(cfg.deltanet_ratio > 0 and ((i + 1) % cfg.deltanet_ratio != 0)),
                )
                for i in range(cfg.n_layer)
            ]
            if cfg.x0_residual:
                self.x0_lambdas = mx.zeros((cfg.n_layer,))
            if cfg.unet_skips:
                self.n_skips = cfg.n_layer // 2
                self.skip_weights = mx.zeros((self.n_skips,))
        elif cfg.arch_type == "looped":
            self.prelude = [TransformerBlock(cfg, use_conv=cfg.use_conv) for _ in range(cfg.n_prelude)]
            self.core = [TransformerBlock(cfg, use_conv=cfg.conv_in_core) for _ in range(cfg.n_loop_layers)]
            self.coda = [TransformerBlock(cfg, use_conv=False) for _ in range(cfg.n_coda)]
            max_loops = max(cfg.n_loops, 8)
            if cfg.loop_input_inject:
                self.inject_alpha = mx.full((max_loops,), 0.25)
                self.inject_norm = RMSNorm(cfg.d_model)
            if cfg.loop_step_emb:
                self.loop_embs = mx.random.normal((max_loops, cfg.d_model)) * 0.02
            if cfg.x0_residual:
                self.x0_coda_alpha = mx.array([0.1])
        else:
            raise ValueError(f"Unknown arch_type: {cfg.arch_type}")

        self.norm_f = RMSNorm(cfg.d_model)
        if not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.mtp_head:
            self.mtp_proj = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self._init_weights()

    def _init_weights(self):
        # Proper small-std embedding init (MLX nn.Embedding defaults to std=1.0, which blows up tied logits!)
        cfg = self.cfg
        self.wte.weight = mx.random.normal((cfg.vocab_size, cfg.d_model)) * 0.02
        if cfg.bigram_vocab > 0:
            self.wbe.weight = mx.random.normal((cfg.bigram_vocab, cfg.d_model)) * 0.01
        if not cfg.tie_embeddings:
            self.lm_head.weight = mx.random.normal(self.lm_head.weight.shape) * 0.01
        if cfg.mtp_head:
            self.mtp_proj.weight = mx.random.normal(self.mtp_proj.weight.shape) * 0.01
        # Zero-init output projections (wo, w3) for clean residual highway at step 0 (muP / NanoGPT speedrun)
        if cfg.arch_type == "standard":
            all_blocks = self.blocks
        else:
            all_blocks = self.prelude + self.core + self.coda
        for blk in all_blocks:
            blk.attn.wo.weight = mx.zeros_like(blk.attn.wo.weight)
            blk.mlp.w3.weight = mx.zeros_like(blk.mlp.w3.weight)

    def __call__(self, idx: mx.array, active_loops: Optional[int] = None, causal: bool = True, attn_mask: Optional[mx.array] = None) -> mx.array:
        cfg = self.cfg
        emb = self.wte(idx)
        if cfg.bigram_vocab > 0:
            # Strict causal previous byte: prev[:, 0] = 0, prev[:, t] = idx[:, t-1]
            prev = mx.pad(idx[:, :-1], [(0, 0), (1, 0)])
            # Deterministic multiplicative hash into [0, bigram_vocab)
            bi_idx = (prev * 257 + idx * 31) % cfg.bigram_vocab
            emb = emb + self.wbe(bi_idx)
        x = self.emb_norm(emb)
        x0 = x
        v0 = None
        if cfg.mhc_lanes > 1:
            x = mx.broadcast_to(x[:, :, None, :], (x.shape[0], x.shape[1], cfg.mhc_lanes, x.shape[2]))
            x0 = x

        if cfg.arch_type == "standard":
            skips = []
            half = cfg.n_layer // 2
            for i, blk in enumerate(self.blocks):
                if cfg.unet_skips and i >= cfg.n_layer - half and len(skips) > 0:
                    sw = self.skip_weights[i - (cfg.n_layer - half)].astype(x.dtype)
                    x = x + sw * skips.pop()
                if cfg.x0_residual:
                    lam = self.x0_lambdas[i].astype(x.dtype)
                    x = x + lam * x0
                x, v_first = blk(x, v0=v0, causal=causal, attn_mask=attn_mask)
                if v0 is None:
                    v0 = v_first
                if cfg.unet_skips and i < half:
                    skips.append(x)
        else:
            # Prelude
            for blk in self.prelude:
                x, v_first = blk(x, v0=v0, causal=causal, attn_mask=attn_mask)
                if v0 is None:
                    v0 = v_first
            h_pre = x
            # Recurrent Core looped R times
            n_loops = active_loops if active_loops is not None else cfg.n_loops
            for r in range(n_loops):
                if cfg.loop_input_inject and r > 0:
                    alpha = self.inject_alpha[r].astype(x.dtype)
                    x = self.inject_norm(x + alpha * h_pre)
                if cfg.loop_step_emb:
                    x = x + self.loop_embs[r].astype(x.dtype)
                for blk in self.core:
                    x, _ = blk(x, v0=v0, causal=causal, attn_mask=attn_mask)
            # Coda
            if cfg.x0_residual:
                x = x + self.x0_coda_alpha.astype(x.dtype) * x0
            for blk in self.coda:
                x, _ = blk(x, v0=v0, causal=causal, attn_mask=attn_mask)

        if cfg.mhc_lanes > 1:
            x = mx.mean(x, axis=2)
        x = self.norm_f(x)
        if cfg.tie_embeddings:
            logits = (x @ self.wte.weight.T) * (1.0 / math.sqrt(cfg.d_model))
        else:
            logits = self.lm_head(x)

        if cfg.logit_cap and cfg.logit_cap > 0.0:
            cap = cfg.logit_cap
            logits = cap * mx.tanh(logits / cap)
        return logits

    def forward_with_mtp(self, idx: mx.array, active_loops: Optional[int] = None):
        cfg = self.cfg
        emb = self.wte(idx)
        if cfg.bigram_vocab > 0:
            prev = mx.pad(idx[:, :-1], [(0, 0), (1, 0)])
            bi_idx = (prev * 257 + idx * 31) % cfg.bigram_vocab
            emb = emb + self.wbe(bi_idx)
        x = self.emb_norm(emb)
        x0 = x
        v0 = None
        if cfg.arch_type == "standard":
            skips = []
            half = cfg.n_layer // 2
            for i, blk in enumerate(self.blocks):
                if cfg.unet_skips and i >= cfg.n_layer - half and len(skips) > 0:
                    sw = self.skip_weights[i - (cfg.n_layer - half)].astype(x.dtype)
                    x = x + sw * skips.pop()
                if cfg.x0_residual:
                    lam = self.x0_lambdas[i].astype(x.dtype)
                    x = x + lam * x0
                x, v_first = blk(x, v0=v0)
                if v0 is None:
                    v0 = v_first
                if cfg.unet_skips and i < half:
                    skips.append(x)
        else:
            for blk in self.prelude:
                x, v_first = blk(x, v0=v0)
                if v0 is None:
                    v0 = v_first
            h_pre = x
            n_loops = active_loops if active_loops is not None else cfg.n_loops
            for r in range(n_loops):
                if cfg.loop_input_inject and r > 0:
                    alpha = self.inject_alpha[r].astype(x.dtype)
                    x = self.inject_norm(x + alpha * h_pre)
                if cfg.loop_step_emb:
                    x = x + self.loop_embs[r].astype(x.dtype)
                for blk in self.core:
                    x, _ = blk(x, v0=v0)
            if cfg.x0_residual:
                x = x + self.x0_coda_alpha.astype(x.dtype) * x0
            for blk in self.coda:
                x, _ = blk(x, v0=v0)
        if cfg.mhc_lanes > 1:
            x = mx.mean(x, axis=2)
        x = self.norm_f(x)
        logits = (x @ self.wte.weight.T) * (1.0 / math.sqrt(cfg.d_model)) if cfg.tie_embeddings else self.lm_head(x)
        mtp_logits = self.mtp_proj(x)
        if cfg.logit_cap and cfg.logit_cap > 0.0:
            cap = cfg.logit_cap
            logits = cap * mx.tanh(logits / cap)
            mtp_logits = cap * mx.tanh(mtp_logits / cap)
        return logits, mtp_logits


def count_params(model: nn.Module) -> int:
    from mlx.utils import tree_flatten
    return sum(v.size for _, v in tree_flatten(model.parameters()))
