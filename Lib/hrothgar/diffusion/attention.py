"""Full scaled-dot-product attention for the diffusion UNets.

The vendored ``denoising_diffusion_pytorch`` ships two attention blocks:
``LinearAttention`` (a linearized global-context approximation) and ``Attention``
(full softmax, but with a fixed ``heads × dim_head`` width that can bottleneck
the residual stream — e.g. 4×32 = 128 dims on a 1024-dim mid block).  This module
provides a modern full-attention block built on
:func:`torch.nn.functional.scaled_dot_product_attention` with QK-Norm and heads
that scale with channel width (``heads = dim // dim_head``), so attention runs at
full residual width.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SDPAAttention(nn.Module):
    """Multi-head scaled-dot-product attention over spatial tokens.

    Input/output are ``(B, C, H, W)``; the ``H*W`` spatial positions are the
    tokens.  ``heads = C // dim_head`` so the concatenated head width equals ``C``
    (no bottleneck).  QK-Norm (LayerNorm over the head dim) stabilises attention
    with many heads.
    """

    def __init__(self, dim: int, dim_head: int = 32, qk_norm: bool = True):
        super().__init__()
        if dim % dim_head != 0:
            raise ValueError(f"dim {dim} must be divisible by dim_head {dim_head}")
        self.dim = dim
        self.dim_head = dim_head
        self.heads = dim // dim_head
        inner_dim = self.heads * dim_head  # == dim
        self.to_q = nn.Conv2d(dim, inner_dim, 1, bias=False)
        self.to_k = nn.Conv2d(dim, inner_dim, 1, bias=False)
        self.to_v = nn.Conv2d(dim, inner_dim, 1, bias=False)
        self.to_out = nn.Conv2d(inner_dim, dim, 1)
        self.q_norm = nn.LayerNorm(dim_head) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(dim_head) if qk_norm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q = self.to_q(x).reshape(b, self.heads, self.dim_head, h * w).transpose(-1, -2)
        k = self.to_k(x).reshape(b, self.heads, self.dim_head, h * w).transpose(-1, -2)
        v = self.to_v(x).reshape(b, self.heads, self.dim_head, h * w).transpose(-1, -2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-1, -2).reshape(b, self.heads * self.dim_head, h, w)
        return self.to_out(out)
