"""Decoder-only GPT with rotary position embeddings (RoPE)."""
import torch
import torch.nn as nn

import torch.nn.functional as F


class RotaryEmbedding(nn.Module):
    """Rotates pairs of dimensions of q/k by an angle proportional to position.

    Dimension i (first half) is paired with dimension i + D/2 (second half);
    pair i rotates with frequency base^(-2i/D).
    """

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even"
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        positions = torch.arange(max_seq_len).float()
        angles = torch.outer(positions, inv_freq)  # (max_seq_len, head_dim / 2)
        # Not learned and cheap to recompute, so not stored in checkpoints
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, n_head, seq_len, head_dim) -> same shape, rotated."""
        seq_len, half = x.size(-2), x.size(-1) // 2
        cos = self.cos[:seq_len].to(x.dtype)  # match dtype under mixed precision
        sin = self.sin[:seq_len].to(x.dtype)
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with RoPE; each token attends only to itself and the past."""

    def __init__(self, n_embd: int, n_head: int, max_seq_len: int):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)  # q, k, v in one matmul
        self.proj = nn.Linear(n_embd, n_embd, bias=False)     # merge heads back
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, n_embd) -> same shape."""
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, n_head, T, head_dim): each head works on its own slice
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q, k = self.rope(q), self.rope(k)  # position enters only through q and k
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # concatenate heads
        return self.proj(y)