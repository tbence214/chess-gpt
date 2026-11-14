"""Decoder-only GPT with rotary position embeddings (RoPE)."""
import torch
import torch.nn as nn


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