import math

import torch

from chessgpt.model import RotaryEmbedding


def test_rope_hand_computed_2d():
    # head_dim = 2 -> one pair with frequency 1: position p rotates by p radians
    rope = RotaryEmbedding(head_dim=2, max_seq_len=4)
    x = torch.tensor([1.0, 0.0]).repeat(1, 1, 4, 1)  # (1, 1, 4, 2), same vector at each position
    out = rope(x)
    for p in range(4):
        expected = torch.tensor([math.cos(p), math.sin(p)])
        assert torch.allclose(out[0, 0, p], expected, atol=1e-6)


def test_rope_position_zero_is_identity():
    rope = RotaryEmbedding(head_dim=64, max_seq_len=16)
    x = torch.randn(2, 3, 16, 64)
    assert torch.allclose(rope(x)[:, :, 0], x[:, :, 0])


def test_rope_preserves_length():
    rope = RotaryEmbedding(head_dim=64, max_seq_len=16)
    x = torch.randn(2, 3, 16, 64)
    assert torch.allclose(rope(x).norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_rope_score_depends_only_on_relative_position():
    rope = RotaryEmbedding(head_dim=64, max_seq_len=32)
    q = torch.randn(64).repeat(1, 1, 32, 1)  # same query vector at every position
    k = torch.randn(64).repeat(1, 1, 32, 1)  # same key vector at every position
    rq, rk = rope(q)[0, 0], rope(k)[0, 0]
    # positions (5, 3) and (20, 18) have the same distance -> same score
    assert torch.allclose(rq[5] @ rk[3], rq[20] @ rk[18], atol=1e-4)
    # a different distance gives a different score
    assert not torch.allclose(rq[5] @ rk[3], rq[5] @ rk[0], atol=1e-4)