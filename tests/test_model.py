import math

import torch
import torch.nn.functional as F

from chessgpt.model import CausalSelfAttention, RotaryEmbedding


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


def manual_causal_attention(q, k, v):
    """Reference: explicit scores, lower-triangular mask, softmax."""
    T = q.size(-2)
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
    scores = scores.masked_fill(~mask, float("-inf"))
    return scores.softmax(dim=-1) @ v


def test_fused_attention_matches_manual_reference():
    q, k, v = (torch.randn(2, 4, 10, 16) for _ in range(3))
    fused = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(fused, manual_causal_attention(q, k, v), atol=1e-5)


def test_first_position_attends_only_to_itself():
    # position 0 can only see itself, so its output is exactly its own v
    q, k, v = (torch.randn(1, 1, 5, 8) for _ in range(3))
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(out[0, 0, 0], v[0, 0, 0], atol=1e-6)


def test_attention_output_shape():
    attn = CausalSelfAttention(n_embd=32, n_head=4, max_seq_len=16)
    x = torch.randn(2, 12, 32)
    assert attn(x).shape == (2, 12, 32)


def test_future_tokens_do_not_affect_past_outputs():
    # Also covers right padding: tokens appended after position 6 change nothing before it
    torch.manual_seed(0)
    attn = CausalSelfAttention(n_embd=32, n_head=4, max_seq_len=16)
    x = torch.randn(1, 12, 32)
    x_changed = x.clone()
    x_changed[:, 6:] = torch.randn(1, 6, 32)  # overwrite the "future"
    out, out_changed = attn(x), attn(x_changed)
    assert torch.allclose(out[:, :6], out_changed[:, :6], atol=1e-6)
    assert not torch.allclose(out[:, 6:], out_changed[:, 6:], atol=1e-6)