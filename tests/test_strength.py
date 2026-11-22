import random

import chess
import torch

from chessgpt.eval_strength import model_move, move_tokens, play_game, random_opponent, wilson
from chessgpt.model import GPT, GPTConfig
from chessgpt.tokenizer import BOS_ID, encode


def test_wilson_hand_computed():
    lo, hi = wilson(5, 10)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3
    lo, hi = wilson(0, 200)
    assert lo == 0.0 and 0.0 < hi < 0.03  # 0 wins still gives a non-zero upper bound


def test_move_tokens():
    assert move_tokens(chess.Move.from_uci("e2e4")) == encode(["e2e4"])[1:-1]
    assert len(move_tokens(chess.Move.from_uci("b7a8q"))) == 3


def test_model_move_is_always_legal_or_none():
    torch.manual_seed(0)
    model = GPT(GPTConfig(n_layer=2, n_embd=32, n_head=4, max_seq_len=64)).eval()
    gen = torch.Generator().manual_seed(0)
    board = chess.Board()
    move, n_bad = model_move(model, [BOS_ID], board, "cpu", gen)
    assert (move is None and n_bad == 6) or (move in board.legal_moves and 0 <= n_bad < 6)


def test_play_game_returns_valid_record():
    torch.manual_seed(0)
    model = GPT(GPTConfig(n_layer=2, n_embd=32, n_head=4, max_seq_len=64)).eval()
    gen = torch.Generator().manual_seed(0)
    rec = play_game(model, random_opponent(random.Random(0)), model_white=True, device="cpu", gen=gen)
    assert rec["result"] in {"win", "draw", "loss"}
    if rec["reason"] == "context_limit":
        assert rec["result"] == "draw"
    if rec["reason"] == "illegal_moves":
        assert rec["result"] == "loss"