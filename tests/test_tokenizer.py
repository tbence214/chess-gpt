import pytest

from chessgpt.data import movetext_to_uci
from chessgpt.tokenizer import (
    BOS_ID, EOS_ID, PAD_ID, SQUARE_OFFSET, TOKEN_TO_ID, VOCAB, VOCAB_SIZE, decode, encode,
)


def test_vocab_size_and_uniqueness():
    assert VOCAB_SIZE == 71
    assert len(set(VOCAB)) == 71
    assert (PAD_ID, BOS_ID, EOS_ID) == (0, 1, 2)


def test_square_ids_match_python_chess_index():
    import chess
    assert TOKEN_TO_ID["a1"] - SQUARE_OFFSET == chess.A1
    assert TOKEN_TO_ID["e4"] - SQUARE_OFFSET == chess.E4
    assert TOKEN_TO_ID["h8"] - SQUARE_OFFSET == chess.H8


def test_encode_hand_computed():
    # e2 = 3 + 4 + 8*1 = 15, e4 = 3 + 4 + 8*3 = 31
    assert encode(["e2e4"]) == [BOS_ID, 15, 31, EOS_ID]


def test_encode_promotion_adds_third_token():
    # b7 = 3 + 1 + 8*6 = 52, a8 = 3 + 0 + 8*7 = 59, q = 67
    assert encode(["b7a8q"]) == [BOS_ID, 52, 59, 67, EOS_ID]


def test_round_trip_on_real_game_with_promotion():
    moves = movetext_to_uci("1. a4 b5 2. axb5 a6 3. bxa6 Bb7 4. axb7 Nc6 5. bxa8=Q *")
    assert decode(encode(moves)) == moves


def test_decode_ignores_padding():
    ids = encode(["e2e4", "e7e5"]) + [PAD_ID] * 5
    assert decode(ids) == ["e2e4", "e7e5"]


@pytest.mark.parametrize("bad", ["e2", "e2e9", "e7e8k", "z1a2", "e2e4qq"])
def test_encode_rejects_invalid_moves(bad):
    with pytest.raises(ValueError):
        encode([bad])


def test_decode_rejects_malformed_sequence():
    # a lone square followed by <eos> is not a complete move
    with pytest.raises(ValueError):
        decode([BOS_ID, 15, EOS_ID])