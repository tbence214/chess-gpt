from pathlib import Path

import chess
import pytest

import torch

from chessgpt.eval_legality import evaluate_model, last_token_argmax, teacher_forced_preds
from chessgpt.model import GPT, GPTConfig

from chessgpt.data import load_tokenized, movetext_to_uci
from chessgpt.eval_legality import classify_from, classify_to, evaluate_game, token_to_square
from chessgpt.tokenizer import EOS_ID, PAD_ID, TOKEN_TO_ID, encode

TEST_DATA = Path(__file__).parents[1] / "data" / "test"

# Castling (4. O-O), en passant is not here, so a second game covers it; promotion in a third
CASTLING_GAME = "1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. O-O Nf6 5. d3 d6 *"
EN_PASSANT_GAME = "1. e4 a6 2. e5 d5 3. exd6 *"
PROMOTION_GAME = "1. a4 b5 2. axb5 a6 3. bxa6 Bb7 4. axb7 Nc6 5. bxa8=Q *"


def oracle(ids: list[int]) -> list[int]:
    """'Cheating' predictor: always returns the true next token."""
    return ids[1:] + [PAD_ID]


def test_token_to_square():
    assert token_to_square(3) == 0      # a1
    assert token_to_square(66) == 63    # h8
    assert token_to_square(1) is None   # <bos>
    assert token_to_square(67) is None  # q


@pytest.mark.parametrize("movetext", [CASTLING_GAME, EN_PASSANT_GAME, PROMOTION_GAME])
def test_oracle_is_fully_legal_on_hand_games(movetext):
    ids = encode(movetext_to_uci(movetext))
    records = evaluate_game(ids, oracle(ids))
    assert len(records) == len(movetext_to_uci(movetext))
    assert all(r["from_ok"] and r["to_ok"] for r in records)


def test_promotion_ply_is_checked():
    ids = encode(movetext_to_uci(PROMOTION_GAME))
    records = evaluate_game(ids, oracle(ids))
    assert records[-1]["promo_ok"] is True
    assert all(r["promo_ok"] is None for r in records[:-1])


def test_shifted_oracle_is_caught():
    # Predictions shifted by one position must NOT look legal: proves the test is sensitive
    ids = encode(movetext_to_uci(CASTLING_GAME))
    shifted = ids[2:] + [PAD_ID, PAD_ID]
    records = evaluate_game(ids, shifted)
    assert not all(r["from_ok"] for r in records)


@pytest.mark.skipif(not TEST_DATA.exists(), reason="data/test not generated")
def test_oracle_is_fully_legal_on_real_test_games():
    tokens, offsets = load_tokenized(TEST_DATA)
    n_plies = 0
    for i in range(1000):
        ids = tokens[offsets[i]:offsets[i + 1]].tolist()
        records = evaluate_game(ids, oracle(ids))
        assert all(r["from_ok"] and r["to_ok"] for r in records), f"game {i}"
        promos = [r["promo_ok"] for r in records if r["promo_ok"] is not None]
        assert all(promos), f"game {i}"
        n_plies += len(records)
    assert n_plies > 50_000  # ~1000 games x ~68 plies


T = TOKEN_TO_ID  # shorthand: T["e4"] is the token id of square e4

# White knight on e2 is pinned to the king on e1 by the black rook on e7
PIN_FEN = "4k3/4r3/8/8/8/8/4N3/4K3 w - - 0 1"
# Black rook on d2 attacks d1, e2 and f2 around the white king on e1
KING_FEN = "4k3/8/8/8/8/8/3r4/4K3 w - - 0 1"


@pytest.mark.parametrize("fen, token, expected", [
    (chess.STARTING_FEN, T["g1"], "correct"),         # knight can jump out
    (chess.STARTING_FEN, T["e4"], "empty"),
    (chess.STARTING_FEN, T["e7"], "opponent_piece"),  # black pawn, but white to move
    (chess.STARTING_FEN, T["a1"], "immobile_piece"),  # rook boxed in
    (PIN_FEN,            T["e2"], "immobile_piece"),  # pinned knight has no legal move
    (chess.STARTING_FEN, EOS_ID, "end_of_game"),
    (chess.STARTING_FEN, T["q"],  "not_square"),
])
def test_classify_from(fen, token, expected):
    assert classify_from(chess.Board(fen), token) == expected


@pytest.mark.parametrize("fen, from_sq, token, expected", [
    (chess.STARTING_FEN, chess.G1, T["f3"], "legal"),
    (PIN_FEN,            chess.E2, T["c3"], "king_in_check"),  # pinned knight moves away
    (KING_FEN,           chess.E1, T["e2"], "king_in_check"),  # king steps into attack
    (chess.STARTING_FEN, chess.G1, T["g3"], "other_illegal"),  # not a knight jump
    (chess.STARTING_FEN, chess.G1, T["e2"], "other_illegal"),  # own pawn on target
    (chess.STARTING_FEN, chess.F1, T["c4"], "other_illegal"),  # bishop path blocked
    (chess.STARTING_FEN, chess.G1, EOS_ID,  "not_square"),
])
def test_classify_to(fen, from_sq, token, expected):
    assert classify_to(chess.Board(fen), from_sq, token) == expected


def test_always_eos_predictor_is_all_not_square():
    ids = encode(movetext_to_uci(CASTLING_GAME))
    records = evaluate_game(ids, [EOS_ID] * len(ids))
    assert all(r["from_cat"] == "end_of_game" and r["to_cat"] == "not_square" for r in records)


def test_context_fields_on_hand_games():
    castling = evaluate_game(*(lambda ids: (ids, oracle(ids)))(encode(movetext_to_uci(CASTLING_GAME))))
    assert castling[6]["castling"] and castling[6]["piece"] == "king"   # 4. O-O is ply 6
    assert castling[0]["piece"] == "pawn" and castling[0]["white_to_move"]
    assert not castling[1]["white_to_move"]

    ep = evaluate_game(*(lambda ids: (ids, oracle(ids)))(encode(movetext_to_uci(EN_PASSANT_GAME))))
    assert ep[4]["en_passant"] and ep[4]["capture"]                      # 3. exd6 is ply 4

    promo = evaluate_game(*(lambda ids: (ids, oracle(ids)))(encode(movetext_to_uci(PROMOTION_GAME))))
    assert promo[-1]["promotion"] and promo[-1]["capture"]               # 5. bxa8=Q


HAND_GAMES = [CASTLING_GAME, EN_PASSANT_GAME, PROMOTION_GAME]


def tiny_model() -> GPT:
    torch.manual_seed(0)
    model = GPT(GPTConfig(n_layer=2, n_embd=32, n_head=4, max_seq_len=64)).eval()
    with torch.no_grad():
        model.lm_head.weight.mul_(50)  # spread logits so argmax is not decided by float noise
    return model


def test_batched_predictions_match_prefix_predictions():
    # One pass over the whole game must give the same next-token predictions as
    # running every prefix separately: checks batching, padding and indexing
    model = tiny_model()
    games = [encode(movetext_to_uci(m)) for m in HAND_GAMES]
    for g, preds in zip(games, teacher_forced_preds(model, games, "cpu")):
        assert len(preds) == len(g) - 1
        prefixes = [g[: j + 1] for j in range(len(g) - 1)]
        assert last_token_argmax(model, prefixes, "cpu") == preds


def test_evaluate_model_records_are_consistent():
    model = tiny_model()
    games = [encode(movetext_to_uci(m)) for m in HAND_GAMES]
    records, n_mismatch = evaluate_model(model, games, "cpu")
    assert len(records) == sum(len(movetext_to_uci(m)) for m in HAND_GAMES)
    assert n_mismatch == 0
    for r in records:
        if r["full_legal"]:
            assert r["from_ok"]
        if not r["from_ok"]:
            assert r["full_fail"] == "from"