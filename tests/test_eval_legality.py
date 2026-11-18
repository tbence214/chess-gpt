from pathlib import Path

import pytest

from chessgpt.data import load_tokenized, movetext_to_uci
from chessgpt.eval_legality import evaluate_game, token_to_square
from chessgpt.tokenizer import PAD_ID, encode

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