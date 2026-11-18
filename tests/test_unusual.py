import random
from pathlib import Path

import chess
import chess.engine
import pytest

from chessgpt.unusual import STOCKFISH, generate_game

pytestmark = pytest.mark.skipif(not Path(STOCKFISH).exists(), reason="Stockfish not installed")


@pytest.fixture(scope="module")
def engine():
    eng = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
    yield eng
    eng.quit()


def test_generated_game_is_legal_and_long_enough(engine):
    moves = generate_game(random.Random(0), engine, n_random=10, n_continue=40)
    assert moves is not None and len(moves) >= 20
    board = chess.Board()
    for m in moves:
        board.push_uci(m)  # raises on an illegal move


def test_generation_is_reproducible(engine):
    a = generate_game(random.Random(1), engine, n_random=10, n_continue=15)
    b = generate_game(random.Random(1), engine, n_random=10, n_continue=15)
    c = generate_game(random.Random(2), engine, n_random=10, n_continue=15)
    assert a == b              # same seed -> identical game, engine part included
    assert a[:10] != c[:10]    # different seed -> different random opening