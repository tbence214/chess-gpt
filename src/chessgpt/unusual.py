"""Games that leave known openings: n random legal plies, then an engine continuation."""
import random

import chess
import chess.engine

STOCKFISH = "/usr/games/stockfish"


def generate_game(rng: random.Random, engine: chess.engine.SimpleEngine,
                  n_random: int, n_continue: int, depth: int = 2) -> list[str] | None:
    """Return UCI moves, or None if the game ends too early to be useful."""
    board = chess.Board()
    for _ in range(n_random):
        moves = list(board.legal_moves)
        if not moves:
            return None
        board.push(rng.choice(moves))
    game_key = object()  # new key -> engine gets 'ucinewgame', clears its hash -> reproducible
    for _ in range(n_continue):
        if board.is_game_over():
            break
        board.push(engine.play(board, chess.engine.Limit(depth=depth), game=game_key).move)
    if len(board.move_stack) < n_random + 10:
        return None
    return [m.uci() for m in board.move_stack]