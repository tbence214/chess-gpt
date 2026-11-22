"""Free-play strength test: the model plays full games against simple opponents."""
import math
import random

import chess
import torch

from chessgpt.eval_legality import PROMOTION_IDS, token_to_square
from chessgpt.model import GPT
from chessgpt.tokenizer import BOS_ID, VOCAB, encode

PROMOTION_PIECES = {"q": chess.QUEEN, "r": chess.ROOK, "b": chess.BISHOP, "n": chess.KNIGHT}


@torch.no_grad()
def next_logits(model: GPT, ids: list[int], device: str) -> torch.Tensor:
    return model(torch.tensor([ids], device=device))[0][0, -1].float()


def pick(logits: torch.Tensor, temperature: float, gen: torch.Generator) -> int:
    """Greedy for temperature 0, otherwise sample from softmax(logits / temperature)."""
    if temperature == 0:
        return int(logits.argmax())
    probs = torch.softmax(logits / temperature, dim=-1).cpu()
    return int(torch.multinomial(probs, 1, generator=gen))


def model_move(model: GPT, ids: list[int], board: chess.Board, device: str,
               gen: torch.Generator, max_attempts: int = 6,
               retry_temperature: float = 1.0) -> tuple[chess.Move | None, int]:
    """First attempt greedy, then up to max_attempts - 1 sampled retries.

    Returns (legal move or None, number of illegal attempts before it).
    Unmasked: the model's raw choice is checked against the rules.
    """
    for attempt in range(max_attempts):
        temp = 0.0 if attempt == 0 else retry_temperature
        f = pick(next_logits(model, ids, device), temp, gen)
        from_sq = token_to_square(f)
        if from_sq is None:
            continue
        t = pick(next_logits(model, ids + [f], device), temp, gen)
        to_sq = token_to_square(t)
        if to_sq is None:
            continue
        move = chess.Move(from_sq, to_sq)
        if move not in board.legal_moves:
            if chess.Move(from_sq, to_sq, chess.QUEEN) not in board.legal_moves:
                continue
            p = pick(next_logits(model, ids + [f, t], device), temp, gen)
            if p not in PROMOTION_IDS:
                continue
            move = chess.Move(from_sq, to_sq, PROMOTION_PIECES[VOCAB[p]])
        return move, attempt
    return None, max_attempts


def move_tokens(move: chess.Move) -> list[int]:
    return encode([move.uci()])[1:-1]  # drop <bos> and <eos>


def play_game(model: GPT, opponent, model_white: bool, device: str,
              gen: torch.Generator) -> dict:
    """One full game. `opponent(board) -> chess.Move`. Result is from the model's view."""
    board, ids, illegal = chess.Board(), [BOS_ID], 0
    model_color = chess.WHITE if model_white else chess.BLACK
    max_len = model.cfg.max_seq_len
    while True:
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            result = ("draw" if outcome.winner is None
                      else "win" if outcome.winner == model_color else "loss")
            reason = outcome.termination.name.lower()
            break
        if len(ids) + 3 > max_len:  # next move might not fit in the context
            result, reason = "draw", "context_limit"
            break
        if board.turn == model_color:
            move, n_bad = model_move(model, ids, board, device, gen)
            illegal += n_bad
            if move is None:
                result, reason = "loss", "illegal_moves"
                break
        else:
            move = opponent(board)
        ids += move_tokens(move)
        board.push(move)
    return {"model_white": model_white, "result": result, "reason": reason,
            "plies": len(board.move_stack), "illegal_attempts": illegal}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion k/n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


def random_opponent(rng: random.Random):
    return lambda board: rng.choice(list(board.legal_moves))