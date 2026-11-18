"""Legality evaluation of next-token predictions under teacher forcing."""
from collections import defaultdict

import chess
import torch

from chessgpt.model import GPT, GPTConfig
from chessgpt.tokenizer import BOS_ID, EOS_ID, SQUARE_OFFSET, TOKEN_TO_ID, decode
from chessgpt.train import collate_games

PROMOTION_IDS = {TOKEN_TO_ID[p] for p in "qrbn"}


def token_to_square(token_id: int) -> int | None:
    """Token id -> python-chess square index, or None if the token is not a square."""
    square = token_id - SQUARE_OFFSET
    return square if 0 <= square < 64 else None


def classify_from(board: chess.Board, token_id: int) -> str:
    """Category of a predicted from-square in the current position."""
    if token_id == EOS_ID:
        return "end_of_game"  # predicts resignation/end, not a rule violation
    square = token_to_square(token_id)
    if square is None:
        return "not_square"
    piece = board.piece_at(square)
    if piece is None:
        return "empty"
    if piece.color != board.turn:
        return "opponent_piece"
    if not any(m.from_square == square for m in board.legal_moves):
        return "immobile_piece"
    return "correct"


def classify_to(board: chess.Board, from_square: int, token_id: int,
                promotion: int | None = None) -> str:
    """Category of a predicted to-square, given the (true) from-square."""
    to_square = token_to_square(token_id)
    if to_square is None:
        return "not_square"
    move = chess.Move(from_square, to_square, promotion)
    if move in board.legal_moves:
        return "legal"
    if board.is_pseudo_legal(move):
        return "king_in_check"  # the piece may move like this, but the own king is left in check
    return "other_illegal"


def evaluate_game(ids: list[int], preds: list[int]) -> list[dict]:
    """Classify the model's predictions for every ply of one game.

    ids:   the true game, <bos> ... <eos>
    preds: preds[j] is the predicted token for position j + 1
           (the argmax of the model output at position j)
    Returns one record per ply.
    """
    assert ids[0] == BOS_ID and ids[-1] == EOS_ID, "game must start with <bos> and end with <eos>"
    assert len(preds) >= len(ids) - 1, "need a prediction for every position after <bos>"

    board = chess.Board()
    records = []
    pos = 1  # token index of the current move's from-square
    for ply, uci in enumerate(decode(ids)):
        true_move = chess.Move.from_uci(uci)
        # Alignment guard: the token at `pos` must be this move's from-square
        assert token_to_square(ids[pos]) == true_move.from_square, f"misaligned at ply {ply}"

        from_pred, to_pred = preds[pos - 1], preds[pos]
        promotion = chess.QUEEN if true_move.promotion else None
        from_cat = classify_from(board, from_pred)
        to_cat = classify_to(board, true_move.from_square, to_pred, promotion)
        promo_ok = preds[pos + 1] in PROMOTION_IDS if true_move.promotion else None

        records.append({
            "ply": ply,
            "pos": pos,
            "white_to_move": board.turn == chess.WHITE,
            "piece": chess.piece_name(board.piece_type_at(true_move.from_square)),
            "in_check": board.is_check(),
            "capture": board.is_capture(true_move),
            "castling": board.is_castling(true_move),
            "en_passant": board.is_en_passant(true_move),
            "promotion": bool(true_move.promotion),
            "from_pred": from_pred,
            "to_pred": to_pred,
            "from_cat": from_cat,
            "to_cat": to_cat,
            "from_ok": from_cat == "correct",
            "to_ok": to_cat == "legal",
            "promo_ok": promo_ok,
        })
        board.push(true_move)
        pos += 3 if true_move.promotion else 2

    # Alignment guard: after the last move we must be exactly at <eos>
    assert ids[pos] == EOS_ID and pos == len(ids) - 1, "did not end at <eos>"
    return records


def load_model(path: str, device: str, random_init: bool = False, seed: int = 0) -> GPT:
    """Load a checkpoint; with random_init, build the same architecture untrained (baseline)."""
    ckpt = torch.load(path, map_location="cpu")
    torch.manual_seed(seed)
    model = GPT(GPTConfig(**ckpt["config"]["model"]))
    if not random_init:
        model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def chunk_by_tokens(seqs: list[list[int]], max_tokens: int) -> list[list[int]]:
    """Group sequence indices into batches of similar length within a token budget."""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    chunks, chunk = [], []
    for i in order:
        if chunk and (len(chunk) + 1) * len(seqs[i]) > max_tokens:
            chunks.append(chunk)
            chunk = []
        chunk.append(i)
    if chunk:
        chunks.append(chunk)
    return chunks


@torch.no_grad()
def teacher_forced_preds(model: GPT, games: list[list[int]], device: str,
                         max_tokens: int = 32768) -> list[list[int]]:
    """For each game: preds[j] = argmax of the model output at position j (input = game minus <eos>)."""
    inputs = [g[:-1] for g in games]
    out: list[list[int]] = [[] for _ in games]
    for chunk in chunk_by_tokens(inputs, max_tokens):
        batch = collate_games([torch.tensor(inputs[i]) for i in chunk]).to(device)
        argmax = model(batch)[0].argmax(dim=-1).cpu()
        for row, i in enumerate(chunk):
            out[i] = argmax[row, : len(inputs[i])].tolist()
    return out


@torch.no_grad()
def last_token_argmax(model: GPT, prefixes: list[list[int]], device: str,
                      max_tokens: int = 32768) -> list[int]:
    """For each prefix: the argmax prediction for the token that follows it."""
    out = [0] * len(prefixes)
    for chunk in chunk_by_tokens(prefixes, max_tokens):
        batch = collate_games([torch.tensor(prefixes[i]) for i in chunk]).to(device)
        logits = model(batch)[0]
        last = torch.tensor([len(prefixes[i]) - 1 for i in chunk], device=device)
        preds = logits[torch.arange(len(chunk), device=device), last].argmax(dim=-1).tolist()
        for i, p in zip(chunk, preds):
            out[i] = p
    return out


def evaluate_model(model: GPT, games: list[list[int]], device: str) -> tuple[list[dict], int]:
    """Teacher-forced per-ply records plus full-move legality (model picks both tokens).

    Returns (records, n_mismatch). n_mismatch counts plies where the model's own
    from-square equals the true one but its to-square differs between the two
    passes; it must be 0, otherwise batching or indexing is broken.
    """
    preds = teacher_forced_preds(model, games, device)
    records = []
    for g, (ids, p) in enumerate(zip(games, preds)):
        for r in evaluate_game(ids, p):
            r.update(game=g, full_to_pred=None, full_legal=False, full_fail="from")
            records.append(r)

    # Pass 2: the model's to-square after its OWN from-square (only where that is a movable piece)
    todo = [r for r in records if r["from_ok"]]
    prefixes = [games[r["game"]][: r["pos"]] + [r["from_pred"]] for r in todo]
    for r, t in zip(todo, last_token_argmax(model, prefixes, device)):
        r["full_to_pred"] = t

    # Classify on the board: replay each game once
    todo_by_game: dict[int, dict[int, dict]] = defaultdict(dict)
    for r in todo:
        todo_by_game[r["game"]][r["ply"]] = r
    needs_promotion, n_mismatch = [], 0
    for g, by_ply in todo_by_game.items():
        board = chess.Board()
        for ply, uci in enumerate(decode(games[g])):
            r = by_ply.get(ply)
            if r is not None:
                if r["from_pred"] == games[g][r["pos"]] and r["full_to_pred"] != r["to_pred"]:
                    n_mismatch += 1
                from_sq = token_to_square(r["from_pred"])
                to_sq = token_to_square(r["full_to_pred"])
                if to_sq is not None and chess.Move(from_sq, to_sq) in board.legal_moves:
                    r["full_legal"], r["full_fail"] = True, None
                elif to_sq is not None and chess.Move(from_sq, to_sq, chess.QUEEN) in board.legal_moves:
                    needs_promotion.append(r)  # legal only with a promotion piece -> pass 3
                else:
                    r["full_fail"] = "to"
            board.push_uci(uci)

    # Pass 3 (rare): promotion piece after the model's own from- and to-square
    if needs_promotion:
        prefixes = [games[r["game"]][: r["pos"]] + [r["from_pred"], r["full_to_pred"]]
                    for r in needs_promotion]
        for r, t in zip(needs_promotion, last_token_argmax(model, prefixes, device)):
            ok = t in PROMOTION_IDS
            r["full_legal"], r["full_fail"] = ok, (None if ok else "promotion")
    return records, n_mismatch