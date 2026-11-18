"""Legality evaluation of next-token predictions under teacher forcing."""
import chess

from chessgpt.tokenizer import BOS_ID, EOS_ID, SQUARE_OFFSET, TOKEN_TO_ID, decode

PROMOTION_IDS = {TOKEN_TO_ID[p] for p in "qrbn"}


def token_to_square(token_id: int) -> int | None:
    """Token id -> python-chess square index, or None if the token is not a square."""
    square = token_id - SQUARE_OFFSET
    return square if 0 <= square < 64 else None


def classify_from(board: chess.Board, token_id: int) -> str:
    """Category of a predicted from-square in the current position."""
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