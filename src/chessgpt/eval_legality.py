"""Legality evaluation of next-token predictions under teacher forcing."""
import chess

from chessgpt.tokenizer import BOS_ID, EOS_ID, SQUARE_OFFSET, TOKEN_TO_ID, decode

PROMOTION_IDS = {TOKEN_TO_ID[p] for p in "qrbn"}


def token_to_square(token_id: int) -> int | None:
    """Token id -> python-chess square index, or None if the token is not a square."""
    square = token_id - SQUARE_OFFSET
    return square if 0 <= square < 64 else None


def evaluate_game(ids: list[int], preds: list[int]) -> list[dict]:
    """Check the model's predictions for every ply of one game.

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
        from_sq, to_sq = token_to_square(from_pred), token_to_square(to_pred)

        from_ok = from_sq is not None and any(
            m.from_square == from_sq for m in board.legal_moves
        )
        promotion = chess.QUEEN if true_move.promotion else None
        to_ok = to_sq is not None and chess.Move(
            true_move.from_square, to_sq, promotion
        ) in board.legal_moves

        n_tokens = 3 if true_move.promotion else 2
        promo_ok = preds[pos + 1] in PROMOTION_IDS if true_move.promotion else None

        records.append({
            "ply": ply,
            "from_pred": from_pred,
            "to_pred": to_pred,
            "from_ok": from_ok,
            "to_ok": to_ok,
            "promo_ok": promo_ok,
        })
        board.push(true_move)
        pos += n_tokens

    # Alignment guard: after the last move we must be exactly at <eos>
    assert ids[pos] == EOS_ID and pos == len(ids) - 1, "did not end at <eos>"
    return records