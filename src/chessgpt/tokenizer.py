"""Square-level tokenizer: each UCI move becomes 2 tokens (3 with promotion)."""
import chess

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>"]
SQUARE_TOKENS = list(chess.SQUARE_NAMES)  # a1, b1, ..., h8 (python-chess order)
PROMOTION_TOKENS = ["q", "r", "b", "n"]

VOCAB = SPECIAL_TOKENS + SQUARE_TOKENS + PROMOTION_TOKENS
VOCAB_SIZE = len(VOCAB)
TOKEN_TO_ID = {tok: i for i, tok in enumerate(VOCAB)}

PAD_ID = TOKEN_TO_ID["<pad>"]
BOS_ID = TOKEN_TO_ID["<bos>"]
EOS_ID = TOKEN_TO_ID["<eos>"]
SQUARE_OFFSET = len(SPECIAL_TOKENS)  # id of "a1"; id - offset = python-chess square index

_SQUARES = set(SQUARE_TOKENS)
_PROMOTIONS = set(PROMOTION_TOKENS)


def encode(moves: list[str]) -> list[int]:
    """Encode a list of UCI moves as <bos> + square tokens + <eos>."""
    ids = [BOS_ID]
    for move in moves:
        from_sq, to_sq, promo = move[0:2], move[2:4], move[4:]
        if (
            len(move) not in (4, 5)
            or from_sq not in _SQUARES
            or to_sq not in _SQUARES
            or (promo and promo not in _PROMOTIONS)
        ):
            raise ValueError(f"Invalid UCI move: {move!r}")
        ids.append(TOKEN_TO_ID[from_sq])
        ids.append(TOKEN_TO_ID[to_sq])
        if promo:
            ids.append(TOKEN_TO_ID[promo])
    ids.append(EOS_ID)
    return ids


def decode(ids: list[int]) -> list[str]:
    """Decode token ids back to UCI moves. Stops at <eos> or <pad>.

    Strict: raises ValueError on a malformed sequence. Meant for real data;
    model outputs are checked separately during evaluation.
    """
    tokens = [VOCAB[i] for i in ids]
    moves = []
    i = 1 if tokens and tokens[0] == "<bos>" else 0
    while i < len(tokens):
        if tokens[i] in ("<eos>", "<pad>"):
            break
        if i + 1 >= len(tokens) or tokens[i] not in _SQUARES or tokens[i + 1] not in _SQUARES:
            raise ValueError(f"Malformed token sequence at position {i}: {tokens[i:i + 3]}")
        move = tokens[i] + tokens[i + 1]
        i += 2
        if i < len(tokens) and tokens[i] in _PROMOTIONS:
            move += tokens[i]
            i += 1
        moves.append(move)
    return moves