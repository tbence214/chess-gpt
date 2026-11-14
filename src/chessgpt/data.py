"""Filtering, SAN -> UCI conversion, encoding and storage for Lichess games."""
import io
import json
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import pandas as pd

from chessgpt.tokenizer import encode

COLUMNS = ["Event", "WhiteElo", "BlackElo", "Termination", "TimeControl", "movetext"]
MIN_PLIES = 10
MAX_TOKENS = 512

def movetext_to_uci(movetext: str) -> list[str] | None:
    """Parse a PGN movetext and return its mainline moves in UCI notation.

    Returns None if the movetext is empty or contains an illegal or
    unparsable move, so broken games can be dropped instead of truncated.
    """
    game = chess.pgn.read_game(io.StringIO(movetext))
    if game is None or game.errors:
        return None
    return [move.uci() for move in game.mainline_moves()]


def filter_games(
    df: pd.DataFrame, min_base_time: int = 180, min_elo: int = 1500
) -> pd.DataFrame:
    """Keep rated, normally terminated, non-bullet games between >= min_elo players."""
    base_time = pd.to_numeric(df["TimeControl"].str.split("+").str[0], errors="coerce")
    mask = (
        df["Event"].str.startswith("Rated")
        & (df["Termination"] == "Normal")
        & (base_time >= min_base_time)
        & (df["WhiteElo"] >= min_elo)
        & (df["BlackElo"] >= min_elo)
    )
    return df[mask.fillna(False)]


def encode_game(movetext: str) -> tuple[str, bytes | int | None]:
    """Full per-game pipeline: parse -> UCI -> length checks -> token bytes.

    Returns (status, payload). Status is one of "ok", "parse_error",
    "too_short", "too_long". For "ok" the payload is the token ids as bytes
    (all ids < 256); for "too_long" it is the piece count at the end of the game.
    Top-level function so multiprocessing can pickle it.
    """
    moves = movetext_to_uci(movetext)
    if moves is None:
        return "parse_error", None
    if len(moves) < MIN_PLIES:
        return "too_short", None
    ids = encode(moves)
    if len(ids) > MAX_TOKENS:
        board = chess.Board()
        for move in moves:
            board.push_uci(move)
        return "too_long", len(board.piece_map())
    return "ok", bytes(ids)


def write_dataset(out_dir: str | Path, games: list[bytes], meta: dict) -> None:
    """Store games as one flat uint8 token stream plus start offsets."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lengths = np.fromiter((len(g) for g in games), dtype=np.int64, count=len(games))
    offsets = np.zeros(len(games) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    np.frombuffer(b"".join(games), dtype=np.uint8).tofile(out / "tokens.bin")
    np.save(out / "offsets.npy", offsets)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


def load_tokenized(out_dir: str | Path) -> tuple[np.memmap, np.ndarray]:
    """Return (tokens, offsets); game i is tokens[offsets[i]:offsets[i + 1]]."""
    out = Path(out_dir)
    tokens = np.memmap(out / "tokens.bin", dtype=np.uint8, mode="r")
    offsets = np.load(out / "offsets.npy")
    if offsets[-1] != len(tokens):
        raise ValueError("offsets do not match tokens.bin length")
    return tokens, offsets