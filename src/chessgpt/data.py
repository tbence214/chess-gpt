"""Filtering and SAN -> UCI conversion for Lichess games."""
import io

import chess.pgn
import pandas as pd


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