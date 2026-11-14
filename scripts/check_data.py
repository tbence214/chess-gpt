"""Sanity checks on tokenized splits read back from disk.

Usage: python scripts/check_data.py <train_dir> <other_dir> [<other_dir> ...]
"""
import sys

import chess

from chessgpt.data import load_tokenized
from chessgpt.tokenizer import BOS_ID, EOS_ID, decode


def read_games(path: str) -> list[bytes]:
    tokens, offsets = load_tokenized(path)
    return [bytes(tokens[offsets[i]:offsets[i + 1]]) for i in range(len(offsets) - 1)]


def check_legal(games: list[bytes], n: int = 2000) -> None:
    """Replay the first n games; push_uci raises on any illegal move."""
    for g in games[:n]:
        assert g[0] == BOS_ID and g[-1] == EOS_ID
        board = chess.Board()
        for move in decode(list(g)):
            board.push_uci(move)


train_dir, *other_dirs = sys.argv[1:]
train = read_games(train_dir)
train_set = set(train)
check_legal(train)
print(f"{train_dir}: {len(train):,} games, first 2000 replay legally")

for d in other_dirs:
    games = read_games(d)
    check_legal(games)
    overlap = sum(g in train_set for g in games) / len(games)
    print(f"{d}: {len(games):,} games, first 2000 replay legally, "
          f"exact duplicates of a train game: {overlap:.2%}")