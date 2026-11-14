"""Training utilities and loop for the chess GPT."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from chessgpt.data import load_tokenized
from chessgpt.tokenizer import PAD_ID


class TokenizedGames(Dataset):
    """One item = one full game (from <bos> to <eos>) as int64 token ids."""

    def __init__(self, path: str | Path):
        self.tokens, self.offsets = load_tokenized(path)
        self.lengths = np.diff(self.offsets)

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, i: int) -> torch.Tensor:
        game = self.tokens[self.offsets[i]:self.offsets[i + 1]]
        return torch.from_numpy(game.astype(np.int64))


def collate_games(games: list[torch.Tensor]) -> torch.Tensor:
    """Pad a list of games with <pad> to the longest game in this batch."""
    max_len = max(len(g) for g in games)
    batch = torch.full((len(games), max_len), PAD_ID, dtype=torch.long)
    for row, g in enumerate(games):
        batch[row, : len(g)] = g
    return batch


class BucketBatchSampler(Sampler):
    """Batches of similar-length games to reduce padding.

    Each epoch: shuffle all games, cut into pools of `pool_batches` batches,
    sort each pool by length, split it into batches, then shuffle batch order.
    """

    def __init__(self, lengths: np.ndarray, batch_size: int, pool_batches: int = 50, seed: int = 0):
        self.lengths = lengths
        self.batch_size = batch_size
        self.pool_size = batch_size * pool_batches
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        perm = self.rng.permutation(len(self.lengths))
        batches = []
        for start in range(0, len(perm), self.pool_size):
            pool = perm[start : start + self.pool_size]
            pool = pool[np.argsort(self.lengths[pool], kind="stable")]
            batches += [pool[i : i + self.batch_size].tolist()
                        for i in range(0, len(pool), self.batch_size)]
        self.rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return -(-len(self.lengths) // self.batch_size)  # ceil division