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
    """Length-bucketed batches with a token budget instead of a fixed game count.

    Each epoch: shuffle all games, cut into pools, sort each pool by length,
    then fill batches greedily while (n_games * longest_game) <= max_tokens,
    and finally shuffle batch order. Every batch holds roughly the same number
    of tokens, so each token gets roughly equal weight in the mean loss.
    """

    def __init__(self, lengths: np.ndarray, max_tokens: int, pool_size: int = 6400, seed: int = 0):
        assert max_tokens >= lengths.max(), "max_tokens must fit the longest game"
        self.lengths = lengths
        self.max_tokens = max_tokens
        self.pool_size = pool_size
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        perm = self.rng.permutation(len(self.lengths))
        batches = []
        for start in range(0, len(perm), self.pool_size):
            pool = perm[start : start + self.pool_size]
            pool = pool[np.argsort(self.lengths[pool], kind="stable")]
            batch: list[int] = []
            for idx in pool:
                # sorted ascending -> the new game is the longest; padded size = count * its length
                if batch and (len(batch) + 1) * self.lengths[idx] > self.max_tokens:
                    batches.append(batch)
                    batch = []
                batch.append(int(idx))
            if batch:
                batches.append(batch)
        self.rng.shuffle(batches)
        yield from batches