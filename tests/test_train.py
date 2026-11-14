import numpy as np
import torch

from chessgpt.data import write_dataset
from chessgpt.tokenizer import PAD_ID, encode
from chessgpt.train import BucketBatchSampler, TokenizedGames, collate_games


def test_collate_pads_to_longest_in_batch():
    games = [torch.tensor([1, 15, 31, 2]), torch.tensor([1, 15, 31, 52, 47, 2])]
    batch = collate_games(games)
    assert batch.shape == (2, 6)
    assert batch[0].tolist() == [1, 15, 31, 2, PAD_ID, PAD_ID]
    assert batch[1].tolist() == [1, 15, 31, 52, 47, 2]


def test_dataset_reads_back_written_games(tmp_path):
    games = [encode(["e2e4", "e7e5"]), encode(["d2d4"])]
    write_dataset(tmp_path, [bytes(g) for g in games], meta={})
    ds = TokenizedGames(tmp_path)
    assert len(ds) == 2
    assert ds[0].tolist() == games[0]
    assert ds[1].tolist() == games[1]
    assert ds.lengths.tolist() == [len(games[0]), len(games[1])]


def test_bucket_sampler_covers_every_game_once():
    lengths = np.random.default_rng(0).integers(10, 500, size=1000)
    batches = list(BucketBatchSampler(lengths, max_tokens=4096, pool_size=200))
    seen = sorted(i for b in batches for i in b)
    assert seen == list(range(1000))


def test_bucket_sampler_respects_token_budget():
    lengths = np.random.default_rng(0).integers(10, 500, size=1000)
    for b in BucketBatchSampler(lengths, max_tokens=4096, pool_size=200):
        assert len(b) * lengths[b].max() <= 4096


def test_bucket_sampler_reduces_padding():
    lengths = np.random.default_rng(0).integers(10, 500, size=3200)

    def padded_tokens(batches):
        return sum(len(b) * lengths[b].max() for b in batches)

    perm = np.random.default_rng(1).permutation(len(lengths))
    random_batches = [perm[i : i + 32] for i in range(0, len(perm), 32)]
    bucket_batches = [np.array(b) for b in BucketBatchSampler(lengths, max_tokens=8192, pool_size=640)]
    assert padded_tokens(bucket_batches) < 0.7 * padded_tokens(random_batches)