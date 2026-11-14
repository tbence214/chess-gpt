"""Compare padding waste of random vs. length-bucketed batches on real data."""
import numpy as np

from chessgpt.train import BucketBatchSampler, TokenizedGames

BATCH = 128
lengths = TokenizedGames("data/pilot/train").lengths - 1  # model input = game minus last token
real = lengths.sum()

perm = np.random.default_rng(0).permutation(len(lengths))
random_batches = [perm[i : i + BATCH] for i in range(0, len(perm), BATCH)]
bucket_batches = [np.array(b) for b in BucketBatchSampler(lengths, BATCH, pool_batches=50)]

for name, batches in [("fixed 511", None), ("random", random_batches), ("bucketed", bucket_batches)]:
    if batches is None:
        computed = len(lengths) * 511
        max_lens = [511]
    else:
        max_lens = [lengths[b].max() for b in batches]
        computed = sum(len(b) * lengths[b].max() for b in batches)
    print(f"{name:10s} useful tokens: {real / computed:6.1%}   "
          f"batch max length: mean {np.mean(max_lens):5.0f}")