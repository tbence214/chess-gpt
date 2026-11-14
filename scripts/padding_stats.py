"""Compare padding waste and per-batch token counts: random vs. token-budget buckets."""
import numpy as np

from chessgpt.train import BucketBatchSampler, TokenizedGames

BATCH_GAMES, MAX_TOKENS = 128, 16384
lengths = TokenizedGames("data/pilot/train").lengths - 1  # model input = game minus last token

perm = np.random.default_rng(0).permutation(len(lengths))
random_batches = [perm[i : i + BATCH_GAMES] for i in range(0, len(perm), BATCH_GAMES)]
bucket_batches = [np.array(b) for b in BucketBatchSampler(lengths, MAX_TOKENS)]

for name, batches in [("random", random_batches), ("bucketed", bucket_batches)]:
    real = np.array([lengths[b].sum() for b in batches])
    padded = np.array([len(b) * lengths[b].max() for b in batches])
    print(f"{name:9s} useful {real.sum() / padded.sum():6.1%} | real tokens per batch: "
          f"min {real.min():6,}  median {int(np.median(real)):6,}  max {real.max():6,} | "
          f"games per batch: {min(map(len, batches))}-{max(map(len, batches))}")