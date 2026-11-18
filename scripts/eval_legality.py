"""Teacher-forced legality evaluation of a checkpoint on test games."""
import argparse

import pandas as pd

from chessgpt.data import load_tokenized
from chessgpt.eval_legality import evaluate_model, load_model

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", default="data/test")
    p.add_argument("--n-games", type=int, default=1000)
    p.add_argument("--random-init", action="store_true", help="untrained baseline")
    p.add_argument("--out", required=True, help="e.g. results/pilot/legality_step5000.csv.gz")
    args = p.parse_args()

    tokens, offsets = load_tokenized(args.data)
    n = min(args.n_games, len(offsets) - 1)
    games = [tokens[offsets[i]:offsets[i + 1]].tolist() for i in range(n)]

    model = load_model(args.checkpoint, "cuda", random_init=args.random_init)
    records, n_mismatch = evaluate_model(model, games, "cuda")
    df = pd.DataFrame(records)
    df.to_csv(args.out, index=False)

    print(f"games {n:,} | plies {len(df):,} | pass-1/pass-2 mismatches: {n_mismatch} (must be 0)")
    print("\nFrom-square categories:")
    print(df["from_cat"].value_counts(normalize=True).round(4))
    print("\nTo-square categories (given the true from-square):")
    print(df["to_cat"].value_counts(normalize=True).round(4))
    print(f"\nFull-move legality: {df['full_legal'].mean():.2%}")
    print(df["full_fail"].value_counts(dropna=False, normalize=True).round(4))

    df["phase"] = pd.cut(df["ply"], [-1, 19, 59, 10_000],
                         labels=["opening (<20)", "middle (20-59)", "late (60+)"])
    print("\nBy game phase:")
    print(df.groupby("phase", observed=True)[["from_ok", "to_ok", "full_legal"]]
          .mean().round(4).assign(plies=df.groupby("phase", observed=True).size()))