"""Download, filter, convert and tokenize Lichess games for one month."""
import argparse
import os
import random
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

from chessgpt.data import COLUMNS, MAX_TOKENS, MIN_PLIES, encode_game, filter_games, write_dataset
from chessgpt.tokenizer import decode

REPO = "Lichess/standard-chess-games"


def month_files(month: str) -> list[str]:
    year, mon = month.split("-")
    folder = f"data/year={year}/month={mon}"
    entries = HfApi().list_repo_tree(REPO, path_in_repo=folder, repo_type="dataset")
    return sorted(e.path for e in entries if e.path.endswith(".parquet"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--month", required=True, help="e.g. 2025-08")
    p.add_argument("--split", default="train", help="label stored in meta.json")
    p.add_argument("--n-files", type=int, default=1)
    p.add_argument("--max-games", type=int, default=None)
    p.add_argument("--val-games", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--val-out", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = p.parse_args()
    if args.val_games and not args.val_out:
        p.error("--val-out is required when --val-games > 0")

    files = month_files(args.month)[: args.n_files]
    stats: Counter = Counter()
    long_piece_counts: list[int] = []
    games: list[bytes] = []

    for f in files:
        print(f"\n== {f}")
        df = pd.read_parquet(hf_hub_download(REPO, f, repo_type="dataset"), columns=COLUMNS)
        stats["raw"] += len(df)
        movetexts = filter_games(df)["movetext"].tolist()
        del df
        stats["after_filters"] += len(movetexts)
        with Pool(args.workers) as pool:
            results = pool.imap(encode_game, movetexts, chunksize=256)
            for status, payload in tqdm(results, total=len(movetexts)):
                stats[status] += 1
                if status == "ok":
                    games.append(payload)
                elif status == "too_long":
                    long_piece_counts.append(payload)

    random.Random(args.seed).shuffle(games)
    val, train = games[: args.val_games], games[args.val_games :]
    if args.max_games is not None:
        if len(train) < args.max_games:
            print(f"WARNING: only {len(train):,} games available, wanted {args.max_games:,}")
        train = train[: args.max_games]

    meta = {
        "month": args.month, "files": files, "seed": args.seed,
        "filters": {"min_base_time": 180, "min_elo": 1500,
                    "min_plies": MIN_PLIES, "max_tokens": MAX_TOKENS},
        "stats": dict(stats),
    }
    write_dataset(args.out, train, {**meta, "split": args.split, "n_games": len(train)})
    if val:
        write_dataset(args.val_out, val, {**meta, "split": "val", "n_games": len(val)})

    # Report
    print("\nPipeline counts:")
    for key in ["raw", "after_filters", "parse_error", "too_short", "too_long", "ok"]:
        print(f"  {key:15s} {stats[key]:>10,}")
    if stats["after_filters"]:
        print(f"  parse_error rate: {stats['parse_error'] / stats['after_filters']:.3%}")
    print(f"\nWritten: train {len(train):,} -> {args.out}"
          + (f", val {len(val):,} -> {args.val_out}" if val else ""))

    lengths = np.array([len(g) for g in train])
    print(f"Tokens per game: mean {lengths.mean():.1f}, max {lengths.max()}, "
          f"total {lengths.sum():,}")
    if long_piece_counts:
        print("\nPieces on board at the end of dropped too-long games:")
        print(pd.Series(long_piece_counts).describe().round(1))

    print("\nSample games (first 8 moves, decoded back from tokens):")
    for g in train[:3]:
        moves = decode(list(g))
        print(f"  {len(moves):3d} plies: {' '.join(moves[:8])} ...")


if __name__ == "__main__":
    main()