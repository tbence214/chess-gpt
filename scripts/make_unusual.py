"""Generate unusual-start test games and store them like the real splits."""
import argparse
import random

import chess.engine
from tqdm import tqdm

from chessgpt.data import write_dataset
from chessgpt.tokenizer import encode
from chessgpt.unusual import STOCKFISH, generate_game

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n-random", type=int, required=True)
    p.add_argument("--n-continue", type=int, default=40)
    p.add_argument("--n-games", type=int, default=1000)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    rng = random.Random(args.seed)
    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
    games, skipped = [], 0
    with tqdm(total=args.n_games) as bar:
        while len(games) < args.n_games:
            moves = generate_game(rng, engine, args.n_random, args.n_continue, args.depth)
            if moves is None:
                skipped += 1
                continue
            games.append(bytes(encode(moves)))
            bar.update(1)
    engine.quit()

    write_dataset(args.out, games, meta={
        "split": "unusual", "n_random": args.n_random, "n_continue": args.n_continue,
        "depth": args.depth, "seed": args.seed, "n_games": len(games), "skipped": skipped,
    })
    print(f"wrote {len(games):,} games to {args.out} (skipped {skipped} that ended too early)")