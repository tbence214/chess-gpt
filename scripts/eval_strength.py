"""Play the model against a random mover or weak Stockfish and report W/D/L."""
import argparse
import random

import chess.engine
import pandas as pd
import torch
from tqdm import tqdm

from chessgpt.eval_legality import load_model
from chessgpt.eval_strength import play_game, random_opponent, wilson
from chessgpt.unusual import STOCKFISH

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--opponent", choices=["random", "stockfish"], required=True)
    p.add_argument("--n-games", type=int, default=200)
    p.add_argument("--sf-time", type=float, default=0.05)
    p.add_argument("--sf-skill", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    model = load_model(args.checkpoint, "cuda")
    gen = torch.Generator().manual_seed(args.seed)
    engine = None
    if args.opponent == "random":
        opponent = random_opponent(random.Random(args.seed))
    else:
        engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
        engine.configure({"Skill Level": args.sf_skill})
        opponent = lambda board: engine.play(board, chess.engine.Limit(time=args.sf_time)).move

    games = [play_game(model, opponent, model_white=(i % 2 == 0), device="cuda", gen=gen)
             for i in tqdm(range(args.n_games))]
    if engine is not None:
        engine.quit()

    df = pd.DataFrame(games)
    df.to_csv(args.out, index=False)
    n = len(df)
    print(f"\nModel vs {args.opponent} ({n} games, half as White):")
    for res in ["win", "draw", "loss"]:
        k = int((df["result"] == res).sum())
        lo, hi = wilson(k, n)
        print(f"  {res:5s} {k:4d}  {k / n:6.1%}   95% CI [{lo:6.1%}, {hi:6.1%}]")
    print("\nBy colour:")
    print(df.groupby("model_white")["result"].value_counts().unstack(fill_value=0))
    print("\nHow games ended:")
    print(df["reason"].value_counts())
    model_moves = (df["plies"] + df["model_white"].astype(int)) // 2
    print(f"\nIllegal attempts: {df['illegal_attempts'].sum()} over ~{model_moves.sum():,} model moves "
          f"({df['illegal_attempts'].sum() / model_moves.sum():.2%}); "
          f"forfeits: {(df['reason'] == 'illegal_moves').sum()}")