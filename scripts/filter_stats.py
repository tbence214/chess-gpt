"""Measure how many games survive each filter in one parquet file."""
import io

import chess.pgn
import pandas as pd
from huggingface_hub import hf_hub_download

REPO = "Lichess/standard-chess-games"
FILE = "data/year=2025/month=09/train-00000-of-00062.parquet"
COLUMNS = ["Event", "WhiteElo", "BlackElo", "Termination", "TimeControl", "movetext"]

path = hf_hub_download(REPO, FILE, repo_type="dataset")
df = pd.read_parquet(path, columns=COLUMNS)
print(f"Games in file: {len(df):,}")
print("\nDtypes:\n", df.dtypes)

print("\nTermination values:\n", df["Termination"].value_counts())
event_clean = df["Event"].str.replace(r"\s*https?://\S+", "", regex=True)
print("\nEvent values (URLs stripped):\n", event_clean.value_counts().head(10))

# Filters, applied cumulatively
base_time = pd.to_numeric(df["TimeControl"].str.split("+").str[0], errors="coerce")
white_elo = pd.to_numeric(df["WhiteElo"], errors="coerce")
black_elo = pd.to_numeric(df["BlackElo"], errors="coerce")

filters = [
    ("rated", df["Event"].str.startswith("Rated")),
    ("normal termination", df["Termination"] == "Normal"),
    ("base time >= 180 s", base_time >= 180),
    ("both Elo >= 1500", (white_elo >= 1500) & (black_elo >= 1500)),
]
mask = pd.Series(True, index=df.index)
print("\nCumulative filter survival:")
for name, cond in filters:
    mask &= cond.fillna(False)
    print(f"  after {name:20s} {mask.sum():>10,}  ({mask.mean():6.1%})")


# Ply count on a sample of filtered games (proper PGN parsing)
def count_plies(movetext: str) -> int:
    game = chess.pgn.read_game(io.StringIO(movetext))
    return sum(1 for _ in game.mainline_moves())


sample = df.loc[mask, "movetext"].sample(n=min(2000, int(mask.sum())), random_state=0)
plies = sample.map(count_plies)
in_range = plies.between(10, 250).mean()
print(f"\nPly count on {len(plies)} filtered games:")
print(plies.describe().round(1))
print(f"Share with 10-250 plies: {in_range:.1%}")
print(f"Estimated usable games in this file: {int(mask.sum() * in_range):,}")