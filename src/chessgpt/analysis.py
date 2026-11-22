"""Analysis helpers for the notebook: phases, game-level bootstrap CIs, loading results."""
from pathlib import Path

import numpy as np
import pandas as pd

PHASE_BINS = [-1, 19, 59, 10_000]
PHASE_LABELS = ["opening (<20)", "middle (20-59)", "late (60+)"]


def add_phase(df: pd.DataFrame) -> pd.DataFrame:
    """Add a 'phase' column from the ply index (same buckets as the eval script)."""
    df = df.copy()
    df["phase"] = pd.cut(df["ply"], PHASE_BINS, labels=PHASE_LABELS)
    return df


def bootstrap_ci(df: pd.DataFrame, col: str, n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float, float]:
    """Ply-weighted mean of a 0/1 column with a CI from resampling whole games.

    Plies within a game are not independent, so we resample games, not plies.
    Returns (point estimate, lower bound, upper bound).
    """
    per_game = df.groupby("game")[col].agg(["sum", "count"])
    sums = per_game["sum"].to_numpy(dtype=float)
    counts = per_game["count"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(sums), size=len(sums))
        stats[b] = sums[idx].sum() / counts[idx].sum()
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return sums.sum() / counts.sum(), lo, hi


def ci_table(df: pd.DataFrame, by: str, col: str = "full_legal", **kwargs) -> pd.DataFrame:
    """bootstrap_ci for every group of `by`, as a table."""
    rows = []
    for key, group in df.groupby(by, observed=True):
        point, lo, hi = bootstrap_ci(group, col, **kwargs)
        rows.append({by: key, "rate": point, "ci_low": lo, "ci_high": hi,
                     "plies": len(group), "games": group["game"].nunique()})
    return pd.DataFrame(rows).set_index(by)


def load_legality(path: str | Path) -> pd.DataFrame:
    return add_phase(pd.read_csv(path))


def load_train_log(run_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split train_log.csv into (train rows, val rows)."""
    log = pd.read_csv(Path(run_dir) / "train_log.csv")
    train = log.dropna(subset=["train_loss"])[["step", "train_loss", "lr", "tokens_per_s"]]
    val = log.dropna(subset=["val_loss"])[["step", "val_loss"]]
    return train.reset_index(drop=True), val.reset_index(drop=True)