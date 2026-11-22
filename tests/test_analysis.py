import numpy as np
import pandas as pd

from chessgpt.analysis import add_phase, bootstrap_ci, ci_table


def make_df(values_per_game):
    rows = [{"game": g, "ply": i, "full_legal": v}
            for g, values in enumerate(values_per_game) for i, v in enumerate(values)]
    return pd.DataFrame(rows)


def test_point_estimate_is_ply_weighted_mean():
    df = make_df([[1, 1, 1, 0], [0, 0]])  # 3 legal out of 6 plies
    point, lo, hi = bootstrap_ci(df, "full_legal", n_boot=200)
    assert point == 0.5
    assert lo <= point <= hi


def test_ci_collapses_when_every_ply_is_the_same():
    df = make_df([[1, 1], [1, 1, 1], [1]])
    assert bootstrap_ci(df, "full_legal", n_boot=200) == (1.0, 1.0, 1.0)


def test_game_level_resampling_gives_wider_ci_than_independent_plies():
    # 100 games, each either all-legal or all-illegal: plies are fully correlated
    # within a game, so the honest CI must be much wider than an iid-ply CI
    rng = np.random.default_rng(0)
    games = [[int(rng.random() < 0.9)] * 50 for _ in range(100)]
    df = make_df(games)
    _, lo, hi = bootstrap_ci(df, "full_legal")
    p, n = df["full_legal"].mean(), len(df)
    iid_width = 2 * 1.96 * np.sqrt(p * (1 - p) / n)
    assert (hi - lo) > 3 * iid_width


def test_add_phase_buckets():
    df = add_phase(pd.DataFrame({"ply": [0, 19, 20, 59, 60, 200]}))
    assert df["phase"].astype(str).tolist() == [
        "opening (<20)", "opening (<20)", "middle (20-59)",
        "middle (20-59)", "late (60+)", "late (60+)",
    ]


def test_ci_table_has_one_row_per_group():
    df = add_phase(make_df([[1] * 70, [0] * 30]))
    table = ci_table(df, "phase", n_boot=100)
    assert len(table) == 3
    assert (table["ci_low"] <= table["rate"]).all() and (table["rate"] <= table["ci_high"]).all()