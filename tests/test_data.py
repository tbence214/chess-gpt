import pandas as pd

from chessgpt.data import filter_games, movetext_to_uci


def test_scholars_mate_with_clock_comments():
    movetext = (
        "1. e4 { [%clk 0:05:00] } 1... e5 { [%clk 0:05:00] } "
        "2. Bc4 { [%clk 0:04:59] } 2... Nc6 { [%clk 0:04:58] } "
        "3. Qh5 { [%clk 0:04:57] } 3... Nf6 { [%clk 0:04:50] } "
        "4. Qxf7# { [%clk 0:04:55] } 1-0"
    )
    assert movetext_to_uci(movetext) == [
        "e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6", "h5f7",
    ]


def test_castling_is_king_move():
    movetext = "1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. O-O *"
    assert movetext_to_uci(movetext)[-1] == "e1g1"


def test_en_passant_is_plain_move():
    movetext = "1. e4 a6 2. e5 d5 3. exd6 *"
    assert movetext_to_uci(movetext)[-1] == "e5d6"


def test_promotion_has_piece_suffix():
    movetext = "1. a4 b5 2. axb5 a6 3. bxa6 Bb7 4. axb7 Nc6 5. bxa8=Q *"
    assert movetext_to_uci(movetext)[-1] == "b7a8q"


def test_illegal_move_returns_none():
    # 2. Ke3 is illegal: the king cannot move two squares
    assert movetext_to_uci("1. e4 e5 2. Ke3 *") is None


def test_empty_movetext_returns_none():
    assert movetext_to_uci("") is None


def test_filter_games_drops_each_failing_condition():
    df = pd.DataFrame({
        "Event":       ["Rated Blitz game", "Casual Blitz game", "Rated Blitz game",
                        "Rated Bullet game", "Rated Blitz game", "Rated Blitz game"],
        "Termination": ["Normal", "Normal", "Time forfeit", "Normal", "Normal", "Normal"],
        "TimeControl": ["300+0", "300+0", "300+0", "60+0", "300+0", "-"],
        "WhiteElo":    [1600, 1600, 1600, 1600, 1400, 1600],
        "BlackElo":    [1600, 1600, 1600, 1600, 1600, 1600],
        "movetext":    ["1. e4 *"] * 6,
    })
    kept = filter_games(df)
    assert list(kept.index) == [0]  # only the first row passes every filter