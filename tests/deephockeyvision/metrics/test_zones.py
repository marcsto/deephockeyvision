import pytest

from deephockeyvision.metrics.zones import (
    DEFAULT_ZONE_THRESHOLDS,
    GamePeriods,
    classify_side_x,
)


def _pbp(game_type: int, period_rows: list[tuple[int, str, str | None]]) -> dict:
    """Synthetic play-by-play: (period, periodType, homeTeamDefendingSide)."""
    plays = []
    for period, period_type, side in period_rows:
        play = {"periodDescriptor": {"number": period, "periodType": period_type}}
        if side is not None:
            play["homeTeamDefendingSide"] = side
        plays.append(play)
    return {
        "id": 9990010001,
        "gameType": game_type,
        "homeTeam": {"abbrev": "AAA"},
        "awayTeam": {"abbrev": "BBB"},
        "plays": plays,
    }


def test_classify_side_x_boundaries():
    assert classify_side_x(0.0) == "left"
    assert classify_side_x(899.9) == "left"
    assert classify_side_x(900.0) == "neutral"
    assert classify_side_x(1200.0) == "neutral"
    assert classify_side_x(1500.0) == "neutral"
    assert classify_side_x(1500.1) == "right"
    assert classify_side_x(2400.0) == "right"
    assert DEFAULT_ZONE_THRESHOLDS == (900.0, 1500.0)


def test_sides_and_period_timeline_regulation():
    game = GamePeriods.from_play_by_play(
        _pbp(2, [(1, "REG", "right"), (2, "REG", "left"), (3, "REG", "right")])
    )
    assert game.home_abbrev == "AAA" and game.away_abbrev == "BBB"
    assert [game.home_defending_side(p) for p in (1, 2, 3)] == ["right", "left", "right"]
    assert game.period_start_sec(3) == 2400.0
    assert game.side_defended_by(2, "away") == "right"
    # home defends right in P1: high x is home's defensive zone
    assert game.zone_for_team(1, 2000.0, "home") == "defensive"
    assert game.zone_for_team(1, 2000.0, "away") == "offensive"
    assert game.zone_for_team(1, 1200.0, "home") == "neutral"
    assert game.zone_for_team(2, 2000.0, "home") == "offensive"
    assert game.end_owner(1, "right") == "home"
    assert game.end_owner(2, "right") == "away"
    assert game.end_owner(1, "neutral") is None


def test_regular_season_ot_parity_and_shootout():
    # OT (period 4) has no recorded side: rule 84.2 gives period 2's ends (parity).
    game = GamePeriods.from_play_by_play(
        _pbp(2, [(1, "REG", "right"), (2, "REG", "left"), (3, "REG", "right"),
                 (4, "OT", None), (5, "SO", None)])
    )
    assert game.home_defending_side(4) == "left"
    assert game.periods[4].length_sec == 300.0
    assert game.period_start_sec(4) == 3600.0
    assert game.is_countable(4)
    assert not game.is_countable(5)
    assert game.period_start_sec(5) == 3900.0


def test_playoff_multi_ot_parity():
    game = GamePeriods.from_play_by_play(
        _pbp(3, [(1, "REG", "left"), (2, "REG", "right"), (3, "REG", "left"),
                 (4, "OT", None), (5, "OT", None)])
    )
    # ends keep alternating through playoff OTs
    assert game.home_defending_side(4) == "right"
    assert game.home_defending_side(5) == "left"
    assert game.periods[4].length_sec == 1200.0
    assert game.period_start_sec(5) == 4800.0
    assert game.is_countable(5)


def test_recorded_ot_side_wins_over_parity():
    game = GamePeriods.from_play_by_play(
        _pbp(3, [(1, "REG", "left"), (4, "OT", "left")])
    )
    assert game.home_defending_side(4) == "left"  # recorded, not parity


def test_conflicting_sides_raise():
    with pytest.raises(ValueError):
        GamePeriods.from_play_by_play(
            _pbp(2, [(1, "REG", "right"), (1, "REG", "left")])
        )


def test_no_side_information_raises():
    game = GamePeriods.from_play_by_play(_pbp(2, [(1, "REG", None)]))
    with pytest.raises(ValueError):
        game.home_defending_side(1)



def test_overtime_counts_as_played_not_as_scheduled():
    def play(period, kind, clock, side="left"):
        return {"periodDescriptor": {"number": period, "periodType": kind}, "timeInPeriod": clock,
                "homeTeamDefendingSide": side}

    # a playoff game decided 3:29 into the first overtime
    plays = [play(1, "REG", "00:00"), play(1, "REG", "20:00"),
             play(2, "REG", "00:00", "right"), play(2, "REG", "20:00", "right"),
             play(3, "REG", "00:00"), play(3, "REG", "20:00"),
             play(4, "OT", "00:00", "right"), play(4, "OT", "03:29", "right")]
    game = GamePeriods.from_play_by_play({"id": 2025030312, "gameType": 3, "plays": plays,
                                          "homeTeam": {"abbrev": "AAA"}, "awayTeam": {"abbrev": "BBB"}})
    assert game.periods[4].length_sec == 1200.0 and game.periods[4].played_length_sec == 209.0
    assert game.periods[1].played_length_sec == 1200.0          # regulation is always full
    assert game.played_clock_sec() == 3 * 1200.0 + 209.0        # 63.48 min, not 80
    assert game.period_start_sec(4) == 3600.0                   # the timeline stays nominal

    # regular season: 5-minute overtime that goes the distance, then a shootout (not countable)
    plays = plays[:6] + [play(4, "OT", "00:00", "right"), play(4, "OT", "05:00", "right"),
                         play(5, "SO", "00:00")]
    game = GamePeriods.from_play_by_play({"id": 2025020001, "gameType": 2, "plays": plays,
                                          "homeTeam": {"abbrev": "AAA"}, "awayTeam": {"abbrev": "BBB"}})
    assert game.played_clock_sec() == 3 * 1200.0 + 300.0
