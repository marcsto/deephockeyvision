import json

from deephockeyvision.metrics.zone_time import (
    CameraSample,
    SegmentSpanClock,
    VideoGameClock,
    ZoneTimeConfig,
    compute_zone_time,
    season_start_from_game_id,
)
from deephockeyvision.metrics.zones import GamePeriods


def _game(sides=("right", "left", "right"), game_type=3) -> GamePeriods:
    plays = [
        {"periodDescriptor": {"number": p, "periodType": "REG"}, "homeTeamDefendingSide": s}
        for p, s in enumerate(sides, start=1)
    ]
    return GamePeriods.from_play_by_play(
        {"id": 2025030315, "gameType": game_type,
         "homeTeam": {"abbrev": "CAR"}, "awayTeam": {"abbrev": "MTL"}, "plays": plays}
    )


def test_season_start_from_game_id():
    assert season_start_from_game_id("2025030315") == 2025


class TestVideoGameClock:
    def test_interpolates_within_a_run(self):
        rows = [(100 + i, 1, 50 + i) for i in range(20)]
        clock = VideoGameClock.from_rows(rows)
        assert clock.lookup(110.5) == (60.5, 1)

    def test_frozen_clock_splits_runs_and_returns_none_between(self):
        rows = [(100 + i, 1, 50 + i) for i in range(10)]
        rows += [(110 + i, 1, 59) for i in range(1, 8)]  # stoppage: clock frozen
        rows += [(120 + i, 1, 60 + i) for i in range(10)]
        clock = VideoGameClock.from_rows(rows)
        assert clock.lookup(105.0) == (55.0, 1)
        assert clock.lookup(114.0) is None  # inside the frozen stretch
        assert clock.lookup(125.0) == (65.0, 1)

    def test_slack_clamps(self):
        rows = [(100 + i, 2, 1300 + i) for i in range(10)]
        clock = VideoGameClock.from_rows(rows, edge_slack_sec=1.5)
        assert clock.lookup(99.0) == (1300.0, 2)  # within slack, clamped
        assert clock.lookup(90.0) is None

    def test_period_change_splits(self):
        rows = [(100 + i, 1, 1190 + i) for i in range(10)]
        rows += [(2000 + i, 2, 1203 + i) for i in range(10)]
        clock = VideoGameClock.from_rows(rows)
        assert clock.lookup(105.0) == (1195.0, 1)
        assert clock.lookup(2005.0) == (1208.0, 2)
        assert clock.lookup(1000.0) is None


def test_segment_span_clock_midpoint_anchor():
    clock = SegmentSpanClock(_game())
    clock.add_segment(2, (10.0, 40.0), (100.0, 130.0))
    # midpoint video 115 -> elapsed 25 in period 2 -> absolute 1200 + 25
    assert clock.lookup(115.0) == (1225.0, 2)
    game_sec, period = clock.lookup(100.0)
    assert period == 2 and game_sec == 1210.0  # clamped to the span
    assert clock.lookup(200.0) is None


def _samples_at(period: int, t0: float, x_in: float, n: int, hz: float = 10.0):
    return [
        CameraSample(video_time_sec=t0 + i / hz, game_sec=t0 + i / hz, period=period,
                     target_x_in=x_in, target_y_in=510.0)
        for i in range(n)
    ]


def test_compute_zone_time_aggregates_and_period_flip():
    game = _game()  # home defends right in P1, left in P2
    cfg = ZoneTimeConfig(bin_sec=10.0)
    samples = []
    # P1: 60s at x=2000 (right = home end), 40s at x=1200 (neutral)
    samples += _samples_at(1, 0.0, 2000.0, 600)
    samples += _samples_at(1, 100.0, 1200.0, 400)
    # P2: 50s at x=2000 -> right is now the AWAY end
    samples += [
        CameraSample(video_time_sec=t, game_sec=1200.0 + t, period=2,
                     target_x_in=2000.0, target_y_in=510.0)
        for t in [i / 10.0 for i in range(500)]
    ]
    result = compute_zone_time(samples, game, cfg)

    assert abs(result.observed_sec - 150.0) < 1.0
    assert abs(result.end_sec["home_end"] - 60.0) < 0.5
    assert abs(result.end_sec["neutral"] - 40.0) < 0.5
    assert abs(result.end_sec["away_end"] - 50.0) < 0.5

    home = result.team_view("home")
    away = result.team_view("away")
    assert abs(home["defensive_sec"] - 60.0) < 0.5
    assert abs(home["offensive_sec"] - 50.0) < 0.5
    assert abs(away["offensive_sec"] - 60.0) < 0.5
    assert abs(home["defensive_frac"] + home["neutral_frac"] + home["offensive_frac"] - 1.0) < 1e-6

    per1 = result.per_period[1]
    assert set(per1) == {"home_end", "neutral"}
    per2 = result.per_period[2]
    assert list(per2) == ["away_end"]

    # timeline bins cover the samples and never exceed the bin length
    assert all(b["observed_sec"] <= cfg.bin_sec + 0.5 for b in result.timeline)
    total_binned = sum(b["home_end"] + b["neutral"] + b["away_end"] for b in result.timeline)
    assert abs(total_binned - result.observed_sec) < 0.5

    # 1 Hz series labels the majority end
    first = result.series_1hz[0]
    assert first["end"] == "home_end" and first["period"] == 1


def test_sample_gap_capping():
    game = _game()
    cfg = ZoneTimeConfig(max_sample_dt_sec=1.0)
    # two samples 30 clock-seconds apart: the gap must not credit 30s
    samples = [
        CameraSample(0.0, 0.0, 1, 2000.0, 510.0),
        CameraSample(30.0, 30.0, 1, 2000.0, 510.0),
    ]
    result = compute_zone_time(samples, game, cfg)
    assert result.observed_sec <= 2.0 * cfg.max_sample_dt_sec + 1e-6


def test_zero_clock_advance_credits_nothing():
    game = _game()
    # 10s of real advance, then 20 samples clamped at the same clock second
    samples = _samples_at(1, 0.0, 2000.0, 101)  # 0.0 .. 10.0s at 10 Hz
    samples += [
        CameraSample(20.0 + i / 10.0, 10.0, 1, 2000.0, 510.0) for i in range(20)
    ]
    result = compute_zone_time(samples, game, ZoneTimeConfig())
    # clamped duplicates add ~one nominal step at most, never ~2s
    assert result.observed_sec < 10.5


def test_to_dict_is_json_serializable_and_consistent():
    game = _game()
    samples = _samples_at(1, 0.0, 300.0, 100) + _samples_at(1, 60.0, 2100.0, 100)
    result = compute_zone_time(samples, game, ZoneTimeConfig(bin_sec=30.0))
    payload = json.loads(json.dumps(result.to_dict()))
    assert payload["home_abbrev"] == "CAR" and payload["away_abbrev"] == "MTL"
    assert payload["periods"]["1"]["home_defending_side"] == "right"
    view = payload["team_view"]["home"]
    # x=300 is the left zone = home offensive in P1; x=2100 home defensive
    assert view["offensive_sec"] > 0 and view["defensive_sec"] > 0
    assert payload["clock_total_sec"] == 3600.0  # all countable periods, observed or not
    assert 0.0 < payload["coverage_frac"] <= 1.0
    assert payload["timeline"], "timeline bins present"
    assert payload["series_1hz"][0]["end"] == "away_end"
