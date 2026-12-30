import math

import pytest

from deephockeyvision.identity.shift_charts import (
    SHIFT_TYPE_CODE,
    Shift,
    ShiftChart,
    elapsed_from_remaining,
    parse_mmss,
)


def _row(player_id, period, start, end, *, team_id=5, type_code=SHIFT_TYPE_CODE, **extra):
    row = {
        "playerId": player_id,
        "teamId": team_id,
        "period": period,
        "startTime": start,
        "endTime": end,
        "typeCode": type_code,
        "firstName": "First",
        "lastName": f"Player{player_id}",
        "shiftNumber": 1,
    }
    row.update(extra)
    return row


@pytest.fixture
def chart() -> ShiftChart:
    payload = {
        "data": [
            _row(11, 1, "00:36", "01:20"),
            _row(11, 1, "03:05", "03:43"),
            _row(22, 1, "00:00", "01:00", team_id=7),
            _row(33, 2, "00:10", "00:55"),
            # Goal-event row (typeCode 505) must be ignored.
            _row(99, 1, "00:40", "00:40", type_code=505),
            # Malformed rows must be dropped, not crash.
            _row(44, 1, None, "01:00"),
            _row(55, 1, "02:00", "01:00"),
        ],
        "total": 7,
    }
    return ShiftChart.from_payload(payload, game_id="2024020007")


def test_parse_mmss():
    assert parse_mmss("00:36") == 36.0
    assert parse_mmss("19:59") == 19 * 60 + 59
    with pytest.raises(ValueError):
        parse_mmss("1:2:3")
    with pytest.raises(ValueError):
        parse_mmss("00:75")


def test_elapsed_from_remaining():
    assert elapsed_from_remaining(1200.0) == 0.0
    assert elapsed_from_remaining(65.0) == 1135.0
    assert elapsed_from_remaining(30.0, period_length_sec=300.0) == 270.0


def test_from_payload_filters_and_counts(chart):
    assert chart.counts == {"rows": 7, "shifts": 4, "dropped_type_code": 1, "dropped_bad_times": 2}
    assert chart.player_ids == {11, 22, 33}
    assert chart.team_ids == {5, 7}
    assert 99 not in chart.player_ids


def test_on_ice_basic(chart):
    active = chart.on_ice(1, 50.0)
    assert set(active) == {11, 22}
    assert active[11].start_sec == 36.0
    # 22's shift ends at 60s, 11's first shift ends at 80s (01:20).
    assert set(chart.on_ice(1, 59.9)) == {11, 22}
    assert set(chart.on_ice(1, 70.0)) == {11}
    assert set(chart.on_ice(1, 90.0)) == set()
    assert set(chart.on_ice(1, 190.0)) == {11}  # second shift 03:05-03:43
    assert set(chart.on_ice(2, 30.0)) == {33}


def test_on_ice_slack_window(chart):
    # 30s before player 11's first shift: only within slack.
    assert 11 not in chart.on_ice(1, 6.0)
    assert 11 in chart.on_ice(1, 6.0, slack_sec=30.0)
    # Slack admitting both of player 11's shifts keeps the nearest one.
    active = chart.on_ice(1, 170.0, slack_sec=120.0)  # gap 80..185 between shifts
    assert active[11].start_sec == 185.0


def test_seconds_outside_shift(chart):
    assert chart.seconds_outside_shift(11, 1, 40.0) == 0.0
    assert chart.seconds_outside_shift(11, 1, 30.0) == 6.0
    assert chart.seconds_outside_shift(11, 1, 100.0) == 20.0  # after 01:20 end
    assert math.isinf(chart.seconds_outside_shift(12345, 1, 40.0))


def test_seconds_outside_shift_across_periods(chart):
    # Player 33 shifts in period 2 only (00:10-00:55). Query late period 1.
    # Distance = (1200 - 1190) + 10 = 20s on the game-elapsed timeline.
    assert chart.seconds_outside_shift(33, 1, 1190.0) == pytest.approx(20.0)
    # Custom period-1 length moves the period-2 shift on the game timeline:
    # shift spans [310, 355]; the query sits at game-elapsed 1190.
    assert chart.seconds_outside_shift(33, 1, 1190.0, period_lengths={1: 300.0}) == pytest.approx(835.0)


def test_shift_contains():
    shift = Shift(player_id=1, team_id=5, period=2, start_sec=10.0, end_sec=20.0)
    assert shift.contains(2, 15.0)
    assert not shift.contains(1, 15.0)
    assert not shift.contains(2, 25.0)
    assert shift.contains(2, 25.0, slack_sec=5.0)
