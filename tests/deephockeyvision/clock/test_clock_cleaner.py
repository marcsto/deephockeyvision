"""Unit tests for ClockCleaner startup and sudden-death overtime recovery."""

from deephockeyvision.clock.cleaner import ClockCleaner


def test_pregame_countdowns_do_not_advance_the_first_period():
    cleaner = ClockCleaner()
    # Pregame readings from Montréal at Buffalo on 2026-12-18. The first
    # graphic appeared at 0:02 and the real scorebug appeared at 10:25.
    for start, values in [(2, range(92, 33, -1)), (509, range(61, 36, -1))]:
        for timestamp, clock in enumerate(values, start):
            assert not cleaner.process(timestamp, clock)["valid"]

    for timestamp, clock in enumerate(range(1196, 1166, -1), 625):
        assert not cleaner.process(timestamp, clock)["valid"]
    result = cleaner.process(655, 1166)
    assert result["valid"] and result["period"] == 1
    assert result["recovered_readings"][0] == (625, 1196)


def test_short_initial_timer_freezing_at_zero_is_not_game_play():
    cleaner = ClockCleaner()
    for timestamp, clock in enumerate([*range(40, 0, -1), *([0] * 20)]):
        assert not cleaner.process(timestamp, clock)["valid"]
    assert cleaner.last_valid_video_time is None


def test_duplicate_short_clock_reads_do_not_add_up_to_a_stoppage():
    cleaner = ClockCleaner()
    for timestamp in range(70):
        clock = 200 - timestamp
        if timestamp % 5 == 1:
            clock += 1  # Simulate re-reading the previous clock for one frame.
        assert not cleaner.process(timestamp, clock)["valid"]


def test_late_partial_start_backfills_after_clock_stops_and_resumes():
    cleaner = ClockCleaner()
    for timestamp, clock in enumerate([*range(200, 174, -1), *([175] * 8), 174, 173]):
        assert not cleaner.process(timestamp, clock)["valid"]
    result = cleaner.process(timestamp + 1, 172)
    assert result["valid"] and result["period"] == 1
    assert result["recovered_readings"][0] == (0, 200)
    # A caller explicitly starting with known partial footage can seed it.
    assert ClockCleaner(restrict_first_timestamp=False).process(0, 200)["valid"]


def _ended_p3(clock: float = 64.0, video_t: float = 1000.0) -> ClockCleaner:
    cleaner = ClockCleaner(restrict_first_timestamp=False, start_period=3)
    res = cleaner.process(video_t, clock)
    assert res["valid"] and res["period"] == 3
    return cleaner


def test_confirm_sudden_death_recovers_short_ot_after_p3_tail_ocr_gap():
    """When P3's last accepted read is <180s before period end and enough video
    elapses for the remaining P3 clock plus intermission, a short OT countdown
    corroborated by the final P4 goal is recovered."""
    game = "2026020287"
    cleaner = _ended_p3(clock=64.0, video_t=10652.0)
    raw = [(10807.0 + i, 292.0 - min(i, 13)) for i in range(15)]
    for t, clk in raw:
        assert not cleaner.process(t, clk)["valid"]

    feed = {
        "id": int(game),
        "gameType": 2,
        "gameState": "OFF",
        "plays": [
            {"typeDescKey": "goal", "periodDescriptor": {"number": 4}, "timeRemaining": "04:39"}
        ],
    }
    assert cleaner.confirm_sudden_death({**feed, "gameState": "LIVE"}, game) == []
    assert cleaner.confirm_sudden_death(feed, game) == raw


def test_confirm_sudden_death_rejects_insufficient_gap_for_remaining_p3():
    """If the video gap since P3 is shorter than remaining P3 clock + 30s break,
    do not confirm P4 even with a matching goal."""
    game = "2026020287"
    cleaner = _ended_p3(clock=64.0, video_t=10652.0)
    # Gap is only 50s (< 30 + 64 = 94s)
    raw = [(10702.0 + i, 292.0 - min(i, 13)) for i in range(15)]
    for t, clk in raw:
        assert not cleaner.process(t, clk)["valid"]

    feed = {
        "id": int(game),
        "gameType": 2,
        "gameState": "OFF",
        "plays": [
            {"typeDescKey": "goal", "periodDescriptor": {"number": 4}, "timeRemaining": "04:39"}
        ],
    }
    assert cleaner.confirm_sudden_death(feed, game) == []
