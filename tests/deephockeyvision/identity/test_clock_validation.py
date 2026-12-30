import json
import sqlite3
from contextlib import closing

import pytest

from deephockeyvision.bundle.validate import _check_periods
from deephockeyvision.identity.clock_validation import ClockError, validate_clock
from deephockeyvision.identity.game_pipeline import Segment, layout_changed, validated_segments
from deephockeyvision.metrics.game_report import build_bundle
from deephockeyvision.tracking import production_game_run as runner


GAME = "2025020001"


def feed(period=3, kind="REG"):
    return {"id": int(GAME), "gameType": 2, "gameState": "OFF",
            "periodDescriptor": {"number": period, "periodType": kind}, "plays": []}


def rows(n=3):
    return [(p * 1600 + i, p, (p - 1) * 1200 + i)
            for p in range(1, n + 1) for i in range(401 if p < 4 else 10)]


def spans(n=3):
    return [{"period": p, "game_clock_elapsed_span": [0, 9]} for p in range(1, n + 1)]


def database(tmp_path, ticks):
    path = tmp_path / "game_data.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("create table clock_sync(videoTimestamp real, period integer, secondsFromStart real)")
        db.executemany("insert into clock_sync values(?,?,?)", ticks)
    return path


def test_official_periods_ignore_shootout_but_require_ot():
    pbp = feed(5, "SO")
    validate_clock(GAME, pbp, rows(4), spans(4))
    with pytest.raises(ClockError, match="missing clock periods"):
        validate_clock(GAME, pbp, rows(), spans())
    with pytest.raises(ClockError, match="no playable segments"):
        validate_clock(GAME, pbp, rows(4), spans())
    validate_clock(GAME, dict(pbp, gameState="LIVE"), rows(1), spans(1))


def test_regular_ot_and_multi_ot():
    with pytest.raises(ClockError, match="invalid clock"):
        validate_clock(GAME, feed(4, "OT"), rows(4) + [(7000, 4, 4508)], spans(4))
    playoff = dict(feed(5, "OT"), gameType=3)
    validate_clock(GAME, playoff, rows(4) + [(7000, 4, 4508), (8000, 5, 4800)], spans(5))


def test_frozen_impossible_tail_is_checked_outside_play_segments(tmp_path):
    db = database(tmp_path, rows() + [(9000, 4, 2700)])
    with pytest.raises(ClockError, match="invalid clock"):
        validated_segments(db, GAME, feed())


def test_displaced_period_with_all_periods_present():
    pbp = feed()
    pbp["plays"] = [{"periodDescriptor": {"number": p}, "typeDescKey": "stoppage",
                     "timeInPeriod": f"{p:02}:{second:02}"} for p in (1, 2) for second in range(6)]
    wrong = [{"period": 1, "game_clock_elapsed_span": [100, end]} for end in range(120, 126)]
    with pytest.raises(ClockError, match="different NHL period"):
        validate_clock(GAME, pbp, rows(), wrong + spans()[1:])


def test_short_winning_segment_and_goal_coverage_warning(tmp_path):
    pbp = feed(4, "OT")
    pbp["plays"] = [{"periodDescriptor": pbp["periodDescriptor"], "typeDescKey": "goal",
                     "timeInPeriod": "00:38", "timeRemaining": "04:22"}]
    db = database(tmp_path, rows() + [(7000 + i, 4, 3634 + i) for i in range(5)])
    assert validated_segments(db, GAME, pbp)[-1].period == 4
    with pytest.warns(UserWarning, match="last NHL goal"):
        validate_clock(GAME, pbp, rows(4), spans(4))


def test_preflight_and_export_reject_missing_overtime(tmp_path):
    db = database(tmp_path, rows())
    pbp = feed(4, "OT")
    home = runner.t_config.fullseason_dir(2025, tmp_path)
    for name in ("shifts", "boxscores", "play_by_play"):
        path = home / name / f"{GAME}.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(pbp))
    video = tmp_path / "recording.mp4"
    video.touch()
    state, reason = runner.check_preconditions(GAME, 2025, tmp_path, (video, db))
    assert state == "MISSING" and "missing clock periods" in reason
    game = tmp_path / "game"
    (game / "segments").mkdir(parents=True)
    for i, s in enumerate(spans()):
        (game / "segments" / f"seg_{i:04d}.json").write_text(json.dumps(dict(s, segment=i)))
    with pytest.raises(ClockError, match="missing clock periods"):
        build_bundle(GAME, 2025, tmp_path, game_dir=game, game_db=db,
                     feeds={"pbp": pbp, "boxscore": None, "shifts": None})


def test_clock_only_change_invalidates_cached_identity(tmp_path):
    (tmp_path / "segments").mkdir()
    data = dict(period=4, game_clock_elapsed_span=[902, 999], video_span_sec=[1, 100])
    (tmp_path / "segments/seg_0000.json").write_text(json.dumps(data))
    segment = Segment(0, 4, 1, 100, rows=[(2, 4, 3602), (99, 4, 3699)])
    assert layout_changed(tmp_path, [segment])


def test_archived_bundle_missing_ot_and_bad_raw_tick():
    periods = [dict(period=p, start_game_time_sec=(p - 1) * 1200,
                    length_sec=1200 if p < 4 else 300, type="REG" if p < 4 else "OT")
               for p in range(1, 5)]
    docs = {"roster.json": {"periods": periods},
            "segments.json": [dict(period=p, game_clock_elapsed_span_sec=[0, 9])
                              for p in range(1, 4)]}
    tables = {"clock.parquet": {"period": [1, 2, 3, 4], "game_time_sec": [1, 1201, 2401, 4501]}}
    problems = []
    _check_periods(docs, tables, problems)
    assert problems == ["segments.json: missing periods [4]", "clock.parquet: invalid P4 game time 4501"]
