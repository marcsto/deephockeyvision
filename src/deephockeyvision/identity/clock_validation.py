"""Check the clock against the NHL feed before assigning names or exporting stats."""

from __future__ import annotations

import math
import sqlite3
import warnings
from contextlib import closing
from pathlib import Path

from deephockeyvision.identity.shift_charts import conflicting_periods, parse_mmss


class ClockError(ValueError):
    """A full-game clock cannot safely be joined to the NHL feed."""


def read_clock_rows(game_db: Path) -> list[tuple[float, int, float]]:
    if not game_db.is_file():
        raise ClockError(f"Missing clock database {game_db}")
    with closing(sqlite3.connect(str(game_db))) as con:
        return con.execute(
            "select videoTimestamp, period, secondsFromStart from clock_sync order by videoTimestamp"
        ).fetchall()


def validate_clock(game_id, pbp, rows, segments, *, notices=None):
    """Rows are in video order and cumulative seconds. Segment spans are period-relative.

    Only completed games have a known final set of periods. Shootouts have
    no running clock. Short overtimes can legitimately have just one run.
    """
    if pbp.get("gameState") not in {"FINAL", "OFF"}:
        return
    if pbp.get("id") and str(pbp["id"]) != str(game_id):
        raise ClockError(f"{game_id}: clock and NHL feed have different game IDs")
    playoff = int(pbp.get("gameType") or str(game_id)[4:6]) == 3
    descriptors = [pbp.get("periodDescriptor") or {}]
    plays = pbp.get("plays") or []
    descriptors.extend(play.get("periodDescriptor") or {} for play in plays)
    last = max([3] + [int(d["number"]) for d in descriptors
                      if d.get("number") and d.get("periodType") != "SO"])
    if any(d.get("periodType") == "SO" for d in descriptors):
        last = max(last, 4)
    expected = set(range(1, last + 1))
    lengths = {p: 1200 if p <= 3 or playoff else 300 for p in expected}
    issues = []
    previous = 0
    seen = set()
    for video, period, absolute in rows or ():
        if (period not in expected or period < previous or absolute is None
                or not 0 <= absolute - (period - 1) * 1200 <= lengths[period]):
            issues.append(f"invalid clock at video {video}s (P{period}, game second {absolute})")
            break
        previous = period
        seen.add(period)
    if rows is not None and not issues and expected - seen:
        issues.append(f"missing clock periods {sorted(expected - seen)}")

    spans = {}
    for seg in segments or ():
        period = seg.get("period")
        span = seg.get("game_clock_elapsed_span")
        if (period not in expected or not span or len(span) != 2
                or any(v is None or not math.isfinite(v) for v in span)
                or not 0 <= span[0] <= span[1] <= lengths[period]):
            issues.append(f"invalid tracking span P{period} {span}")
            break
        spans.setdefault(period, []).append(span)
    else:
        if segments is not None and expected - spans.keys():
            issues.append(f"no playable segments for periods {sorted(expected - spans.keys())}")
        if segments and conflicting_periods(segments, pbp):
            issues.append("segment ends match a different NHL period")
    if issues:
        raise ClockError(f"{game_id}: " + "; ".join(issues) + ". Recheck clock_sync before processing.")

    # A missing shot can be a camera gap. Report it without relabeling the clock.
    for play in reversed(plays):
        period = (play.get("periodDescriptor") or {}).get("number")
        if play.get("typeDescKey") == "goal" and period in spans and play.get("timeInPeriod"):
            goal = parse_mmss(play["timeInPeriod"])
            if not any(start <= goal <= end + 2 for start, end in spans[period]):
                note = f"{game_id}: no tracked clock at last NHL goal P{period} {play['timeInPeriod']}"
                if notices is None:
                    warnings.warn(note, stacklevel=2)
                else:
                    notices.append(note)
            break
