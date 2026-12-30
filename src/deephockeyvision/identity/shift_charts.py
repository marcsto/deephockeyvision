"""NHL shift-chart loading and on-ice availability queries.

Source: the NHL shiftcharts API dump at
``<data root>/<season>/fullseason/shifts/<gameId>.json`` — one record per player per shift
with ``period`` and elapsed ``MM:SS`` start/end times. ``typeCode`` 517 rows
are real shifts; 505 rows are goal-event annotations and are dropped.

Times here are **elapsed within the period**. The broadcast clock counts down
(time remaining); convert with :func:`elapsed_from_remaining`.

Availability is soft by default. Shift boundaries are only
accurate to a few seconds, so queries take a ``slack_sec`` window and
:meth:`ShiftChart.seconds_outside_shift` exposes a distance rather than a
boolean, for use as an assignment cost.
"""

from __future__ import annotations

import bisect
import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.alignment.temporal.data_models import read_json
from deephockeyvision.identity import config as i_config

SHIFT_TYPE_CODE = 517
STRICT_OUTSIDE_SEC = 10.0


def strict_shift_exclusion_enabled() -> bool:
    """Opt in to the same exclusion for fresh assignments and cached game joins."""
    return os.getenv("HOCKEYVISION_STRICT_SHIFT_EXCLUSION") == "1"


def reliable_shift_clock(segment: Mapping[str, Any]) -> bool:
    """Hard decisions require a running period clock close to real time."""
    try:
        v0, v1 = map(float, segment["video_span_sec"])
        c0, c1 = map(float, segment["game_clock_elapsed_span"])
    except (KeyError, TypeError, ValueError):
        return False
    return v1 > v0 and 0 <= c0 < c1 <= 1200 and abs((c1 - c0) - (v1 - v0)) <= 2


def parse_mmss(text: str) -> float:
    """``"MM:SS"`` -> seconds. Raises ValueError on malformed input."""
    parts = str(text).strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"not MM:SS: {text!r}")
    minutes, seconds = int(parts[0]), int(parts[1])
    if minutes < 0 or not 0 <= seconds < 60:
        raise ValueError(f"not MM:SS: {text!r}")
    return float(minutes * 60 + seconds)


def conflicting_periods(segments: Iterable[Mapping[str, Any]], pbp: Mapping[str, Any]) -> bool:
    """Detect a displaced period without guessing a replacement clock.

    A missed period boundary can shift every subsequent segment. Abstain for
    the game if a block of distinct segment ends strongly favours another
    period's official stoppages over its assigned period.
    """
    anchors: dict[int, set[float]] = {}
    for event in pbp.get("plays") or []:
        if event.get("typeDescKey") not in {"faceoff", "goal", "stoppage", "period-end", "penalty"}:
            continue
        period = (event.get("periodDescriptor") or {}).get("number")
        if period and event.get("timeInPeriod"):
            try:
                anchors.setdefault(period, set()).add(parse_mmss(event["timeInPeriod"]))
            except ValueError:
                continue
    ends: dict[int, set[float]] = {}
    for seg in segments:
        if not seg or not seg.get("period"):
            continue
        span = seg.get("game_clock_elapsed_span") or seg.get("game_clock_elapsed_span_sec")
        if span and len(span) == 2 and span[1] is not None:
            ends.setdefault(seg["period"], set()).add(float(span[1]))
    for period, ticks in ends.items():
        if len(ticks) < 6 or not anchors.get(period):
            continue
        hits = {p: sum(any(abs(t - a) <= 1 for a in events) for t in ticks)
                for p, events in anchors.items()}
        if hits[period] <= 0.30 * len(ticks) and max(hits.values()) >= 0.70 * len(ticks):
            return True
    return False


def elapsed_from_remaining(remaining_sec: float, period_length_sec: float = i_config.REGULATION_PERIOD_SEC) -> float:
    """Broadcast clock shows time remaining; shift charts use elapsed time."""
    return float(period_length_sec) - float(remaining_sec)


@dataclass(frozen=True)
class Shift:
    player_id: int
    team_id: int
    period: int
    start_sec: float
    end_sec: float
    first_name: str | None = None
    last_name: str | None = None
    shift_number: int | None = None

    def contains(self, period: int, elapsed_sec: float, slack_sec: float = 0.0) -> bool:
        return (
            period == self.period
            and self.start_sec - slack_sec <= elapsed_sec <= self.end_sec + slack_sec
        )


@dataclass
class ShiftChart:
    game_id: str
    shifts: list[Shift]
    counts: dict[str, int] = field(default_factory=dict)

    clock_conflict: bool = field(default=False, init=False, repr=False)

    def check_periods(self, segments, season_start, base_directory) -> None:
        """Mark unreliable periods for opt-in checks only. Leave soft costs unchanged."""
        season = season_start or int(self.game_id[:4])
        path = t_config.play_by_play_dir(season, base_directory or t_config.DEFAULT_BASE_DIRECTORY)
        try:
            pbp = read_json(path / f"{self.game_id}.json")
        except (OSError, ValueError):
            self.clock_conflict = True
            return
        self.clock_conflict = conflicting_periods(segments, pbp)

    def __post_init__(self) -> None:
        self.shifts = sorted(self.shifts, key=lambda s: (s.period, s.start_sec, s.player_id))
        self._by_player: dict[int, list[Shift]] = {}
        self._by_period: dict[int, list[Shift]] = {}
        for shift in self.shifts:
            self._by_player.setdefault(shift.player_id, []).append(shift)
            self._by_period.setdefault(shift.period, []).append(shift)
        # Per-period start times, for a bisect prefilter in on_ice().
        self._period_starts: dict[int, list[float]] = {
            period: [s.start_sec for s in shifts] for period, shifts in self._by_period.items()
        }

    # -- construction ---------------------------------------------------------
    @classmethod
    def from_payload(cls, payload: Mapping[str, Any], *, game_id: str | None = None) -> "ShiftChart":
        rows = payload.get("data", [])
        shifts: list[Shift] = []
        counts = {"rows": len(rows), "shifts": 0, "dropped_type_code": 0, "dropped_bad_times": 0}
        for row in rows:
            if row.get("typeCode") != SHIFT_TYPE_CODE:
                counts["dropped_type_code"] += 1
                continue
            try:
                start_sec = parse_mmss(row["startTime"])
                end_sec = parse_mmss(row["endTime"])
            except (KeyError, TypeError, ValueError):
                counts["dropped_bad_times"] += 1
                continue
            if end_sec < start_sec:
                counts["dropped_bad_times"] += 1
                continue
            if game_id is None and row.get("gameId") is not None:
                game_id = str(row["gameId"])
            shifts.append(
                Shift(
                    player_id=int(row["playerId"]),
                    team_id=int(row["teamId"]),
                    period=int(row["period"]),
                    start_sec=start_sec,
                    end_sec=end_sec,
                    first_name=row.get("firstName"),
                    last_name=row.get("lastName"),
                    shift_number=row.get("shiftNumber"),
                )
            )
        counts["shifts"] = len(shifts)
        return cls(game_id=str(game_id or ""), shifts=shifts, counts=counts)

    @classmethod
    def load(
        cls,
        game_id: str,
        season_start: int = t_config.DEFAULT_SEASON_START,
        base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
    ) -> "ShiftChart":
        path = i_config.shifts_path(game_id, season_start, base_directory)
        return cls.from_payload(read_json(path), game_id=game_id)

    # -- queries ---------------------------------------------------------------
    @property
    def team_ids(self) -> set[int]:
        return {shift.team_id for shift in self.shifts}

    @property
    def player_ids(self) -> set[int]:
        return set(self._by_player)

    def player_shifts(self, player_id: int) -> list[Shift]:
        return list(self._by_player.get(int(player_id), []))

    def on_ice(self, period: int, elapsed_sec: float, slack_sec: float = 0.0) -> dict[int, Shift]:
        """Active (or within-slack) shift per player at one game moment.

        If slack admits two shifts of the same player (around a quick change),
        the one whose boundary is nearest the query time wins.
        """
        shifts = self._by_period.get(int(period), [])
        starts = self._period_starts.get(int(period), [])
        hi = bisect.bisect_right(starts, elapsed_sec + slack_sec)
        active: dict[int, Shift] = {}
        for shift in shifts[:hi]:
            if shift.end_sec + slack_sec < elapsed_sec:
                continue
            previous = active.get(shift.player_id)
            if previous is None or _boundary_distance(shift, elapsed_sec) < _boundary_distance(previous, elapsed_sec):
                active[shift.player_id] = shift
        return active

    def player_ids_on_ice(self, period: int, elapsed_sec: float, slack_sec: float = 0.0) -> set[int]:
        return set(self.on_ice(period, elapsed_sec, slack_sec))

    def seconds_outside_shift(
        self,
        player_id: int,
        period: int,
        elapsed_sec: float,
        period_lengths: Mapping[int, float] | None = None,
    ) -> float:
        """0.0 while the player is on the ice, else seconds to the nearest shift.

        Cross-period distances use ``period_lengths`` (seconds per period
        number; default regulation 20:00 for every period) to place shifts on
        one game-elapsed timeline. Returns ``inf`` for players with no shifts.
        """
        shifts = self._by_player.get(int(player_id))
        if not shifts:
            return float("inf")
        query = _game_elapsed(period, elapsed_sec, period_lengths)
        best = float("inf")
        for shift in shifts:
            start = _game_elapsed(shift.period, shift.start_sec, period_lengths)
            end = _game_elapsed(shift.period, shift.end_sec, period_lengths)
            if start <= query <= end:
                return 0.0
            best = min(best, abs(query - start), abs(query - end))
        return best


def contradicts_shift(shifts: ShiftChart, player_id: int, period: int, elapsed: float) -> bool:
    """A missing shift record alone cannot disprove an identity."""
    if shifts.clock_conflict or not math.isfinite(elapsed) or not any(s.period == period for s in shifts.player_shifts(player_id)):
        return False
    outside = shifts.seconds_outside_shift(player_id, period, elapsed)
    return math.isfinite(outside) and outside >= STRICT_OUTSIDE_SEC


def shot_pass_action(
    shifts: ShiftChart,
    player_id: int,
    period: int,
    elapsed: float,
    flight_s: float | None,
    distance_ft: float | None,
) -> Literal["suppress", "anonymize"] | None:
    """Shared release-time check for live shot products and archived public bundles."""
    if not contradicts_shift(shifts, player_id, period, elapsed):
        return None
    # A one-sample hop within a stick length can be a single player changing
    # identities. Allow float32 rounding when reading Parquet.
    if flight_s is not None and 0 <= flight_s <= 0.1 + 1e-6 and distance_ft is not None and 0 <= distance_ft <= 3:
        return "suppress"
    return "anonymize"


def _boundary_distance(shift: Shift, elapsed_sec: float) -> float:
    if shift.start_sec <= elapsed_sec <= shift.end_sec:
        return 0.0
    return min(abs(elapsed_sec - shift.start_sec), abs(elapsed_sec - shift.end_sec))


def _game_elapsed(period: int, elapsed_sec: float, period_lengths: Mapping[int, float] | None) -> float:
    total = 0.0
    for p in range(1, int(period)):
        if period_lengths is not None and p in period_lengths:
            total += float(period_lengths[p])
        else:
            total += i_config.REGULATION_PERIOD_SEC
    return total + float(elapsed_sec)
