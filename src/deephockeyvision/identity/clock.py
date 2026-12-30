"""Game-clock resolution for a clip: video time -> (period, elapsed seconds).

Inference-legal inputs only (both derived from the broadcast video / public
data, never from ground-truth tracking data):

- the clip's clock-OCR observations (Stage-1 prerun, ``clock_ocr`` category):
  per-frame ``raw_time_seconds`` (confirmed, clock counting down) with
  ``candidate_time_seconds`` as discovery-phase fallback;
- play-by-play for the period: goal-clip ids are ``<gameId>_<eventId>`` and
  the PBP event carries ``periodDescriptor``.

The broadcast clock falls 1 s per second while running, so remaining(t) =
offset - t with a single unknown offset: fit it as the median of
``remaining + video_time`` over observations, reject outliers, and require a
minimum inlier count. Shift charts use *elapsed* period time:
``elapsed = period_length - remaining``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.alignment.temporal.data_models import read_json
from deephockeyvision.identity import config as i_config

INLIER_TOL_SEC = 2.0
MIN_INLIERS = 5

_PERIOD_LENGTHS = {
    ("REG", None): i_config.REGULATION_PERIOD_SEC,
    ("OT", 2): i_config.REGULAR_SEASON_OT_PERIOD_SEC,  # regular season OT = 5:00
    ("OT", 3): i_config.REGULATION_PERIOD_SEC,  # playoff OT = 20:00
}


@dataclass
class GameClock:
    clip_id: str
    valid: bool
    period: int | None = None
    period_type: str | None = None
    period_length_sec: float | None = None
    offset_sec: float | None = None  # remaining(t) = offset - t
    inliers: int = 0
    observations: int = 0
    median_resid_sec: float | None = None
    notes: list[str] = field(default_factory=list)

    def remaining_at(self, video_time_sec: float) -> float | None:
        if not self.valid:
            return None
        return float(np.clip(self.offset_sec - video_time_sec, 0.0, self.period_length_sec))

    def elapsed_at(self, video_time_sec: float) -> float | None:
        remaining = self.remaining_at(video_time_sec)
        return None if remaining is None else self.period_length_sec - remaining


def _clock_series(observations: list[dict]) -> list[tuple[float, float]]:
    series = []
    for obs in observations:
        t = obs.get("video_time_sec")
        value = obs.get("raw_time_seconds")
        if value is None:
            value = obs.get("candidate_time_seconds")
        if t is not None and value is not None:
            series.append((float(t), float(value)))
    return series


def _period_from_pbp(clip_id: str, season_start: int, base_directory) -> tuple[int | None, str | None, int | None, list[str]]:
    notes: list[str] = []
    game_id, _, event_id = clip_id.partition("_")
    pbp_path = t_config.play_by_play_dir(season_start, base_directory) / f"{game_id}.json"
    if not pbp_path.exists():
        return None, None, None, [f"no play_by_play at {pbp_path}"]
    pbp = read_json(pbp_path)
    game_type = pbp.get("gameType")
    try:
        wanted = int(event_id)
    except ValueError:
        return None, None, game_type, [f"clip suffix {event_id!r} is not an eventId"]
    for play in pbp.get("plays", []):
        if play.get("eventId") == wanted:
            descriptor = play.get("periodDescriptor", {}) or {}
            return descriptor.get("number"), descriptor.get("periodType"), game_type, notes
    return None, None, game_type, [f"eventId {wanted} not in play_by_play"]


def resolve_clock(
    clip_id: str,
    season_start: int = t_config.DEFAULT_SEASON_START,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
) -> GameClock:
    clock = GameClock(clip_id=clip_id, valid=False)
    ocr_path = t_config.intermediate_path(season_start, "clock_ocr", clip_id, base_directory=base_directory)
    if not ocr_path.exists():
        clock.notes.append(f"no clock_ocr at {ocr_path}")
        return clock
    payload = read_json(ocr_path)
    # The clock stage records its own verdict; a rejected sidecar describes a
    # clock that failed its quality contract (too few reads, disagreeing with
    # play-by-play, or never reaching the goal). Deriving a game clock from it
    # would produce a confident wrong offset.
    # A payload with no status is from the superseded fixed-prefix generation.
    status = payload.get("status")
    if status != "ok":
        clock.notes.append(f"clock_ocr status={status}: {payload.get('reason')}")
        return clock
    series = _clock_series(payload.get("observations", []))
    clock.observations = len(series)
    if len(series) < MIN_INLIERS:
        clock.notes.append("too few clock observations")
        return clock

    offsets = np.asarray([t + v for t, v in series])  # remaining = offset - t
    offset = float(np.median(offsets))
    residuals = np.abs(offsets - offset)
    inliers = residuals <= INLIER_TOL_SEC
    clock.inliers = int(inliers.sum())
    clock.median_resid_sec = float(np.median(residuals[inliers])) if inliers.any() else None
    if clock.inliers < MIN_INLIERS:
        clock.notes.append("clock not steadily running (few inliers)")
        return clock
    clock.offset_sec = float(np.median(offsets[inliers]))

    period, period_type, game_type, notes = _period_from_pbp(clip_id, season_start, base_directory)
    clock.notes.extend(notes)
    if period is None:
        return clock
    clock.period = int(period)
    clock.period_type = period_type
    key = (period_type, game_type) if period_type == "OT" else (period_type, None)
    length = _PERIOD_LENGTHS.get(key)
    if length is None:
        clock.notes.append(f"unknown period type {period_type} (gameType {game_type})")
        return clock
    clock.period_length_sec = float(length)
    clock.valid = True
    return clock
