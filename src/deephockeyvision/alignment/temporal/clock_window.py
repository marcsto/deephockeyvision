"""Where a clip's broadcast clock is running: the live-play window from clock OCR.

Moved verbatim from ``deephockeyvision.rink.sam_video_extraction`` on 2026-11-23 so
the runtime does not import SAM extraction.
That module re-exports these names for its existing callers.
"""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.alignment.temporal.data_models import read_json


# ---------------------------------------------------------------------------
# Clock-moving window detection
# ---------------------------------------------------------------------------


def clock_ocr_output_path(
    clip_id: str,
    season_start: int,
    *,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
) -> Path:
    return t_config.intermediate_path(season_start, "clock_ocr", clip_id, base_directory=base_directory)


def _median(xs: Sequence[float]) -> float:
    return float(statistics.median(xs))


def combined_clock_series(observations: Iterable[Mapping[str, Any]]) -> list[tuple[float, float]]:
    """``(video_time_sec, clock_seconds)`` per frame, preferring tracked OCR.

    ``raw_time_seconds`` is the confirmed clock; ``candidate_time_seconds`` is the
    discovery-phase guess. We fall back to the candidate so clips whose clock is
    still being discovered (or whose confirmed OCR is intermittently wrong) still
    yield a usable series. Outliers are rejected later by the robust line fit.
    """
    series: list[tuple[float, float]] = []
    for obs in observations:
        t = obs.get("video_time_sec")
        v = obs.get("raw_time_seconds")
        if v is None:
            v = obs.get("candidate_time_seconds")
        if t is None or v is None:
            continue
        series.append((float(t), float(v)))
    series.sort()
    return series


def clock_moving_window(
    observations: Iterable[Mapping[str, Any]],
    *,
    resid_tol_sec: float = 3.0,
    max_outlier_run: int = 4,
    min_observations: int = 4,
    max_gap_sec: float = 2.5,
    # |d(offset)/dt| allowed inside a live-play run. 0 = clock exactly tracking
    # real time, 1 = clock stopped; 0.35 keeps genuine play (including OCR
    # quantization wobble) and rejects stoppages.
    max_offset_drift: float = 0.35,
    min_down_slope: float = -0.3,  # accepted for API compatibility; unused
    max_down_slope: float = -2.5,  # accepted for API compatibility; unused
) -> tuple[float, float] | None:
    # Offsets within one run of live play agree to well under a second (the OCR
    # clock is whole seconds sampled a few times a second); this is the window
    # used to trim stopped-clock samples off a run's ends.
    _TIGHT_OFFSET_TOL_SEC = 1.0
    # How far the resumed clock may sit from where it stopped and still be the
    # same play continuing (whole-second reads either side of the boundary).
    _CLOCK_CONTINUITY_TOL_SEC = 2.0
    """Time span ``(t0, t1)`` where the broadcast clock is genuinely running down.

    Keyed on the identity ``offset = video_time + remaining``: while the clock
    runs it falls exactly 1 s per second of video, so the offset is CONSTANT;
    while it is stopped the offset climbs one-for-one with video time. Live play
    is therefore the largest cluster of equal offsets, which is a far sharper
    signal than fitting a slope to clock-vs-time.

    The slope fit this replaced measured a median over all point pairs, so a clip
    that opens with a stoppage (the clock frozen for several seconds before the
    faceoff) had its median dragged toward zero and was rejected outright as "not
    a clock ticking down" -- and when it was not rejected, the frozen prefix was
    reported as live play. Both failures are gone here: frozen samples simply sit
    in different offset bins and are never part of the winning cluster.

    OCR spikes fall outside the cluster tolerance and are dropped. When a clip
    contains SEVERAL runs of live play (a whistle stops the clock and it
    restarts at a new offset) the result is their hull -- see the comment at the
    return for why that beats picking one. Returns ``None`` when no run of a
    genuinely-running clock is found.
    """
    series = combined_clock_series(observations)
    if len(series) < min_observations:
        return None
    times = [a for a, _ in series]
    offsets = [a + b for a, b in series]

    def _offset_drift(run: list[int]) -> float | None:
        """d(offset)/dt over a run: ~0 while the clock runs, ~+1 while stopped.

        Measured as a median over pairs at least a second apart, so the 1-second
        quantization of the OCR'd clock (which makes adjacent offsets bounce by
        a third of a second at 3 fps) cannot masquerade as drift.
        """
        slopes = [
            (offsets[j] - offsets[i]) / (times[j] - times[i])
            for a, i in enumerate(run)
            for j in run[a + 1 :]
            if times[j] - times[i] >= 1.0
        ]
        if not slopes:
            return None
        return _median(slopes)

    def _runs_from(members: list[int]) -> list[list[int]]:
        """Split a cluster into contiguous runs at real time gaps / scene cuts."""
        runs: list[list[int]] = []
        current: list[int] = []
        member_set = set(members)
        outliers = 0
        for i in range(members[0], members[-1] + 1):
            if i in member_set:
                if current and (times[i] - times[current[-1]] > max_gap_sec or outliers >= max_outlier_run):
                    runs.append(current)
                    current = []
                current.append(i)
                outliers = 0
            else:
                outliers += 1
        if current:
            runs.append(current)
        return [run for run in runs if len(run) >= min_observations]

    # Every observation seeds a candidate cluster of everything within tolerance
    # of its offset. Running-clock samples all share one offset, so they cluster;
    # a STOPPED clock also clusters loosely (its offset creeps at +1 s/s and a
    # few seconds of it still fits inside the tolerance), which is exactly what
    # the drift test rejects.
    def _trim(run: list[int]) -> list[int]:
        """Shrink a run to the samples that genuinely share one offset.

        The cluster tolerance is loose enough (seconds) that a few seconds of a
        STOPPED clock either side can ride along -- its offset creeps through the
        band on the way past. Trimming against a tight agreement window puts the
        boundary exactly where the clock started or stopped running.
        """
        run_offsets = sorted(offsets[i] for i in run)
        centre = run_offsets[len(run_offsets) // 2]
        keep = [i for i in run if abs(offsets[i] - centre) <= _TIGHT_OFFSET_TOL_SEC]
        return keep

    running: list[list[int]] = []
    for centre in offsets:
        members = [i for i, o in enumerate(offsets) if abs(o - centre) <= resid_tol_sec]
        if len(members) < min_observations:
            continue
        for run in _runs_from(members):
            drift = _offset_drift(run)
            if drift is None or abs(drift) > max_offset_drift:
                continue  # clock stopped (or running at an impossible rate)
            trimmed = _trim(run)
            if len(trimmed) >= min_observations:
                running.append(trimmed)
    if not running:
        return None

    # De-duplicate (many centres seed the same run) and order by time.
    unique = {(run[0], run[-1]): run for run in running}
    ordered = sorted(unique.values(), key=lambda r: times[r[0]])

    # The longest run anchors the window: it is the play the clip is about.
    anchor = max(ordered, key=len)
    anchor_index = ordered.index(anchor)

    # Then absorb neighbouring runs that are the SAME play continuing across a
    # whistle. The test is CLOCK CONTINUITY at the boundary: a stopped clock does
    # not move, so play resumes at the value it stopped at -- however long the
    # stoppage lasted, which is why no broadcast-time bridge appears here (a 25 s
    # review would defeat one).
    #
    # This cannot be decided from offset direction. A replay is shown LATER
    # (larger video time) and shows an EARLIER moment (larger remaining), so its
    # offset RISES exactly as a stoppage's does; an earlier version of this code
    # assumed the opposite and let replays into the window.
    clock_at: dict[int, float] = {}
    for run in ordered:
        run_offset = _median([offsets[i] for i in run])
        for i in (run[0], run[-1]):
            clock_at[i] = run_offset - times[i]  # remaining, de-noised by the run's offset

    def _continues(earlier: list[int], later: list[int]) -> bool:
        return abs(clock_at[later[0]] - clock_at[earlier[-1]]) <= _CLOCK_CONTINUITY_TOL_SEC

    chosen = [anchor]
    for run in reversed(ordered[:anchor_index]):  # walk backwards in time
        if not _continues(run, chosen[0]):
            break
        chosen.insert(0, run)
    for run in ordered[anchor_index + 1 :]:  # then forwards
        if not _continues(chosen[-1], run):
            break
        chosen.append(run)

    return (times[chosen[0][0]], times[chosen[-1][-1]])


def load_clock_window(
    clip_id: str,
    *,
    season_start: int = t_config.DEFAULT_SEASON_START,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
) -> tuple[float, float] | None:
    """Load a clip's clock OCR sidecar and return its clock-moving window."""
    path = clock_ocr_output_path(clip_id, season_start, base_directory=base_directory)
    if not Path(path).exists():
        return None
    payload = read_json(path)
    # Honour the sidecar's own verdict, and require it to HAVE one. The clock
    # stage enforces the quality contract (enough reads, a clock consistent with
    # play-by-play, the goal actually reached) and records the outcome in
    # ``status``; a rejected clip has a window that would end before the goal or
    # describe the wrong clock. A payload with no status at all is from the
    # superseded generation whose window was capped at a fixed prefix -- also not
    # usable. Callers treat None as "no clock" and say so.
    if payload.get("status") != "ok":
        return None
    return clock_moving_window(payload.get("observations") or [])
