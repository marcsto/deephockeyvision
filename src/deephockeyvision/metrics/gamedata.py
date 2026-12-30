"""Shared loading for game-level metrics.

Path helpers, the video-time -> running-game-clock models, and segment/frame
iteration over a processed game directory (``identity/games/<game_id>/``).
Used by ``metrics.zone_time`` and ``metrics.transitions``.
"""

from __future__ import annotations

import bisect
import json
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.identity.config import identity_intermediate_dir
from deephockeyvision.metrics.zones import GamePeriods
from deephockeyvision.video.trimmed_recording import matches_trim

METRICS_DIRNAME = "metrics"


# ---------------------------------------------------------------------------
# paths and inputs
# ---------------------------------------------------------------------------


def identity_game_dir(
    game_id: str,
    season_start: int,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
) -> Path:
    return identity_intermediate_dir(season_start, base_directory) / "games" / game_id


def season_start_from_game_id(game_id: str) -> int:
    """NHL game ids start with the season's first year (``2025030315`` -> 2025)."""
    if len(game_id) != 10 or not game_id.isdigit():
        raise ValueError(f"game_id {game_id!r} is not a 10-digit NHL game id")
    return int(game_id[:4])


def load_play_by_play(
    game_id: str,
    season_start: int,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
    explicit_path: Path | None = None,
) -> dict:
    candidates = [explicit_path] if explicit_path else []
    candidates.append(
        t_config.play_by_play_dir(season_start, base_directory) / f"{game_id}.json"
    )
    for path in candidates:
        if path and Path(path).exists():
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)
    raise FileNotFoundError(f"no play-by-play JSON for game {game_id} (looked at {candidates})")


def segment_metas(game_dir: Path) -> dict[int, dict]:
    metas: dict[int, dict] = {}
    for path in sorted((Path(game_dir) / "segments").glob("seg_*.json")):
        with open(path, encoding="utf-8") as fh:
            meta = json.load(fh)
        metas[int(meta["segment"])] = meta
    return metas


def segment_frame_files(game_dir: Path) -> list[tuple[int, Path]]:
    """(segment id, per-frame JSON path), preferring smoothed tracks over raw solves."""
    game_dir = Path(game_dir)
    out: list[tuple[int, Path]] = []
    tracks = sorted((game_dir / "tracks").glob("*_seg*.tracks.json"))
    if tracks:
        for path in tracks:
            seg = int(path.name.split("_seg")[-1].split(".")[0])
            out.append((seg, path))
        return out
    for path in sorted((game_dir / "camera").glob("*_seg*.json")):
        seg = int(path.name.split("_seg")[-1].split(".")[0])
        out.append((seg, path))
    return out


def pinned_recording_inputs(game_dir: Path, *, prefer_archive: bool = False) -> tuple[Path, Path] | None:
    """The video and clock database explicitly paired by the production runner."""
    try:
        with (Path(game_dir) / "production_inputs.json").open(encoding="utf-8") as fh:
            inputs = json.load(fh)
    except FileNotFoundError:
        return None
    video = Path(inputs["video"])
    db = Path(inputs["game_db"])
    trim = inputs.get("trim")
    if not trim:
        return video, db
    archive = Path(inputs["archive_video"])
    candidates = (archive, video) if prefer_archive else (video, archive)
    for candidate in candidates:
        if matches_trim(candidate, trim):
            return candidate, db
    raise FileNotFoundError(f"No verified copy of trim {trim['trim_version']} for {game_dir.name}")


def default_game_db_path(game_dir: Path) -> Path | None:
    """``game_data.db`` sitting next to the source video (from any frame file)."""
    pinned = pinned_recording_inputs(game_dir)
    if pinned:
        return pinned[1]
    for _seg, path in segment_frame_files(game_dir):
        try:
            with open(path, encoding="utf-8") as fh:
                video_path = json.load(fh).get("video_path")
        except (OSError, json.JSONDecodeError):
            continue
        if video_path:
            candidate = Path(video_path).parent / "game_data.db"
            if candidate.exists():
                return candidate
        break
    return None


def offcam_spans(meta: dict) -> list[tuple[float, float]]:
    return [
        (float(shot["video_span_sec"][0]), float(shot["video_span_sec"][1]))
        for shot in meta.get("shots", [])
        if shot.get("offcam")
    ]


def camera_frame_ok(frame: dict, include_interpolated: bool = True) -> bool:
    if frame.get("camera") is None:
        return False
    if frame.get("passed_gate"):
        return True
    return bool(
        include_interpolated
        and (frame.get("camera_smoothed") or frame.get("camera_interpolated"))
    )


# ---------------------------------------------------------------------------
# video time -> running game clock
# ---------------------------------------------------------------------------


DEAD_CLOCK_TAIL_GRACE_SEC = 0.5
DEAD_CLOCK_BRIDGE_MAX_GAP_SEC = 15.0
DEAD_CLOCK_BRIDGE_MAX_FREEZE_SEC = 1.25
DEAD_CLOCK_FROZEN_LOOK_SEC = 15.0


def _coalesce_live_runs(
    runs: list[tuple[list[float], list[float], int]],
    raw_rows: list[tuple[float, int, float]] | None = None,
    *,
    max_bridge_gap_sec: float = DEAD_CLOCK_BRIDGE_MAX_GAP_SEC,
    max_freeze_sec: float = DEAD_CLOCK_BRIDGE_MAX_FREEZE_SEC,
    frozen_look_sec: float = DEAD_CLOCK_FROZEN_LOOK_SEC,
) -> list[dict]:
    """Coalesce advancing clock runs across 1-Hz beat repeats & brief scorebug hides.

    Two consecutive advancing runs in the same period belong to the same continuous
    live-play span when ``(t_next - g_next) - (t_prev - g_prev) <= max_freeze_sec``
    (the game clock kept advancing at ~1:1 with video time during the beat repeat or
    temporary scorebug occlusion). Genuine stoppages have a larger freeze deficit and
    remain separated.
    """
    if not runs:
        return []
    merged: list[tuple[list[float], list[float], int]] = []
    for times, games, period in runs:
        per = int(period)
        if merged and merged[-1][2] == per:
            pt, pg, _ = merged[-1]
            dv_gap = float(times[0]) - float(pt[-1])
            off_prev = statistics.median(float(t) - float(g) for t, g in zip(pt[-3:], pg[-3:]))
            off_cur = statistics.median(float(t) - float(g) for t, g in zip(times[:3], games[:3]))
            freeze_sec = off_cur - off_prev
            if 0.0 < dv_gap <= max_bridge_gap_sec and freeze_sec <= max_freeze_sec and float(games[-1]) > float(pg[-1]):
                pt.extend(times)
                pg.extend(games)
                continue
        merged.append((list(times), list(games), per))

    by_pg: dict[tuple[int, int], list[float]] = defaultdict(list)
    if raw_rows is not None:
        for vt, per, gs in raw_rows:
            by_pg[(int(per), int(round(float(gs))))].append(float(vt))
        for vals in by_pg.values():
            vals.sort()

    out: list[dict] = []
    for times, games, period in merged:
        v0, v1 = float(times[0]), float(times[-1])
        g0, g1 = float(games[0]), float(games[-1])
        frozen_before = False
        frozen_after = False
        if raw_rows is not None:
            pts0 = by_pg.get((period, int(round(g0))), ())
            frozen_before = any(v0 - frozen_look_sec <= vt < v0 - 0.1 for vt in pts0)
            pts1 = by_pg.get((period, int(round(g1))), ())
            frozen_after = any(v1 + 0.1 < vt <= v1 + frozen_look_sec for vt in pts1)
        out.append({
            "v0": v0,
            "v1": v1,
            "g0": g0,
            "g1": g1,
            "period": period,
            "frozen_before": frozen_before,
            "frozen_after": frozen_after,
        })
    return out


class VideoGameClock:
    """Video time -> (absolute game seconds, period) from OCR ``clock_sync`` rows.

    Rows are grouped into runs of consistently advancing clock (same rule as
    ``identity.game_pipeline.load_segments``); lookups interpolate within a
    run and return ``None`` outside every run (stoppage, intermission,
    replay with frozen clock).
    """

    def __init__(
        self,
        runs: list[tuple[list[float], list[float], int]],
        edge_slack_sec: float,
        *,
        live_runs: list[dict] | None = None,
    ):
        # each run: (video_times ascending, game_secs, period)
        self._runs = [r for r in runs if len(r[0]) >= 2]
        self._starts = [r[0][0] for r in self._runs]
        self._slack = float(edge_slack_sec)
        self._live_runs = (
            list(live_runs)
            if live_runs is not None
            else _coalesce_live_runs(self._runs, raw_rows=None)
        )
        self._live_starts = [float(r["v0"]) for r in self._live_runs]

    @classmethod
    def from_rows(
        cls,
        rows: list[tuple[float, int, float]],
        *,
        max_row_gap_sec: float = 3.0,
        edge_slack_sec: float = 1.5,
    ) -> "VideoGameClock":
        """``rows``: (videoTimestamp, period, secondsFromStart), video-ordered."""
        runs: list[tuple[list[float], list[float], int]] = []
        cur_t: list[float] = []
        cur_g: list[float] = []
        cur_period: int | None = None
        prev: tuple[float, int, float] | None = None
        parsed_rows: list[tuple[float, int, float]] = []
        for video_t, period, game_s in rows:
            row = (float(video_t), int(period), float(game_s))
            parsed_rows.append(row)
            if prev is not None:
                video_gap = row[0] - prev[0]
                game_advance = row[2] - prev[2]
                consistent = (
                    row[1] == prev[1]
                    and 0 < video_gap <= max_row_gap_sec
                    and 0 < game_advance <= video_gap + 2
                )
                if not consistent:
                    if len(cur_t) >= 2:
                        runs.append((cur_t, cur_g, cur_period))
                    cur_t, cur_g = [], []
            cur_t.append(row[0])
            cur_g.append(row[2])
            cur_period = row[1]
            prev = row
        if len(cur_t) >= 2:
            runs.append((cur_t, cur_g, cur_period))
        live_runs = _coalesce_live_runs(runs, raw_rows=parsed_rows)
        return cls(runs, edge_slack_sec, live_runs=live_runs)

    @classmethod
    def from_game_db(cls, db_path: Path, **kwargs) -> "VideoGameClock":
        con = sqlite3.connect(str(db_path))
        try:
            rows = con.execute(
                "select videoTimestamp, period, secondsFromStart from clock_sync order by videoTimestamp"
            ).fetchall()
        finally:
            con.close()
        return cls.from_rows(rows, **kwargs)

    def lookup(self, video_time_sec: float) -> tuple[float, int] | None:
        t = float(video_time_sec)
        i = bisect.bisect_right(self._starts, t + self._slack) - 1
        for j in (i, i + 1):
            if 0 <= j < len(self._runs):
                times, games, period = self._runs[j]
                if times[0] - self._slack <= t <= times[-1] + self._slack:
                    return self._interp(times, games, t), period
        return None

    def live_clock_state(
        self,
        video_time_sec: float,
        *,
        tail_grace_sec: float = 0.0,
        unfrozen_slack_sec: float | None = None,
    ) -> tuple[str, int | None]:
        """Classify ``video_time_sec`` against coalesced advancing-clock runs.

        Returns ``(state, run_index)`` where ``state`` is one of:
        - ``"live"``: inside a live advancing run (``run_index`` is the int run id).
          When ``frozen_before`` is confirmed by an earlier identical-clock OCR row,
          live play starts strictly after ``v0`` (gating the pre-faceoff frozen head).
          When ``frozen_after`` is confirmed by a later identical-clock OCR row, live
          play ends at ``v1 + tail_grace_sec``. On unconfirmed edges (scorebug hidden
          mid-play), ``unfrozen_slack_sec`` (default ``edge_slack_sec``) is preserved.
        - ``"dead_head"``: pre-faceoff frozen clock before a live run starts.
        - ``"dead_tail"``: post-whistle / post-goal frozen clock after a live run ends.
        - ``"dead_gap"``: internal stoppage gap between two distinct live runs.
        - ``"dead_outside"``: no live runs exist.
        """
        if not self._live_runs:
            return "dead_outside", None
        t = float(video_time_sec)
        unfrozen = self._slack if unfrozen_slack_sec is None else float(unfrozen_slack_sec)
        tail_grace = float(tail_grace_sec)
        pos = bisect.bisect_right(self._live_starts, t + unfrozen) - 1
        for j in (pos - 1, pos, pos + 1):
            if 0 <= j < len(self._live_runs):
                r = self._live_runs[j]
                lo_ok = (t > r["v0"] + 1e-6) if r["frozen_before"] else (t >= r["v0"] - unfrozen - 1e-6)
                hi_tol = tail_grace if r["frozen_after"] else unfrozen
                hi_ok = t <= r["v1"] + hi_tol + 1e-6
                if lo_ok and hi_ok:
                    return "live", j
        ins = bisect.bisect_left(self._live_starts, t - 1e-6)
        if ins <= 0:
            return "dead_head", None
        if ins >= len(self._live_runs):
            last_r = self._live_runs[-1]
            if t <= last_r["v0"] + 1e-6:
                return "dead_head", None
            return "dead_tail", None
        prev_r = self._live_runs[ins - 1]
        next_r = self._live_runs[ins]
        if t <= prev_r["v0"] + 1e-6:
            return "dead_head", None
        # Inside a stoppage between prev_r and next_r: classify head/tail/gap cleanly.
        if next_r["v0"] - t <= 2.0 and t <= next_r["v0"] + 1e-6:
            return "dead_head", None
        if t - prev_r["v1"] <= 2.0:
            return "dead_tail", None
        return "dead_gap", None

    def live_intervals_for_segment(
        self,
        t0: float,
        t1: float,
        *,
        tail_grace_sec: float = 0.0,
        unfrozen_slack_sec: float | None = None,
    ) -> list[dict]:
        """Return coalesced live-clock intervals overlapping ``[t0, t1]``."""
        lo_seg, hi_seg = float(t0), float(t1)
        unfrozen = self._slack if unfrozen_slack_sec is None else float(unfrozen_slack_sec)
        tail_grace = float(tail_grace_sec)
        out: list[dict] = []
        for idx, r in enumerate(self._live_runs):
            live_start = r["v0"] if r["frozen_before"] else (r["v0"] - unfrozen)
            live_end = r["v1"] + (tail_grace if r["frozen_after"] else unfrozen)
            if live_end < lo_seg - 1e-6:
                continue
            if live_start > hi_seg + 1e-6:
                break
            out.append({
                **r,
                "run_index": idx,
                "live_start": live_start,
                "live_end": live_end,
            })
        return out

    @staticmethod
    def _interp(times: list[float], games: list[float], t: float) -> float:
        if t <= times[0]:
            return games[0]
        if t >= times[-1]:
            return games[-1]
        k = bisect.bisect_right(times, t) - 1
        t0, t1 = times[k], times[k + 1]
        g0, g1 = games[k], games[k + 1]
        if t1 == t0:
            return g0
        return g0 + (g1 - g0) * (t - t0) / (t1 - t0)


class SegmentSpanClock:
    """Fallback clock from segment metadata when no ``game_data.db`` is available.

    Each segment's ``game_clock_elapsed_span`` is anchored at the midpoint of
    its frames' video span with slope 1 (running clock advances with video),
    clamped to the span. Less exact than OCR rows near segment edges.
    """

    def __init__(self, game: GamePeriods):
        self._game = game
        self._spans: list[tuple[float, float, float, float, int]] = []  # v0, v1, e0, e1, period

    def add_segment(
        self, period: int, elapsed_span: tuple[float, float], video_span: tuple[float, float]
    ) -> None:
        v0, v1 = float(video_span[0]), float(video_span[1])
        e0, e1 = float(elapsed_span[0]), float(elapsed_span[1])
        if v1 > v0 and e1 > e0:
            self._spans.append((v0, v1, e0, e1, int(period)))
            self._spans.sort()

    def lookup(self, video_time_sec: float) -> tuple[float, int] | None:
        t = float(video_time_sec)
        for v0, v1, e0, e1, period in self._spans:
            if v0 <= t <= v1:
                elapsed = min(max((e0 + e1) / 2.0 + (t - (v0 + v1) / 2.0), e0), e1)
                return self._game.period_start_sec(period) + elapsed, period
        return None

    def live_clock_state(
        self,
        video_time_sec: float,
        *,
        tail_grace_sec: float = 0.0,
        unfrozen_slack_sec: float | None = None,
    ) -> tuple[str, int | None]:
        """Fallback live-clock state when no OCR ``game_data.db`` exists."""
        t = float(video_time_sec)
        for idx, (v0, v1, _e0, _e1, _period) in enumerate(self._spans):
            if v0 - 1e-6 <= t <= v1 + 1e-6:
                return "live", idx
        return "dead_outside", None

    def live_intervals_for_segment(
        self,
        t0: float,
        t1: float,
        *,
        tail_grace_sec: float = 0.0,
        unfrozen_slack_sec: float | None = None,
    ) -> list[dict]:
        """Fallback live intervals from segment metadata spans."""
        lo_seg, hi_seg = float(t0), float(t1)
        out: list[dict] = []
        for idx, (v0, v1, e0, e1, period) in enumerate(self._spans):
            if v1 < lo_seg - 1e-6 or v0 > hi_seg + 1e-6:
                continue
            p_start = self._game.period_start_sec(period)
            out.append({
                "run_index": idx,
                "v0": v0,
                "v1": v1,
                "g0": p_start + e0,
                "g1": p_start + e1,
                "period": period,
                "frozen_before": False,
                "frozen_after": False,
                "live_start": v0,
                "live_end": v1,
            })
        return out


def build_game_clock(
    game_dir: Path,
    game: GamePeriods,
    *,
    game_db: Path | None = None,
    max_clock_row_gap_sec: float = 3.0,
    clock_edge_slack_sec: float = 1.5,
) -> VideoGameClock | SegmentSpanClock:
    """OCR-row clock when a ``game_data.db`` is available, segment-span fallback otherwise."""
    game_dir = Path(game_dir)
    if game_db is None:
        game_db = default_game_db_path(game_dir)
    if game_db is not None and Path(game_db).exists():
        return VideoGameClock.from_game_db(
            Path(game_db),
            max_row_gap_sec=max_clock_row_gap_sec,
            edge_slack_sec=clock_edge_slack_sec,
        )
    clock = SegmentSpanClock(game)
    metas = segment_metas(game_dir)
    for seg, path in segment_frame_files(game_dir):
        meta = metas.get(seg)
        if meta is None or "game_clock_elapsed_span" not in meta:
            continue
        with open(path, encoding="utf-8") as fh:
            frames = json.load(fh).get("frames", [])
        times = [f["video_time_sec"] for f in frames if f.get("video_time_sec") is not None]
        if len(times) >= 2:
            clock.add_segment(
                meta["period"], tuple(meta["game_clock_elapsed_span"]), (min(times), max(times))
            )
    return clock


# ---------------------------------------------------------------------------
# running game clock -> video time (the inverse map, for event seeking)
# ---------------------------------------------------------------------------


class GameClockIndex:
    """Running game clock -> video time from the OCR ``clock_sync`` rows.

    The broadcast clock has 1 s granularity and FREEZES during stoppages, so
    one (period, game second) can map to many video seconds. Callers say
    which end they want: ``"first"`` (the instant the clock reached that
    value — shots, hits, goals, the moment play stopped) or ``"last"`` (the
    last video second showing the value before the clock advanced again —
    faceoffs / period starts, i.e. when play resumed).
    """

    def __init__(self, rows: list[tuple[float, int, float]]):
        self._by_key: dict[tuple[int, int], list[float]] = {}
        self._secs_by_period: dict[int, list[int]] = {}
        for video_t, period, game_s in rows:
            key = (int(period), int(round(game_s)))
            self._by_key.setdefault(key, []).append(float(video_t))
        for (period, game_s) in self._by_key:
            self._secs_by_period.setdefault(period, []).append(game_s)
        for vals in self._by_key.values():
            vals.sort()
        for secs in self._secs_by_period.values():
            secs.sort()

    @classmethod
    def from_game_db(cls, db_path: Path) -> "GameClockIndex":
        con = sqlite3.connect(str(db_path))
        try:
            rows = con.execute(
                "select videoTimestamp, period, secondsFromStart from clock_sync order by videoTimestamp"
            ).fetchall()
        finally:
            con.close()
        return cls(rows)

    @property
    def periods(self) -> list[int]:
        return sorted(self._secs_by_period)

    def video_time(
        self, period: int, game_sec: float, *, kind: str = "first", max_gap_sec: float = 5.0
    ) -> tuple[float, float] | None:
        """``(video_time_sec, clock_error_sec)`` or None when the period has no rows.

        ``clock_error_sec`` is the distance to the nearest OCR'd clock second
        (0 when the exact second was read; interpolation is not attempted
        across a frozen clock because the freeze length is unknown).
        """
        secs = self._secs_by_period.get(int(period))
        if not secs:
            return None
        target = int(round(float(game_sec)))
        i = bisect.bisect_left(secs, target)
        candidates = [secs[j] for j in (i - 1, i) if 0 <= j < len(secs)]
        if not candidates:
            return None
        nearest = min(candidates, key=lambda s: (abs(s - target), s))
        if abs(nearest - target) > max_gap_sec:
            return None
        vals = self._by_key[(int(period), nearest)]
        video_t = vals[-1] if kind == "last" else vals[0]
        # a nearest-second miss shifts the estimate by the same amount
        return video_t + (target - nearest), float(abs(nearest - target))


def game_clock_runs(clock: "VideoGameClock") -> list[dict]:
    """The advancing-clock runs as plain dicts (video span -> game span)."""
    out = []
    for times, games, period in clock._runs:  # noqa: SLF001 - same module
        out.append({"v0": times[0], "v1": times[-1], "g0": games[0], "g1": games[-1],
                    "period": int(period)})
    return out
