"""Full-game identity pipeline (P5): broadcast recording -> who is on screen.

Inputs (all inference-legal, no reference tracking data):

- the broadcast recording (m3u8/mp4/ts; must be seekable),
- ``game_data.db`` with a ``clock_sync`` table (videoTimestamp -> period +
  secondsFromStart) — the video↔game-clock mapping,
- shifts + boxscore for the game (``fetching.nhl_game_inputs``).

Play segments are the maximal spans where the game clock *advances* in
``clock_sync`` (replays/stoppages/intermissions drop out, mirroring the
clock-moving windows the whole corpus was built on). Per segment::

    seek ─► decode @ ~30fps ─► YOLO ─► tracker ─► sampled crops ─► net
         ─► pooled evidence ─► assign.solve(roster, shifts, segment clock)

with a game-level embedding gallery carried across segments: confident
assignments deposit exemplars that give later, weaker tracklets a similarity
discount.

Output: ``intermediate/identity/games/<gameId>/segments/seg_*.json`` (one per
segment, resumable) + ``summary.json`` with timings and per-player stats.

Run::

    python -m deephockeyvision.identity.game_pipeline \
        --video <recording>.m3u8 \
        --game-db <game folder>/game_data.db \
        --game-id 2025030127 --season-start 2025 \
        --checkpoint <identity run>/best.pt
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.alignment.temporal.data_models import read_json, write_json
from deephockeyvision.clock.game_time import time_in_sec_from_start
from deephockeyvision.detection.person_detector import (
    DEFAULT_PERSON_MODEL as DEFAULT_YOLO_MODEL, load_person_detector as _load_yolo_model, predict_people, model_reference,
)
from deephockeyvision.identity import config as i_config
from deephockeyvision.identity.assign import (
    AssignConfig,
    compute_exclusions,
    relax_exclusions_by_evidence,
    solve,
)
from deephockeyvision.identity.candidate_scores import pooled_player_scores
from deephockeyvision.identity.clock_validation import read_clock_rows, validate_clock
from deephockeyvision.identity.evidence import pool_evidence, sample_frame_indices
from deephockeyvision.identity import evidence_split, team_mode
from deephockeyvision.identity.evidence_split import apply_evidence_splits
from deephockeyvision.identity.game_roster import GameRoster
from deephockeyvision.identity.tracklets import TARGET_FPS, _YOLO_BATCH, track_detections
from deephockeyvision.identity.shift_charts import ShiftChart
from deephockeyvision.identity.tracker import TrackerConfig, Tracklet
from deephockeyvision.device import default_device

MIN_REAL_FRAMES = 8
GALLERY_MARGIN = 1.5  # confidence margin to deposit a game-gallery exemplar
# Promoted 2026-12-12 (Tier A auto-promote): Pass-1 thumb capture skipping Pass-2
# decode, batched number-reader & nonplayer-clf inference, and shared handle reuse
# (HOCKEYVISION_FAST_IDENTITY=0 rolls back).
DEFAULT_FAST_IDENTITY = True
_FAST_IDENTITY_ENV = "HOCKEYVISION_FAST_IDENTITY"

# Promoted 2026-12-13 (Tier A auto-promote; full-game-only exempt for
# production_goal_run): parallel chunked VideoCapture crop extraction
# (HOCKEYVISION_FAST_IDENTITY_CROPS=0 rolls back bit-identically).
DEFAULT_FAST_IDENTITY_CROPS = True
_FAST_IDENTITY_CROPS_ENV = "HOCKEYVISION_FAST_IDENTITY_CROPS"


def fast_identity_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether Stage 1 full-game identity fast path is active."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_FAST_IDENTITY_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_FAST_IDENTITY)


def fast_identity_crops_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether parallel chunked crop extraction is active."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_FAST_IDENTITY_CROPS_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_FAST_IDENTITY_CROPS)
# Assignments whose posterior is essentially noise are demoted to unknown in
# the OUTPUT (the solver keeps them internally so exclusions stay coherent):
# a garbage-evidence tracklet "winning" a name at 0.03 is noise wearing a
# name tag (observed: a rink-side camera labeled #90 Moser at 0.037).
MIN_OUTPUT_CONFIDENCE = 0.15

# Shot handling inside a play segment. The broadcast occasionally cuts to the
# ice-level glass camera mid-play (clock stays up, so clock_sync keeps the
# span); tracklets must not chain across cuts, and glass-cam shots are
# excluded from identity (status "offcam") — players there are ~2.5x larger
# than on the standard elevated camera (median box height ~300 px vs ~120).
# Cut detection uses mean |Δluma| between consecutive processed frames on a
# 64x36 thumbnail. Hue/sat histograms fail here: both broadcast cameras see
# the same arena palette, so color barely changes across a cut. Measured on
# the pilot game: cuts spike to 57-70, fast pans stay <=20 (median 11-16).
SHOT_CUT_DIFF_ABS = 35.0
SHOT_CUT_DIFF_RATIO = 2.5
# Ice-level views are detected by BIG person boxes, normalized by frame height
# so 1080p and 720p broadcasts behave identically. On the standard elevated
# broadcast camera near-board players reach ~0.26-0.30 of frame height; on
# glass-cam / close-up cuts boxes >0.34 of frame height are a large fraction.
OFFCAM_MEDIAN_HEIGHT_PX = 220.0
OFFCAM_BIG_BOX_PX = 280.0
OFFCAM_MEDIAN_HEIGHT_FRAC = 0.26
OFFCAM_BIG_BOX_HEIGHT_FRAC = 0.34
OFFCAM_BIG_BOX_FRAC = 0.2
OFFCAM_MIN_BOXES = 10

# Physical rink-side cameras/photographers get person boxes that sit still
# for the whole segment (center drift 1-6 px; goalies >=28 px, faceoff-frozen
# players >=13 px measured). Motion alone is NOT sufficient: a power-play
# point man can post up for seconds — so the static veto additionally
# requires no readable sweater number (same guard as the bench veto). A
# parked player shows a number across 4 s; a camera never does.
STATIC_SPREAD_PX = 8.0
STATIC_MIN_FRAMES = 120  # 4 s at the 30 fps processing rate

# A tracklet whose crops show a clearly readable sweater number is exempt
# from a MARGINAL bench veto (guards against the legacy classifier's
# white-jersey vs not_on_rink confusion). A near-unanimous classifier
# verdict overrides the exemption: crowd fans wear numbered jerseys.
# Refs stay vetoable regardless (no readable sweater numbers).
BENCH_VETO_MAX_NUMBER_PEAK = 0.6
STRONG_VETO_FRACTION = 0.75

# The 5-class crop-net team head replaces the legacy TFLite veto.
# Team classes that are not on-ice players; a pooled-posterior argmax landing
# here (with >= NET_VETO_MIN_PROB mass) vetoes the tracklet.
NET_NONPLAYER_TEAM = {2: "ref", 3: "bench", 4: "camera"}
NET_VETO_MIN_PROB = 0.5


# ---------------------------------------------------------------------------
# clock_sync -> play segments
# ---------------------------------------------------------------------------


@dataclass
class Segment:
    index: int
    period: int
    video_start_sec: float
    video_end_sec: float
    rows: list[tuple[float, int, float]] = field(repr=False, default_factory=list)  # (video_t, period, game_elapsed)

    @property
    def duration_sec(self) -> float:
        return self.video_end_sec - self.video_start_sec


class SegmentClock:
    """assign-compatible clock for one segment (linear interp of sync rows)."""

    valid = True

    def __init__(self, segment: Segment):
        self.period = segment.period
        self._t = np.asarray([r[0] for r in segment.rows], dtype=float)
        elapsed_in_period = [r[2] - (r[1] - 1) * i_config.REGULATION_PERIOD_SEC for r in segment.rows]
        self._elapsed = np.asarray(elapsed_in_period, dtype=float)

    def elapsed_at(self, video_time_sec: float) -> float:
        return float(np.interp(video_time_sec, self._t, self._elapsed))


def goal_game_times(game_id: str, season: int, base_directory) -> dict[int, list[float]]:
    """Official non-shootout goal times in clock_sync's cumulative seconds."""
    path = t_config.play_by_play_dir(season, base_directory) / f"{game_id}.json"
    if not path.is_file():
        return {}
    return _goal_times(game_id, read_json(path))


def _goal_times(game_id: str, pbp: dict) -> dict[int, list[float]]:
    times: dict[int, list[float]] = {}
    for play in pbp.get("plays", []):
        if play.get("typeDescKey") != "goal":
            continue
        descriptor = play.get("periodDescriptor") or {}
        period = descriptor.get("number")
        remaining = play.get("timeRemaining")
        if period and remaining and descriptor.get("periodType") != "SO":
            times.setdefault(period, []).append(time_in_sec_from_start(period, remaining, game_id))
    return times


def validated_segments(game_db: Path, game_id: str, pbp: dict) -> list[Segment]:
    """Use the exact segment plan used by identity, including short goal runs."""
    rows = read_clock_rows(game_db)
    segments = _segments_from_rows(rows, goal_times=_goal_times(game_id, pbp))
    spans = [{"period": s.period, "game_clock_elapsed_span": [
        s.rows[i][2] - (s.period - 1) * i_config.REGULATION_PERIOD_SEC for i in (0, -1)
    ]} for s in segments]
    validate_clock(game_id, pbp, rows, spans)
    return segments


def load_segments(
    game_db: Path,
    *,
    max_row_gap_sec: float = 3.0,
    min_segment_sec: float = 6.0,
    pad_sec: float = 1.0,
    goal_times: dict[int, list[float]] | None = None,
) -> list[Segment]:
    return _segments_from_rows(read_clock_rows(game_db), max_row_gap_sec=max_row_gap_sec,
                               min_segment_sec=min_segment_sec, pad_sec=pad_sec, goal_times=goal_times)


def _segments_from_rows(raw_rows, *, max_row_gap_sec=3.0, min_segment_sec=6.0,
                        pad_sec=1.0, goal_times=None) -> list[Segment]:

    # Coalesce single-second clock-sample beat repeats: when 1 Hz sampling reads
    # the broadcast scorebug just before the integer second flips, a continuous
    # live-play run produces (v0, g), (v0+1, g), (v0+2, g+2). The game clock
    # never stopped (dv == dg == 2 across the 2 s window), so dropping the stale
    # repeated tick keeps the play intact and lets SegmentClock interpolate the
    # midpoint accurately instead of chopping continuous play into short slices.
    parsed = [(float(vt), int(per), float(gs)) for vt, per, gs in raw_rows]
    rows: list[tuple[float, int, float]] = []
    n_parsed = len(parsed)
    for idx, row in enumerate(parsed):
        if 0 < idx < n_parsed - 1:
            v0, p0, g0 = parsed[idx - 1]
            v1, p1, g1 = row
            v2, p2, g2 = parsed[idx + 1]
            if (
                p0 == p1 == p2
                and g1 == g0
                and 0 < v1 - v0 <= max_row_gap_sec
                and 0 < v2 - v1 <= max_row_gap_sec
                and v2 - v0 <= max_row_gap_sec
                and g2 - g0 >= 2.0
                and abs((g2 - g0) - (v2 - v0)) <= 0.5
            ):
                continue
        rows.append(row)

    segments: list[Segment] = []
    short_goal_segments: list[Segment] = []
    goal_times = goal_times or {}
    current: list[tuple[float, int, float]] = []

    def goals_near_end(segment: Segment):
        first, last = segment.rows[0][2], segment.rows[-1][2]
        return {(segment.period, goal) for goal in goal_times.get(segment.period, ())
                if first < goal <= last + 2 and last <= goal + 1}

    def _flush() -> None:
        if len(current) < 2:
            current.clear()
            return
        v0, v1 = current[0][0], current[-1][0]
        period = current[0][1]
        if v1 - v0 >= min_segment_sec:
            target = segments
        elif goal_times.get(period) and v1 - v0 >= 3.0:
            # A single ticking pair around a frozen scorebug or replay is not
            # enough evidence of a separate live-play segment.
            target = short_goal_segments
        else:
            current.clear()
            return
        target.append(Segment(
            index=len(target), period=period, video_start_sec=max(0.0, v0 - pad_sec),
            video_end_sec=v1 + pad_sec, rows=list(current),
        ))
        current.clear()

    prev = None
    for video_t, period, game_s in rows:
        row = (float(video_t), int(period), float(game_s))
        if prev is not None:
            same_period = row[1] == prev[1]
            video_gap = row[0] - prev[0]
            game_advance = row[2] - prev[2]
            # Running clock: video and game time advance together. A frozen or
            # regressing game clock (stoppage/replay overlay) breaks the run.
            consistent = same_period and 0 < video_gap <= max_row_gap_sec and 0 < game_advance <= video_gap + 2
            if not consistent:
                _flush()
        current.append(row)
        prev = row
    _flush()
    # Keep every existing identity/cache/track filename tied to its original
    # frames. Supplemental goal segments are processed after the legacy IDs.
    covered_goals = {
        (segment.period, goal)
        for segment in segments
        for goal in goal_times.get(segment.period, ())
        if segment.rows[0][2] < goal <= segment.rows[-1][2] + 2
    }
    for segment in short_goal_segments:
        uncovered_goals = goals_near_end(segment) - covered_goals
        if uncovered_goals:
            segment.index = len(segments)
            segments.append(segment)
            covered_goals.update(uncovered_goals)
    return segments


# ---------------------------------------------------------------------------
# per-segment processing
# ---------------------------------------------------------------------------


def _frame_thumb(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.resize(frame, (64, 36)), cv2.COLOR_BGR2GRAY).astype(np.float32)


def _detect_segment(
    cap: cv2.VideoCapture,
    segment: Segment,
    fps: float,
    yolo,
    device: str,
    cached_rows=None,
    *,
    cached_thumbs: dict[int, np.ndarray] | None = None,
    frame_height: int | None = None,
) -> list[dict]:
    stride = max(1, round(fps / TARGET_FPS))
    start = int(segment.video_start_sec * fps)
    end = int(segment.video_end_sec * fps)
    if cached_rows is not None and cached_thumbs is not None:
        cap_n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if hasattr(cap, "get") else 0
        eff_end = min(end, cap_n - 1) if cap_n > 0 else end
        expected = list(range(start, eff_end + 1, stride))
        fh = int(frame_height) if frame_height else (
            int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) if hasattr(cap, "get") else 0
        )
        if expected and fh > 0 and all(i in cached_rows and i in cached_thumbs for i in expected):
            return [
                {
                    "frame_index": i,
                    "video_time_sec": i / fps,
                    "frame_height": fh,
                    "detections": cached_rows[i]["detections"],
                    "thumb": cached_thumbs[i],
                }
                for i in expected
            ]
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    rows: list[dict] = []
    pending: list[tuple[int, np.ndarray]] = []

    def _flush() -> None:
        if not pending:
            return
        results = ([cached_rows[i]["detections"] for i, _ in pending] if cached_rows is not None
                   else predict_people(yolo, [frame for _, frame in pending], device))
        for (frame_index, frame), detections in zip(pending, results, strict=True):
            rows.append(
                {
                    "frame_index": frame_index,
                    "video_time_sec": frame_index / fps,
                    "frame_height": int(frame.shape[0]),
                    "detections": detections,
                    "thumb": _frame_thumb(frame),
                }
            )
        pending.clear()

    index = start
    while index <= end:
        if (index - start) % stride:
            if not cap.grab():
                break
            index += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break
        pending.append((index, frame))
        if len(pending) >= _YOLO_BATCH:
            _flush()
        index += 1
    _flush()
    rows.sort(key=lambda r: r["frame_index"])
    return rows


def split_shots(rows: list[dict]) -> list[tuple[int, int]]:
    """Row-index spans of camera shots (cut = luma-difference spike)."""
    if not rows:
        return []
    diffs = np.asarray(
        [float(np.abs(rows[i]["thumb"] - rows[i - 1]["thumb"]).mean()) for i in range(1, len(rows))]
    )
    threshold = max(SHOT_CUT_DIFF_ABS, SHOT_CUT_DIFF_RATIO * float(np.median(diffs))) if len(diffs) else SHOT_CUT_DIFF_ABS
    spans = []
    start = 0
    for i, diff in enumerate(diffs, start=1):
        if diff > threshold:
            spans.append((start, i))
            start = i
    spans.append((start, len(rows)))
    return spans


def _offcam_shot(rows: list[dict]) -> bool:
    heights = np.asarray([d["bbox"][3] - d["bbox"][1] for r in rows for d in r["detections"]], dtype=float)
    if len(heights) < OFFCAM_MIN_BOXES:
        return False
    frame_heights = [float(r["frame_height"]) for r in rows if r.get("frame_height")]
    if frame_heights:
        frame_h = float(np.median(frame_heights))
        rel = heights / max(frame_h, 1.0)
        big_frac = float((rel > OFFCAM_BIG_BOX_HEIGHT_FRAC).mean())
        return big_frac >= OFFCAM_BIG_BOX_FRAC or float(np.median(rel)) > OFFCAM_MEDIAN_HEIGHT_FRAC
    big_frac = float((heights > OFFCAM_BIG_BOX_PX).mean())
    return big_frac >= OFFCAM_BIG_BOX_FRAC or float(np.median(heights)) > OFFCAM_MEDIAN_HEIGHT_PX


def _is_static(tracklet: Tracklet) -> bool:
    real = [f for f in tracklet.frames if not f.interpolated]
    if len(real) < STATIC_MIN_FRAMES:
        return False
    cx = np.asarray([(f.bbox[0] + f.bbox[2]) / 2 for f in real])
    cy = np.asarray([(f.bbox[1] + f.bbox[3]) / 2 for f in real])
    return float(np.hypot(cx.std(), cy.std())) < STATIC_SPREAD_PX


def _collect_segment_crops(
    cap: cv2.VideoCapture,
    tracklets: list[Tracklet],
    *,
    video_path: str | Path | None = None,
    fast_crops: bool | None = None,
) -> dict[int, list[tuple[int, np.ndarray]]]:
    """Sampled (frame_index, crop) pairs per tracklet — frame indices are
    needed downstream by the evidence splitter."""
    wanted: dict[int, list[tuple[int, tuple]]] = {}
    for tracklet in tracklets:
        real = [f for f in tracklet.frames if not f.interpolated]
        for pick in sample_frame_indices(len(real)):
            frame = real[pick]
            wanted.setdefault(frame.frame_index, []).append((tracklet.tracklet_id, frame.bbox))
    crops: dict[int, list[tuple[int, np.ndarray]]] = {t.tracklet_id: [] for t in tracklets}
    if not wanted:
        return crops
    ordered = sorted(wanted)
    span = ordered[-1] - ordered[0]
    if (
        fast_identity_crops_enabled(fast_crops)
        and video_path is not None
        and len(ordered) >= 120
        and span >= 900
        and Path(video_path).is_file()
    ):
        from concurrent.futures import ThreadPoolExecutor

        n_workers = min(4, max(2, span // 600))
        chunk_sz = (len(ordered) + n_workers - 1) // n_workers
        chunks = [ordered[i : i + chunk_sz] for i in range(0, len(ordered), chunk_sz)]
        vpath_str = str(video_path)

        def _decode_crop_chunk(chunk_fis: list[int]) -> list[tuple[int, int, np.ndarray]] | None:
            wcap = cv2.VideoCapture(vpath_str, cv2.CAP_FFMPEG)
            try:
                if not wcap.isOpened():
                    wcap = cv2.VideoCapture(vpath_str)
                if not wcap.isOpened():
                    return None
                chunk_set = set(chunk_fis)
                wcap.set(cv2.CAP_PROP_POS_FRAMES, float(chunk_fis[0]))
                idx = chunk_fis[0]
                last_fi = chunk_fis[-1]
                pos_ptr = 0
                n_ch = len(chunk_fis)
                out_rows: list[tuple[int, int, np.ndarray]] = []
                while idx <= last_fi:
                    while pos_ptr < n_ch and chunk_fis[pos_ptr] < idx:
                        pos_ptr += 1
                    if pos_ptr >= n_ch:
                        break
                    next_fi = chunk_fis[pos_ptr]
                    if next_fi - idx > 180:
                        wcap.set(cv2.CAP_PROP_POS_FRAMES, float(next_fi))
                        idx = next_fi
                    if idx not in chunk_set:
                        if not wcap.grab():
                            break
                        idx += 1
                        continue
                    ok, image = wcap.read()
                    if not ok:
                        break
                    actual = int(round(wcap.get(cv2.CAP_PROP_POS_FRAMES))) - 1
                    if actual != idx:
                        return None
                    h, w = image.shape[:2]
                    for tid, (x1, y1, x2, y2) in wanted[idx]:
                        left, top = max(0, int(x1)), max(0, int(y1))
                        right, bottom = min(w, int(x2)), min(h, int(y2))
                        if right > left and bottom - top >= 12:
                            out_rows.append((tid, idx, image[top:bottom, left:right].copy()))
                    idx += 1
                return out_rows
            finally:
                wcap.release()

        with ThreadPoolExecutor(max_workers=len(chunks), thread_name_prefix="id-crops") as ex:
            results = list(ex.map(_decode_crop_chunk, chunks))
        if all(r is not None for r in results):
            for chunk_rows in results:
                assert chunk_rows is not None
                for tid, fi, crop in chunk_rows:
                    crops[tid].append((fi, crop))
            return crops

    cap.set(cv2.CAP_PROP_POS_FRAMES, ordered[0])
    index = ordered[0]
    last = ordered[-1]
    while index <= last:
        if index not in wanted:
            if not cap.grab():
                break
            index += 1
            continue
        ok, image = cap.read()
        if not ok:
            break
        h, w = image.shape[:2]
        for tid, (x1, y1, x2, y2) in wanted[index]:
            left, top = max(0, int(x1)), max(0, int(y1))
            right, bottom = min(w, int(x2)), min(h, int(y2))
            if right > left and bottom - top >= 12:
                # Copy: a slice would keep its whole 1080p frame alive until the
                # segment ends -- ~37 GiB on 2026020209's longest segment, at the
                # commit limit of a 32 GB machine. Values are identical.
                crops[tid].append((index, image[top:bottom, left:right].copy()))
        index += 1
    return crops


def classify_non_players(
    crops: dict[int, list[np.ndarray]],
    classifier,
    *,
    samples: int = 5,
    veto_fraction: float = 0.5,
    number_peaks: dict[int, float] | None = None,
) -> dict[int, str]:
    """Legacy home/away/ref/not_on_rink classifier votes -> tracklet veto.

    Officials and bench/crowd people are not identifiable candidates; left in
    the assignment they soak up low-confidence claims AND their claims block
    the real player via mutual exclusion (observed: a coach labeled as a
    dressed forward). Returns tracklet_id -> "ref" | "bench" for vetoed ones.

    ``number_peaks`` (tracklet_id -> max single-frame number confidence), when
    provided, exempts clearly-readable players from the *bench* veto — the
    legacy model sometimes confuses bright away jerseys with ``not_on_rink``.
    """
    if classifier is None:
        return {}
    from deephockeyvision.detection.team_classification import normalize_old_classifier_label

    vetoed: dict[int, str] = {}
    for tid, crop_list in crops.items():
        sample = [c for _, c in crop_list[:samples]]
        if not sample:
            continue
        votes: dict[str, int] = {}
        for crop in sample:
            label = normalize_old_classifier_label(classifier.classify_crop(crop)[0])
            votes[label] = votes.get(label, 0) + 1
        total = sum(votes.values())
        nonplayer_frac = (votes.get("ref", 0) + votes.get("not_on_rink", 0)) / total
        readable = number_peaks is not None and number_peaks.get(tid, 0.0) >= BENCH_VETO_MAX_NUMBER_PEAK
        if votes.get("ref", 0) / total >= veto_fraction:
            vetoed[tid] = "ref"
        elif nonplayer_frac >= STRONG_VETO_FRACTION:
            # Unanimous-ish classifier verdict overrides the number guard:
            # crowd fans WEAR jerseys with readable numbers (observed: a fan
            # assigned #10 Perry because the net read his jersey).
            vetoed[tid] = "bench"
        elif nonplayer_frac >= veto_fraction and not readable:
            vetoed[tid] = "bench"
    return vetoed


def classify_non_players_from_net(
    evidences: list,
    *,
    number_peaks: dict[int, float] | None = None,
) -> dict[int, str]:
    """5-class team-head veto — replaces the legacy TFLite votes.

    A tracklet whose pooled team posterior argmaxes to ref / not-on-ice / camera
    (with >= NET_VETO_MIN_PROB mass) is vetoed. The bench(not-on-ice) veto keeps
    classify_non_players' readable-number guard — a bright away jersey the net
    briefly calls not-on-ice but whose number is clearly read is a real player —
    unless the net is near-unanimous (a crowd fan who WEARS a number). Refs and
    cameras carry no readable sweater, so they veto unconditionally above the
    confidence floor. No-ops on 2-/4-class checkpoints (no camera/other head).
    """
    vetoed: dict[int, str] = {}
    for e in evidences:
        team = np.exp(e.team_logp)
        if len(team) < 5:
            continue
        pred = int(np.argmax(team))
        reason = NET_NONPLAYER_TEAM.get(pred)
        if reason is None or float(team[pred]) < NET_VETO_MIN_PROB:
            continue
        if reason == "bench" and float(team[pred]) < STRONG_VETO_FRACTION:
            readable = number_peaks is not None and number_peaks.get(e.tracklet_id, 0.0) >= BENCH_VETO_MAX_NUMBER_PEAK
            if readable:
                continue
        vetoed[e.tracklet_id] = reason
    return vetoed


# Standalone non-player classifier veto: pool the deployment-
# trained classifier over a tracklet's crops. Beats the legacy/5-class veto on
# the per-detection eval (non-player->player leak 1.6% vs 7.0%).
CLF_VETO_FRACTION = 0.5
CLF_STRONG_FRACTION = 0.75


def classify_non_players_from_clf(
    crops,
    clf,
    device,
    *,
    samples: int = 8,
    number_peaks=None,
    fast: bool | None = None,
) -> dict[int, str]:
    """Veto ref / not-on-ice tracklets using the standalone nonplayer_clf.

    Pools the classifier's softmax over evenly-sampled crops of each tracklet.
    ref-dominant -> "ref"; not-on-ice-dominant -> "not_on_ice" (camera/crowd/
    bench), with the readable-number guard so a clearly-numbered player is kept."""
    from deephockeyvision.identity.evidence import sample_frame_indices
    from deephockeyvision.identity.nonplayer_clf import CLASS_IDX, predict_crops

    vetoed: dict[int, str] = {}
    if fast_identity_enabled(fast):
        all_imgs: list[np.ndarray] = []
        spans: list[tuple[int, int, int]] = []
        for tid, crop_list in crops.items():
            picks = sample_frame_indices(len(crop_list), max_samples=samples)
            imgs = [crop_list[i][1] for i in picks]
            if not imgs:
                continue
            s0 = len(all_imgs)
            all_imgs.extend(imgs)
            spans.append((tid, s0, len(all_imgs)))
        if not all_imgs:
            return vetoed
        probs = predict_crops(clf, all_imgs, device, fast=fast)
        for tid, s0, s1 in spans:
            mean = probs[s0:s1].mean(axis=0)
            ref, noi = float(mean[CLASS_IDX["ref"]]), float(mean[CLASS_IDX["not_on_ice"]])
            readable = number_peaks is not None and number_peaks.get(tid, 0.0) >= BENCH_VETO_MAX_NUMBER_PEAK
            if ref >= CLF_VETO_FRACTION:
                vetoed[tid] = "ref"
            elif noi >= CLF_VETO_FRACTION and (noi >= CLF_STRONG_FRACTION or not readable):
                vetoed[tid] = "not_on_ice"
        return vetoed

    for tid, crop_list in crops.items():
        picks = sample_frame_indices(len(crop_list), max_samples=samples)
        imgs = [crop_list[i][1] for i in picks]
        if not imgs:
            continue
        mean = predict_crops(clf, imgs, device, fast=fast).mean(axis=0)
        ref, noi = float(mean[CLASS_IDX["ref"]]), float(mean[CLASS_IDX["not_on_ice"]])
        readable = number_peaks is not None and number_peaks.get(tid, 0.0) >= BENCH_VETO_MAX_NUMBER_PEAK
        if ref >= CLF_VETO_FRACTION:
            vetoed[tid] = "ref"
        elif noi >= CLF_VETO_FRACTION and (noi >= CLF_STRONG_FRACTION or not readable):
            vetoed[tid] = "not_on_ice"
    return vetoed


def process_segment(
    segment: Segment,
    cap: cv2.VideoCapture,
    fps: float,
    *,
    yolo,
    net,
    device: str,
    roster: GameRoster,
    shifts: ShiftChart | None,
    assign_cfg: AssignConfig,
    gallery: dict[int, np.ndarray],
    names: dict[int, str],
    classifier=None,
    nonplayer_clf=None,
    cached_rows=None,
    cached_thumbs: dict[int, np.ndarray] | None = None,
    frame_height: int | None = None,
    team_prior=None,
    fast: bool | None = None,
    video_path: str | Path | None = None,
) -> tuple[dict, dict]:
    from deephockeyvision.identity.model import infer

    use_fast = fast_identity_enabled(fast)
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    rows = _detect_segment(
        cap,
        segment,
        fps,
        yolo,
        device,
        cached_rows=cached_rows,
        cached_thumbs=cached_thumbs,
        frame_height=frame_height,
    )
    timings["detect"] = time.perf_counter() - t0

    # Track per SHOT (tracklets must not chain across broadcast cuts), and
    # tag whole shots as off-camera when box sizes say ice-level view.
    t0 = time.perf_counter()
    tracker_cfg = TrackerConfig(suppress_duplicate_spawns=True, two_stage=True)
    shots = split_shots(rows)
    shot_records = []
    tracklets: list[Tracklet] = []
    offcam_ids: set[int] = set()
    next_id = 0
    for a, b in shots:
        shot_rows = rows[a:b]
        shot_tracks = track_detections(shot_rows, tracker_cfg)
        offcam = _offcam_shot(shot_rows)
        shot_records.append(
            {
                "video_span_sec": [round(shot_rows[0]["video_time_sec"], 2), round(shot_rows[-1]["video_time_sec"], 2)],
                "frames": len(shot_rows),
                "offcam": offcam,
            }
        )
        for tracklet in shot_tracks:
            tracklet.tracklet_id += next_id
            if offcam:
                offcam_ids.add(tracklet.tracklet_id)
        if shot_tracks:
            next_id = max(t.tracklet_id for t in shot_tracks) + 1
        tracklets.extend(shot_tracks)
    scoreable = [t for t in tracklets if sum(1 for f in t.frames if not f.interpolated) >= MIN_REAL_FRAMES]
    timings["track"] = time.perf_counter() - t0

    vetoed: dict[int, str] = {}
    for tracklet in scoreable:
        if tracklet.tracklet_id in offcam_ids:
            vetoed[tracklet.tracklet_id] = "offcam"
    early_vetoed = [t for t in scoreable if t.tracklet_id in vetoed]
    scoreable = [t for t in scoreable if t.tracklet_id not in vetoed]

    t0 = time.perf_counter()
    crops = _collect_segment_crops(cap, scoreable, video_path=video_path)
    scoreable = [t for t in scoreable if crops[t.tracklet_id]]
    timings["crops"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    flat: list[np.ndarray] = []
    for tracklet in scoreable:
        flat.extend(c for _, c in crops[tracklet.tracklet_id])
    outputs = infer.predict(net, flat, device=device, fast=use_fast if fast is not None else None) if flat else None
    timings["net"] = time.perf_counter() - t0

    # Chimera fix: split tracklets where per-crop number reads switch, then
    # pool evidence per piece from the already-computed outputs.
    t0 = time.perf_counter()
    num_split = 0
    if outputs is not None:
        scoreable, crops, output_indices, next_id, num_split = apply_evidence_splits(
            scoreable, crops, outputs, next_id=next_id, min_real_frames=MIN_REAL_FRAMES
        )
    else:
        output_indices = {}
    reader = getattr(net, "number_reader", None)
    batched_reader_logp: dict[int, np.ndarray] | None = None
    if reader is not None and use_fast and scoreable:
        from deephockeyvision.identity.number_reader import batch_tracklet_number_logp

        batched_reader_logp = batch_tracklet_number_logp(
            reader,
            {t.tracklet_id: [c for _, c in crops[t.tracklet_id]] for t in scoreable},
            device,
            fast=fast,
        )
    evidences, spans = [], []
    for tracklet in scoreable:
        idx = output_indices[tracklet.tracklet_id]
        evidences.append(
            pool_evidence(
                tracklet.tracklet_id,
                outputs["number_probs"][idx],
                outputs["team_probs"][idx],
                outputs["position_probs"][idx],
                outputs["embeddings"][idx],
            )
        )
        if reader is not None:
            # digit reader evidence (names players the crop net never trained on)
            if batched_reader_logp is not None:
                evidences[-1].reader_logp = batched_reader_logp[tracklet.tracklet_id]
            else:
                from deephockeyvision.identity.number_reader import tracklet_number_logp
                evidences[-1].reader_logp = tracklet_number_logp(
                    reader, [c for _, c in crops[tracklet.tracklet_id]], device, fast=fast
                )
        real_times = [f.video_time_sec for f in tracklet.frames if not f.interpolated]
        spans.append((min(real_times), max(real_times)))
    static_candidates = {t.tracklet_id for t in scoreable if _is_static(t)}
    timings["split"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    number_peaks = {e.tracklet_id: e.number_peak for e in evidences}
    for tid in static_candidates:
        if number_peaks.get(tid, 0.0) < BENCH_VETO_MAX_NUMBER_PEAK:
            vetoed[tid] = "static"
    if nonplayer_clf is not None:
        # the standalone deployment-trained classifier (beats
        # legacy + the 5-class head on the per-detection eval).
        vetoed.update(
            classify_non_players_from_clf(
                crops, nonplayer_clf, device, number_peaks=number_peaks, fast=fast
            )
        )
    elif getattr(net.cfg, "num_team_classes", 2) >= 5:
        # 5-class crop net: its own team head tags ref/not-on-ice/camera.
        vetoed.update(classify_non_players_from_net(evidences, number_peaks=number_peaks))
    else:
        vetoed.update(classify_non_players(crops, classifier, number_peaks=number_peaks))
    keep = [i for i, t in enumerate(scoreable) if t.tracklet_id not in vetoed]
    non_players = early_vetoed + [t for t in scoreable if t.tracklet_id in vetoed]
    scoreable = [scoreable[i] for i in keep]
    evidences = [evidences[i] for i in keep]
    spans = [spans[i] for i in keep]
    timings["veto"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    clock = SegmentClock(segment)
    # Which sweater colour is which team, from numbers + the shift chart, pooled
    # with the game's earlier segments (identity.team_mode).
    team_record = team_mode.resolve(evidences, spans, roster, clock, shifts, prior=team_prior)
    tracklet_boxes = {
        t.tracklet_id: {f.frame_index: f.bbox for f in t.frames if not f.interpolated} for t in scoreable
    }
    exclusions = relax_exclusions_by_evidence(compute_exclusions(tracklet_boxes), evidences)
    assignments = solve(
        evidences, spans, roster, clock, shifts, assign_cfg, external_gallery=gallery, exclusions=exclusions,
        trained_numbers=getattr(net, "trained_numbers", None),
    )
    timings["assign"] = time.perf_counter() - t0

    evidence_by_id = {e.tracklet_id: e for e in evidences}
    tracklet_by_id = {t.tracklet_id: t for t in scoreable}
    identified = 0
    rows_out = []
    for assignment in assignments:
        tracklet = tracklet_by_id[assignment.tracklet_id]
        if assignment.player_id is not None and assignment.margin >= GALLERY_MARGIN:
            embedding = evidence_by_id[assignment.tracklet_id].embedding
            previous = gallery.get(assignment.player_id)
            merged = embedding if previous is None else previous * 0.7 + embedding * 0.3
            gallery[assignment.player_id] = merged / max(np.linalg.norm(merged), 1e-6)
        demoted = assignment.player_id is not None and assignment.confidence < MIN_OUTPUT_CONFIDENCE
        identified += assignment.player_id is not None and not demoted
        row_out = {
            "tracklet_id": assignment.tracklet_id,
            "status": "player",
            "player_id": None if demoted else assignment.player_id,
            "sweater": None if demoted else assignment.sweater,
            "team_side": None if demoted else assignment.team_side,
            "name": None if demoted else names.get(assignment.player_id or -1),
            # Kept for diagnosability: the solver-time claim still blocks
            # rivals via exclusions even when demoted from the output.
            "solver_sweater": assignment.sweater,
            "solver_name": names.get(assignment.player_id or -1),
            # Keep the unresolved local evidence for the bounded downstream
            # graph. This contains no reference tracking data and does not use the final
            # solver claim, shifts, exclusions, or gallery.
            "player_scores": pooled_player_scores(
                evidence_by_id[assignment.tracklet_id], roster.players.values(), assign_cfg
            ),
        }
        if os.environ.get("HV_DEBUG_EVIDENCE"):
            evidence = evidence_by_id[assignment.tracklet_id]
            probs = np.exp(evidence.number_logp)
            top = np.argsort(probs)[::-1][:3]
            row_out["evidence_top3"] = [[int(k), round(float(probs[k]), 3)] for k in top]
            row_out["evidence_team"] = [round(float(v), 3) for v in np.exp(evidence.team_logp)]
            row_out["exclusion_ids"] = sorted(exclusions.get(assignment.tracklet_id, set()))
        rows_out.append(
            {
                **row_out,
                "confidence": round(assignment.confidence, 3),
                "margin": round(assignment.margin, 2),
                "frames": [
                    [f.frame_index, *[round(v, 1) for v in f.bbox], 1 if f.interpolated else 0]
                    for f in tracklet.frames
                ],
            }
        )
    for tracklet in non_players:
        rows_out.append(
            {
                "tracklet_id": tracklet.tracklet_id,
                "status": vetoed[tracklet.tracklet_id],  # ref | bench
                "player_id": None,
                "sweater": None,
                "team_side": None,
                "name": None,
                "confidence": 0.0,
                "margin": 0.0,
                "frames": [
                    [f.frame_index, *[round(v, 1) for v in f.bbox], 1 if f.interpolated else 0]
                    for f in tracklet.frames
                ],
            }
        )

    record = {
        "segment": segment.index,
        "period": segment.period,
        "video_span_sec": [round(segment.video_start_sec, 2), round(segment.video_end_sec, 2)],
        "game_clock_elapsed_span": [round(clock.elapsed_at(segment.video_start_sec), 1), round(clock.elapsed_at(segment.video_end_sec), 1)],
        "processed_frames": len(rows),
        "tracklets_total": len(tracklets),
        "tracklets_scored": len(scoreable),
        "tracklets_identified": identified,
        "tracklets_vetoed": len(non_players),
        "tracklets_split": num_split,
        "identity_frame_width": int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH))),
        "candidate_scores": "pooled_number_team_position_v1",
        "team_mode": team_record,
        "shots": shot_records,
        "timings_sec": {k: round(v, 2) for k, v in timings.items()},
        "tracklets": rows_out,
    }
    return record, timings


# ---------------------------------------------------------------------------
# Resume state + provenance
# ---------------------------------------------------------------------------


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _save_gallery(path: Path, gallery: dict[int, np.ndarray]) -> None:
    """Persist the cross-segment ReID gallery so a resumed run keeps earlier-game
    memory. Segment records do NOT store embeddings, so without this the gallery
    restarts empty on resume and every later segment loses all prior exemplars.
    Written atomically (temp + os.replace) so an interrupt can't corrupt it."""
    tmp = path.parent / (path.name + ".tmp")
    with open(tmp, "wb") as fh:  # a file object skips np.savez's ".npz" munging
        np.savez(fh, **{str(pid): emb for pid, emb in gallery.items()})
    os.replace(tmp, path)


def _load_gallery(path: Path) -> dict[int, np.ndarray]:
    if not path.exists():
        return {}
    with np.load(path) as data:
        return {int(k): data[k] for k in data.files}


def _warn_provenance_mismatch(seg_path: Path, provenance: dict) -> None:
    """A resume that lands on segments produced by a different checkpoint/clf/commit
    silently mixes generations. Surface it (the review's rejoin hazard)."""
    try:
        prev = read_json(seg_path).get("provenance")
    except (OSError, ValueError):
        return
    for key in ("checkpoint", "nonplayer_clf", "evidence_split_rule", "git_commit"):
        if prev and prev.get(key) != provenance.get(key):
            print(
                f"[game] WARNING: resuming across a {key} change "
                f"({prev.get(key)!r} -> {provenance.get(key)!r}); artifact mixes generations",
                flush=True,
            )


def layout_changed(out_dir: Path, segments: list[Segment]) -> bool:
    """Even identical video frames can refer to different shifts after clock repair."""
    expected = {f"seg_{s.index:04d}.json": s for s in segments}
    for path in (out_dir / "segments").glob("seg_*.json"):
        data = read_json(path)
        s = expected.get(path.name)
        if not s or s.period != data.get("period"):
            return True
        if [round(s.video_start_sec, 2), round(s.video_end_sec, 2)] != data.get("video_span_sec"):
            return True
        if s.rows:
            elapsed = [round(s.rows[i][2] - (s.period - 1) * i_config.REGULATION_PERIOD_SEC, 1)
                       for i in (0, -1)]
            if elapsed != data.get("game_clock_elapsed_span"):
                return True
    return False


def retire_changed_layout(out_dir: Path, segments: list[Segment]) -> Path | None:
    """Isolate stale segment-indexed products before an unrestricted overwrite.

    An interrupted run may contain only a prefix. Keep compatible caches in
    that case. Move the identity records last so interruption is recoverable.
    """
    if not segments:
        raise ValueError("no playable segments, existing products retained")
    if not layout_changed(out_dir, segments):
        return None
    backup = out_dir.parent / ".superseded" / out_dir.name / str(time.time_ns())
    backup.mkdir(parents=True)
    for name in ("camera", "camera_smoothed", "tracks", "puck_candidates", "puck",
                 "prior_inferred", "occupancy_inferred", "puck_retracked", "entity_puck",
                 "metrics", "detections", "gallery.npz", "summary.json", "segments"):
        source = out_dir / name
        if source.exists():
            source.rename(backup / name)
    (out_dir / "segments").mkdir(exist_ok=True)
    print(f"[game] changed segment layout, previous products saved at {backup}", flush=True)
    return backup


def _summarize_game(seg_dir: Path, names: dict[int, str]) -> dict:
    """Aggregate per-player named-frame totals + stage timings across ALL segment
    files on disk (not just this run's) so summary.json is never a partial-run
    artifact after a resume or a --limit-segments run."""
    player_frames: dict[int, int] = {}
    totals: dict[str, float] = {}
    covered_sec = 0.0
    seg_files = sorted(seg_dir.glob("seg_*.json"))
    for p in seg_files:
        rec = read_json(p)
        span = rec.get("video_span_sec")
        if span and len(span) == 2:
            covered_sec += max(0.0, float(span[1]) - float(span[0]))
        for row in rec.get("tracklets", []):
            pid = row.get("player_id")
            if pid is not None:
                real = sum(1 for f in row["frames"] if not f[5])
                player_frames[pid] = player_frames.get(pid, 0) + real
        for key, value in rec.get("timings_sec", {}).items():
            totals[key] = totals.get(key, 0.0) + float(value)
    named = {names.get(pid, str(pid)): c for pid, c in sorted(player_frames.items(), key=lambda kv: -kv[1])}
    return {
        "segments": len(seg_files),
        "covered_min": round(covered_sec / 60, 1),
        "stage_totals_sec": {k: round(v, 1) for k, v in totals.items()},
        "players_identified": len(player_frames),
        "player_frames": named,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", required=True)
    parser.add_argument("--game-db", required=True)
    parser.add_argument("--game-id", required=True)
    parser.add_argument("--season-start", type=int, required=True)
    parser.add_argument("--checkpoint", default=None,
                        help="Crop-net checkpoint; defaults to the production 5-class net "
                             "(identity.config.production_checkpoint).")
    parser.add_argument("--person-model", "--yolo-model", dest="yolo_model", default=DEFAULT_YOLO_MODEL)
    parser.add_argument("--camera-stride", type=int, default=4)
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--base-directory", default=str(t_config.DEFAULT_BASE_DIRECTORY))
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--limit-segments", type=int, default=None)
    parser.add_argument("--no-team-veto", action="store_true", help="Skip the legacy ref/bench crop veto.")
    parser.add_argument("--nonplayer-clf", default=None,
                        help="Standalone non-player classifier checkpoint; defaults to the production "
                             "one (config.production_nonplayer_clf). Use --no-nonplayer-clf to disable.")
    parser.add_argument("--no-nonplayer-clf", action="store_true")
    parser.add_argument("--number-reader", default=None,
                        help="digit-reader checkpoint (default: production number_reader_v2; 'off' = rollback)")
    parser.add_argument("--reuse-detections-from", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else i_config.identity_intermediate_dir(args.season_start, args.base_directory) / "games" / args.game_id
    )
    seg_dir = out_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    feed = t_config.play_by_play_dir(args.season_start, args.base_directory) / f"{args.game_id}.json"
    segments = validated_segments(Path(args.game_db), args.game_id, read_json(feed) if feed.is_file() else {})
    if not args.overwrite and layout_changed(out_dir, segments):
        raise RuntimeError("recording clock changed; rerun game_pipeline with --overwrite")
    if args.limit_segments:
        segments = segments[: args.limit_segments]
    elif args.overwrite:
        backup = retire_changed_layout(out_dir, segments)
        if backup and args.reuse_detections_from:
            from deephockeyvision.detection.reuse import remember_retired
            remember_retired(out_dir, backup, Path(args.video))
    covered = sum(s.duration_sec for s in segments)
    print(f"[game] {len(segments)} play segments, {covered/60:.1f} min of running clock", flush=True)

    roster = GameRoster.load(args.game_id, args.season_start, args.base_directory)
    names = {p.player_id: (p.name or "").split()[-1] for p in roster.players.values()}
    try:
        shifts = ShiftChart.load(args.game_id, args.season_start, args.base_directory)
    except FileNotFoundError:
        shifts = None
        print("[game] WARNING: no shift chart; availability prior disabled", flush=True)

    from deephockeyvision.identity.model import infer

    cache_dir = t_config.temporal_intermediate_dir(args.season_start, args.base_directory) / "model_cache" / "yolo"
    yolo = _load_yolo_model(args.yolo_model, model_cache_dir=cache_dir, device=args.device)
    checkpoint = args.checkpoint or str(i_config.production_checkpoint(args.base_directory))
    net = infer.load(checkpoint, device=args.device)
    from deephockeyvision.identity.number_reader import attach_production_reader
    reader_path = attach_production_reader(net, device=args.device, checkpoint=args.number_reader)
    print(f"[game] number reader: {reader_path}", flush=True)
    print(f"[game] crop net: {checkpoint}", flush=True)
    assign_cfg = AssignConfig()
    if assign_cfg.availability_hard_exclude and shifts is not None:
        clocks = ({"period": s.period, "game_clock_elapsed_span": [None, SegmentClock(s).elapsed_at(s.video_end_sec)]}
                  for s in segments if s.rows)
        shifts.check_periods(clocks, args.season_start, args.base_directory)
        if shifts.clock_conflict:
            assign_cfg.availability_hard_exclude = False
            print("[game] strict shift exclusion disabled for unreliable periods", flush=True)

    nonplayer_clf = None
    clf_path = None
    if not args.no_nonplayer_clf:
        from deephockeyvision.identity.nonplayer_clf import load_classifier
        clf_path = args.nonplayer_clf or str(i_config.production_nonplayer_clf(args.base_directory))
        nonplayer_clf = load_classifier(clf_path, device=args.device)
        print(f"[game] non-player veto: standalone classifier {clf_path}", flush=True)

    classifier = None
    if nonplayer_clf is not None:
        pass  # standalone classifier handles the veto
    elif net.cfg.num_team_classes >= 5:
        # The crop net's own team head does the non-player veto; the
        # legacy TFLite model is not loaded (closes the circular teacher).
        print("[game] non-player veto: 5-class crop-net team head", flush=True)
    elif not args.no_team_veto:
        from deephockeyvision.detection import team_classification as teamcls

        try:
            classifier = teamcls.OldHockeyTFLitePlayerTypeClassifier()
        except (FileNotFoundError, RuntimeError) as exc:
            print(f"[game] team veto disabled: {exc}", flush=True)

    from deephockeyvision.model_registry import file_sha256

    provenance = {
        "person_detector": model_reference(args.yolo_model),
        "checkpoint": checkpoint,
        "checkpoint_sha256": file_sha256(checkpoint),
        "nonplayer_clf_sha256": file_sha256(clf_path) if clf_path else None,
        "number_reader_sha256": file_sha256(reader_path) if reader_path else None,
        "yolo_model": args.yolo_model,
        "nonplayer_clf": clf_path,
        "number_reader": reader_path,
        "evidence_split_rule": evidence_split.BOUNDARY_RULE,
        "team_mode_rule": team_mode.TEAM_MODE_RULE,
        "assign_config": asdict(assign_cfg),
        "git_commit": _git_commit(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    # Cross-segment ReID gallery: reload prior state on resume (segment records
    # store no embeddings, so an empty restart silently degrades later segments).
    gallery_path = out_dir / "gallery.npz"
    gallery: dict[int, np.ndarray] = {} if args.overwrite else _load_gallery(gallery_path)
    existing_segs = sorted(seg_dir.glob("seg_*.json"))
    if existing_segs and not args.overwrite:
        if not gallery:
            print(
                f"[game] WARNING: resuming {len(existing_segs)} segment(s) but no gallery.npz — "
                "earlier-game ReID memory is lost (re-run with --overwrite for a clean gallery)",
                flush=True,
            )
        for existing in existing_segs:
            old = json.loads(existing.read_text(encoding="utf-8")).get("provenance", {})
            if old.get("person_detector") != provenance["person_detector"]:
                raise RuntimeError("detector changed; rerun game_pipeline with --overwrite")
        _warn_provenance_mismatch(existing_segs[0], provenance)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {args.video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 60.0

    t_start = time.time()
    done = 0
    processed = 0
    previous_detection_cache = None
    team_tally: Counter = Counter()  # number-vs-colour votes of the game so far (identity.team_mode)
    use_fast_id = fast_identity_enabled()
    cached_video_info = None
    cached_video_ref = None
    prev_thumbs: dict[int, np.ndarray] = {}
    cap_pos = [-1]
    vp_native: tuple[int, int, int, int] | None = None
    vp_resolved = False
    from deephockeyvision.detection.shared_cache import (
        detect_viewport_native_for_video,
        viewport_person_detect_enabled,
    )
    if viewport_person_detect_enabled():
        vp_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vp_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        vp_native = detect_viewport_native_for_video(args.video, width=vp_w, height=vp_h)
        vp_resolved = True
        if vp_native is not None:
            print(f"[game] Stage-1 person viewport crop: {vp_native} (native {vp_w}x{vp_h})", flush=True)
    if use_fast_id:
        from deephockeyvision.detection.shared_cache import video_reference

        cached_video_info = {
            "source_fps": fps,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        }
        cached_video_ref = video_reference(args.video)
    reuse = None
    if args.reuse_detections_from and use_fast_id and args.yolo_model == DEFAULT_YOLO_MODEL:
        from deephockeyvision.detection.reuse import PersonIndex, can_seed_primary_boxes, source_for
        source = source_for(args.reuse_detections_from, out_dir, args.game_id, Path(args.video))
        if not can_seed_primary_boxes():
            print("[reuse] Low-confidence boxes required, using the standard person detector", flush=True)
        elif source is not None and source.resolve() != out_dir.resolve():
            reuse = PersonIndex.load(source, args.game_id, Path(args.video), args.yolo_model,
                                     cached_video_info, cached_video_ref)
            from deephockeyvision.rink.provenance import stamp
            receipt = stamp(reuse.receipt())
            reuse_digest = receipt["fingerprint"]
            write_json(out_dir / f"reused_person_sources_{reuse_digest}.json", receipt)
        elif source is None:
            print("[reuse] No matching pinned recording for person detections", flush=True)
    try:
        for segment in segments:
            seg_path = seg_dir / f"seg_{segment.index:04d}.json"
            if seg_path.exists() and not args.overwrite:
                team_tally += Counter((read_json(seg_path).get("team_mode") or {}).get("votes") or {})
                from deephockeyvision.detection.shared_cache import read_cache
                previous_detection_cache = read_cache(
                    out_dir / "detections" / f"{args.game_id}_seg{segment.index:04d}.json", args.video, args.yolo_model)
                recorded = read_json(seg_path).get("provenance", {}).get("detections_fingerprint")
                if recorded != previous_detection_cache["fingerprint"]:
                    raise RuntimeError("shared detections changed; rerun game_pipeline with --overwrite")
                done += 1
                continue
            from deephockeyvision.detection.shared_cache import ensure_cache, rows_for
            from deephockeyvision.rink.game_batch import SEGMENT_MARGIN_SEC
            detector_start = max(0, int(segment.video_start_sec * fps))
            id_indices = list(range(detector_start, int(segment.video_end_sec * fps) + 1,
                                    max(1, round(fps / TARGET_FPS))))
            camera_window = [max(0., segment.video_start_sec - SEGMENT_MARGIN_SEC),
                             segment.video_end_sec + SEGMENT_MARGIN_SEC]
            camera_start = max(0, int(camera_window[0] * fps))
            camera_indices = list(range(camera_start, int(camera_window[1] * fps) + 1, args.camera_stride))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if frame_count > 0:
                id_indices = [i for i in id_indices if i < frame_count]
                camera_indices = [i for i in camera_indices if i < frame_count]
            seg_thumbs: dict[int, np.ndarray] | None = None
            thumb_hook = None
            if use_fast_id:
                union_set = set(id_indices) | set(camera_indices)
                seg_thumbs = {fi: prev_thumbs[fi] for fi in union_set if fi in prev_thumbs}

                def _capture_thumb(fi: int, frame: np.ndarray, _dst=seg_thumbs) -> None:
                    _dst[fi] = _frame_thumb(frame)

                thumb_hook = _capture_thumb
            cache_started = time.perf_counter()
            seed = previous_detection_cache
            if reuse is not None:
                seed = reuse.seed(id_indices + camera_indices, info=cached_video_info,
                                  ref=cached_video_ref, model=args.yolo_model, previous=seed)
            cache = ensure_cache(
                out_dir / "detections" / f"{args.game_id}_seg{segment.index:04d}.json",
                args.video,
                args.yolo_model,
                id_indices + camera_indices,
                device=args.device,
                model_cache_dir=cache_dir,
                detector=yolo,
                previous_cache=seed,
                cap=cap if use_fast_id else None,
                cap_pos=cap_pos if use_fast_id else None,
                info=cached_video_info,
                video_ref=cached_video_ref,
                on_frame=thumb_hook,
                viewport_native=vp_native,
                viewport_resolved=vp_resolved,
            )
            cache_wall = time.perf_counter() - cache_started
            previous_detection_cache = cache
            shared_rows = {r["frame_index"]: r for r in rows_for(cache, id_indices)}
            record, timings = process_segment(
                segment,
                cap,
                fps,
                yolo=yolo,
                net=net,
                device=args.device,
                roster=roster,
                shifts=shifts,
                assign_cfg=assign_cfg,
                gallery=gallery,
                names=names,
                classifier=classifier,
                nonplayer_clf=nonplayer_clf,
                cached_rows=shared_rows,
                cached_thumbs=seg_thumbs,
                frame_height=cached_video_info["height"] if cached_video_info is not None else None,
                team_prior=team_tally,
                video_path=args.video,
            )
            if use_fast_id:
                prev_thumbs = seg_thumbs or {}
                cap_pos[0] = -1  # _collect_segment_crops moved cap position
            team_tally += Counter(record["team_mode"]["votes"])
            timings["person_cache"] = cache_wall
            record["timings_sec"]["person_cache"] = round(cache_wall, 2)
            record["person_detection_cache_stats"] = {
                "union_frames": len(cache["frames"]),
                "inferred_frames_total": cache["inferred_frames"],
                "detector_total_sec": cache["detector_seconds"],
                "decode_total_sec": cache["decode_seconds"],
            }
            if reuse is not None:
                record["person_detection_cache_stats"]["available_from_prior_layout"] = sum(
                    i in reuse.rows for i in union_set
                )
            record["provenance"] = {**provenance, "detections_fingerprint": cache["fingerprint"]}
            if reuse is not None:
                record["provenance"]["reuse_manifest_sha256"] = reuse_digest
            write_json(seg_path, record)
            _save_gallery(gallery_path, gallery)  # persist post-segment ReID state for resume
            done += 1
            processed += 1
            elapsed = time.time() - t_start
            rate = record["processed_frames"] / max(sum(timings.values()), 1e-6)
            print(
                f"[game] seg {segment.index + 1}/{len(segments)} P{segment.period} "
                f"{segment.duration_sec:.0f}s: {record['tracklets_identified']}/{record['tracklets_scored']} identified "
                f"| {rate:.0f} fr/s | elapsed {elapsed/60:.1f} min",
                flush=True,
            )
    finally:
        cap.release()

    # Aggregate over ALL segment files on disk, not just this run's — a resumed
    # or --limit-segments run must still write a whole-game summary.
    stats = _summarize_game(seg_dir, names)
    summary = {
        "game_id": args.game_id,
        "video": args.video,
        "segments": stats["segments"],
        "segments_processed_this_run": processed,
        "covered_min": stats["covered_min"],
        "elapsed_min": round((time.time() - t_start) / 60, 1),
        "stage_totals_sec": stats["stage_totals_sec"],
        "assign_config": asdict(assign_cfg),
        "provenance": provenance,
        "players_identified": stats["players_identified"],
        "dressed_players": len(roster.players),
        "player_frames": stats["player_frames"],
    }
    write_json(out_dir / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "player_frames"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
