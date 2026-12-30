"""Production puck inference + tracking over a processed full game.

The goal-clip puck CLI deliberately depends on reference timing and short video
files because it is also an evaluator. A real game has neither. This runner
uses the active-play segment contract produced by ``identity.game_pipeline``
and the complete game-locked ``camera_smoothed`` generation instead:

* decode only the 62 (or however many) advancing-clock spans;
* run the production puck checkpoint on the native full-game video;
* project top-K peaks through the current smoothed camera;
* run the production tracker independently inside each continuous play span;
* write one resumable, provenance-bound artifact per segment.

If the production smoother abstains for an entire play span, the runner writes
an explicit empty abstention artifact for that span. It never projects puck
peaks through a camera that failed the production gate.

The decode producer and GPU consumer are bounded and overlapped. A segment is
streamed in small batches, so a multi-minute play never materializes tens of
gigabytes of 1080p frames in memory.

Run::

    python -m deephockeyvision.tracking.game_puck --game 2025030315 --season-start 2025
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import queue
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.alignment.temporal.data_models import read_json, write_json
from deephockeyvision.identity import config as i_config
from deephockeyvision.puck.camera_interp import BatchCameraSource
from deephockeyvision.rink.projection import project_world_points
from deephockeyvision.rink.provenance import (
    CAMERA_SMOOTHER_CONTRACT,
    camera_output_fingerprint,
    is_valid_stamp,
)
from deephockeyvision.tracking.puck_track import (
    ICE_MARGIN_IN,
    RINK_X_IN,
    RINK_Y_IN,
    PuckCandidateObs,
    track_clip,
)
from deephockeyvision.tracking.puck_registry import (
    PRODUCTION_PUCK_CHECKPOINT,
    PRODUCTION_PUCK_SHA256,
    PRODUCTION_PUCK_VERSION,
    production_tracker_config,
)
from deephockeyvision.video.clip_reader import PREPROC_VERSION
from deephockeyvision.device import default_device


GAME_PUCK_CONTRACT = "game_puck_active_play_v002"
DEFAULT_STRIDE = 2
DEFAULT_K = 5
DEFAULT_BATCH = 8  # production/parity batch; changing it can move peak scores
DEFAULT_PREFETCH_BATCHES = 3
# Promoted 2026-12-12 (Tier A auto-promote); --no-fused-inferred / --no-fast-decode roll back.
DEFAULT_FUSED_INFERRED = True
DEFAULT_FAST_DECODE = True


def _flag_enabled(explicit: bool | None, env_name: str, default: bool) -> bool:
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(env_name)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(default)


def _open_puck_capture(video_path: Path, *, fast_decode: bool) -> cv2.VideoCapture:
    path_str = str(video_path)
    if fast_decode and hasattr(cv2, "CAP_FFMPEG") and hasattr(cv2, "CAP_PROP_N_THREADS"):
        n_threads = min(8, max(2, os.cpu_count() or 4))
        try:
            cap = cv2.VideoCapture(path_str, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, n_threads])
            if cap.isOpened():
                return cap
            cap.release()
        except Exception:  # noqa: BLE001
            pass
    cap = cv2.VideoCapture(path_str)
    if cap.isOpened() and hasattr(cv2, "CAP_PROP_N_THREADS"):
        cap.set(cv2.CAP_PROP_N_THREADS, 2.0)
    return cap


@dataclass(frozen=True)
class SegmentJob:
    clip_id: str
    camera_path: Path
    video_path: Path
    payload: dict
    window_sec: tuple[float, float]
    first_center: int
    last_center: int


@dataclass
class SegmentStats:
    decoded_frames: int = 0
    inference_frames: int = 0
    raw_peaks: int = 0
    rink_candidates: int = 0
    vetoed_off_ice: int = 0
    no_camera_frames: int = 0
    decode_s: float = 0.0
    inference_s: float = 0.0
    projection_s: float = 0.0
    tracker_s: float = 0.0


def _json_sha(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _validate_temporal_offsets(offsets) -> tuple[int, ...]:
    resolved = tuple(int(offset) for offset in offsets)
    if not resolved or tuple(sorted(set(resolved))) != resolved or 0 not in resolved:
        raise ValueError("temporal offsets must be unique, sorted, and contain 0")
    return resolved


def _inferencer_temporal_offsets(inferencer) -> tuple[int, ...]:
    n_frames = int(getattr(inferencer, "n_frames", 3))
    legacy = tuple(range(-(n_frames // 2), n_frames // 2 + 1))[:n_frames]
    offsets = _validate_temporal_offsets(
        getattr(inferencer, "temporal_offsets", legacy)
    )
    if len(offsets) != n_frames:
        raise ValueError(
            f"inferencer exposes n_frames={n_frames} but {len(offsets)} temporal offsets"
        )
    return offsets


def _center_bounds(
    payload: dict,
    stride: int,
    temporal_offsets,
) -> tuple[int, int]:
    """Native-frame centers inside the solved active-play span."""
    indices = [int(frame["frame_index"]) for frame in payload.get("frames") or []]
    if not indices:
        raise ValueError("camera payload has no frames")
    offsets = _validate_temporal_offsets(temporal_offsets)
    lo = max(min(indices), -offsets[0])
    hi = max(indices)
    first = ((lo + stride - 1) // stride) * stride
    last = (hi // stride) * stride
    if last < first:
        raise ValueError(f"no stride-{stride} inference centers in camera span {lo}..{hi}")
    return first, last


def _validate_smoothed_camera_cohort(payloads: dict[str, dict]) -> None:
    expected = sorted(payloads)
    if not expected:
        raise ValueError("no camera payloads")
    for clip_id, payload in payloads.items():
        stamp = (payload.get("camera_smooth") or {}).get("provenance")
        if not is_valid_stamp(stamp):
            raise ValueError(f"{clip_id}: missing/invalid camera smoother provenance")
        if stamp.get("contract") != CAMERA_SMOOTHER_CONTRACT:
            raise ValueError(f"{clip_id}: non-production camera smoother contract")
        if stamp.get("game_lock") is not True:
            raise ValueError(f"{clip_id}: camera was not smoothed with a game lock")
        if sorted(stamp.get("game_lock_members") or []) != expected:
            raise ValueError(f"{clip_id}: incomplete/mismatched game-lock membership")
        if not camera_output_fingerprint(payload):
            raise ValueError(f"{clip_id}: camera output has no valid fingerprint")


def _player_lookup(payload: dict):
    by_frame: dict[int, list[tuple[float, float]]] = {}
    for frame in payload.get("frames") or []:
        points = [
            (float(player["x_in"]), float(player["y_in"]))
            for player in frame.get("players") or []
            if player.get("on_rink")
            and player.get("x_in") is not None
            and player.get("y_in") is not None
        ]
        if points:
            by_frame[int(frame["frame_index"])] = points
    indices = np.asarray(sorted(by_frame), dtype=int)
    tolerance = int(payload.get("stride") or 1)

    def nearest(frame_index: int, x_in: float, y_in: float) -> float | None:
        if not len(indices):
            return None
        pos = int(np.searchsorted(indices, frame_index))
        choices = [int(indices[i]) for i in (pos - 1, pos) if 0 <= i < len(indices)]
        if not choices:
            return None
        fi = min(choices, key=lambda value: abs(value - frame_index))
        if abs(fi - frame_index) > tolerance:
            return None
        return float(min(math.hypot(x_in - x, y_in - y) for x, y in by_frame[fi]))

    return nearest


def _queue_put(out: queue.Queue, value, stop: threading.Event) -> bool:
    while not stop.is_set():
        try:
            out.put(value, timeout=0.25)
            return True
        except queue.Full:
            continue
    return False


def _to_solve_size(
    frame: np.ndarray,
    solve_size: tuple[int, int] | None,
    *,
    viewport_960: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """The frame at the camera stage's solve size (with optional bordered viewport crop).

    Full-game sources are commonly 1920x1080 while the camera stage solves —
    and PuckNet was trained — at 1280x720. Feeding the native frame shows the
    detector a puck 1.5x the size it learned and writes peak pixels that
    disagree with the payload's ``frame_size``. When ``viewport_960`` is set on
    a bordered recording, crops to the active broadcast rectangle in native
    pixels before resizing so the puck stays at native 720p pixel scale.
    """
    if viewport_960 is not None:
        from deephockeyvision.tracking.viewport_crop import (
            AGREE_H,
            AGREE_W,
            crop_and_resize_to_frame,
            scale_viewport,
        )

        dst_w = int(solve_size[0]) if solve_size is not None else int(frame.shape[1])
        dst_h = int(solve_size[1]) if solve_size is not None else int(frame.shape[0])
        vp_src = scale_viewport(viewport_960, AGREE_W, AGREE_H, frame.shape[1], frame.shape[0])
        return crop_and_resize_to_frame(
            frame, vp_src, dst_w, dst_h, interpolation=cv2.INTER_AREA
        )
    if solve_size is None:
        return frame
    width, height = int(solve_size[0]), int(solve_size[1])
    if frame.shape[1] == width and frame.shape[0] == height:
        return frame
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def _decode_producer(
    job: SegmentJob,
    *,
    temporal_offsets,
    stride: int,
    batch: int,
    out: queue.Queue,
    stop: threading.Event,
    solve_size: tuple[int, int] | None = None,
    shared_cap: cv2.VideoCapture | None = None,
    fast_decode: bool = False,
    viewport_960: tuple[int, int, int, int] | None = None,
) -> None:
    """Seek once, decode sequentially, and emit bounded uint8 stack batches
    (frames at ``solve_size`` when the source is larger)."""
    started = time.perf_counter()
    decoded = 0
    own_cap = shared_cap is None
    cap = shared_cap if shared_cap is not None else _open_puck_capture(job.video_path, fast_decode=fast_decode)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"could not open {job.video_path}")
        offsets = _validate_temporal_offsets(temporal_offsets)
        n_frames = len(offsets)
        decode_lo = max(job.first_center + offsets[0], 0)
        decode_hi = job.last_center + offsets[-1]
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(decode_lo))

        if fast_decode and solve_size is not None:
            # Overlap CPU 1080p->720p INTER_AREA resize + batch assembly on a
            # bounded worker thread so the FFmpeg decode thread only reads frames.
            raw_q: queue.Queue = queue.Queue(maxsize=16)

            def _assembler() -> None:
                frames: dict[int, np.ndarray] = {}
                batch_array: np.ndarray | None = None
                batch_centers: list[int] = []
                try:
                    while True:
                        item = raw_q.get()
                        if item is None:
                            break
                        actual, raw_frame = item
                        frame = _to_solve_size(raw_frame, solve_size, viewport_960=viewport_960)
                        frames[actual] = frame
                        center = actual - offsets[-1]
                        wanted = (
                            job.first_center <= center <= job.last_center
                            and (center - job.first_center) % stride == 0
                        )
                        source_indices = tuple(center + offset for offset in offsets)
                        if wanted and all(index in frames for index in source_indices):
                            if batch_array is None:
                                height, width = frame.shape[:2]
                                batch_array = np.empty(
                                    (batch, n_frames, height, width, 3), dtype=np.uint8
                                )
                            row = len(batch_centers)
                            for i, source_index in enumerate(source_indices):
                                np.copyto(batch_array[row, i], frames[source_index])
                            batch_centers.append(center)
                            if len(batch_centers) == batch:
                                if not _queue_put(out, ("batch", batch_centers, batch_array), stop):
                                    return
                                batch_array = None
                                batch_centers = []
                        oldest_future_source = actual - (offsets[-1] - offsets[0]) + 1
                        for index in tuple(frames):
                            if index < oldest_future_source:
                                del frames[index]
                    if batch_centers and batch_array is not None and not stop.is_set():
                        _queue_put(out, ("batch", batch_centers, batch_array[: len(batch_centers)]), stop)
                except BaseException as exc:  # noqa: BLE001
                    _queue_put(out, ("error", f"{type(exc).__name__}: {exc}"), stop)
                    stop.set()

            asm_thread = threading.Thread(
                target=_assembler, name=f"puck-resize-{job.clip_id}", daemon=True
            )
            asm_thread.start()
            try:
                expected = decode_lo
                while expected <= decode_hi and not stop.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError(f"video ended at frame {expected}, need through {decode_hi}")
                    actual = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES))) - 1
                    if actual != expected:
                        raise RuntimeError(f"decoder frame mismatch: expected {expected}, got {actual}")
                    decoded += 1
                    if not _queue_put(raw_q, (actual, frame), stop):
                        break
                    expected += 1
            finally:
                while not stop.is_set():
                    try:
                        raw_q.put(None, timeout=0.25)
                        break
                    except queue.Full:
                        continue
                else:
                    try:
                        raw_q.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        raw_q.put_nowait(None)
                    except queue.Full:
                        pass
                asm_thread.join(timeout=10.0)
            if not stop.is_set():
                _queue_put(
                    out,
                    ("done", {"decoded_frames": decoded, "decode_s": time.perf_counter() - started}),
                    stop,
                )
            return

        frames: dict[int, np.ndarray] = {}
        batch_array: np.ndarray | None = None
        batch_centers: list[int] = []
        expected = decode_lo
        while expected <= decode_hi and not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"video ended at frame {expected}, need through {decode_hi}")
            actual = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES))) - 1
            # OpenCV normally seeks exactly after decoding forward from the
            # preceding keyframe. Fail closed if a backend reports another
            # lattice instead of silently assigning the wrong video time.
            if actual != expected:
                raise RuntimeError(f"decoder frame mismatch: expected {expected}, got {actual}")
            decoded += 1
            frame = _to_solve_size(frame, solve_size, viewport_960=viewport_960)
            frames[actual] = frame
            center = actual - offsets[-1]
            wanted = (
                job.first_center <= center <= job.last_center
                and (center - job.first_center) % stride == 0
            )
            source_indices = tuple(center + offset for offset in offsets)
            if wanted and all(index in frames for index in source_indices):
                if batch_array is None:
                    height, width = frame.shape[:2]
                    batch_array = np.empty(
                        (batch, n_frames, height, width, 3), dtype=np.uint8
                    )
                row = len(batch_centers)
                for i, source_index in enumerate(source_indices):
                    np.copyto(batch_array[row, i], frames[source_index])
                batch_centers.append(center)
                if len(batch_centers) == batch:
                    if not _queue_put(out, ("batch", batch_centers, batch_array), stop):
                        return
                    batch_array = None
                    batch_centers = []
            # Keep exactly the history that a later sparse stack can still use.
            oldest_future_source = actual - (offsets[-1] - offsets[0]) + 1
            for index in tuple(frames):
                if index < oldest_future_source:
                    del frames[index]
            expected += 1
        if batch_centers and batch_array is not None:
            _queue_put(out, ("batch", batch_centers, batch_array[: len(batch_centers)]), stop)
        _queue_put(
            out,
            ("done", {"decoded_frames": decoded, "decode_s": time.perf_counter() - started}),
            stop,
        )
    except BaseException as exc:  # propagate decoder failures to the GPU consumer
        _queue_put(out, ("error", f"{type(exc).__name__}: {exc}"), stop)
    finally:
        if own_cap:
            cap.release()


def _process_peaks(
    centers: list[int],
    peaks_batch: list[list[dict]],
    *,
    source_fps: float,
    width: int,
    height: int,
    cameras: BatchCameraSource,
    nearest_player,
    candidates_per_frame: list[tuple[int, float, list[PuckCandidateObs]]],
    detector_frames: list[dict],
    stats: SegmentStats,
    viewport_960: tuple[int, int, int, int] | None = None,
) -> None:
    started = time.perf_counter()
    vp_solve = None
    if viewport_960 is not None:
        from deephockeyvision.tracking.viewport_crop import (
            AGREE_H,
            AGREE_W,
            scale_viewport,
            unmap_uv_from_viewport,
        )

        vp_solve = scale_viewport(viewport_960, AGREE_W, AGREE_H, width, height)
    for frame_index, raw_peaks in zip(centers, peaks_batch):
        if vp_solve is not None and raw_peaks:
            peaks = []
            for peak in raw_peaks:
                u_full, v_full = unmap_uv_from_viewport(
                    float(peak["u"]), float(peak["v"]), vp_solve, width, height
                )
                peaks.append({**peak, "u": u_full, "v": v_full})
        else:
            peaks = raw_peaks
        t_sec = frame_index / source_fps
        ctx = cameras.camera_at_frame(frame_index, width, height)
        candidates: list[PuckCandidateObs] = []
        rink_records: list[dict] = []
        if ctx is None:
            stats.no_camera_frames += 1
        elif peaks:
            uv = np.asarray([[float(peak["u"]), float(peak["v"])] for peak in peaks])
            xy_all = project_world_points(ctx.h_image_to_rink, uv)
            for peak, xy in zip(peaks, xy_all):
                x_in, y_in = float(xy[0]), float(xy[1])
                if not (
                    -ICE_MARGIN_IN <= x_in <= RINK_X_IN + ICE_MARGIN_IN
                    and -ICE_MARGIN_IN <= y_in <= RINK_Y_IN + ICE_MARGIN_IN
                ):
                    stats.vetoed_off_ice += 1
                    continue
                score = float(peak["score"])
                u, v = float(peak["u"]), float(peak["v"])
                candidates.append(
                    PuckCandidateObs(
                        frame_index,
                        t_sec,
                        x_in,
                        y_in,
                        score,
                        u=u,
                        v=v,
                        nearest_player_in=nearest_player(frame_index, x_in, y_in),
                    )
                )
                rink_records.append(
                    {
                        "u": round(u, 2),
                        "v": round(v, 2),
                        "x": round(x_in, 1),
                        "y": round(y_in, 1),
                        "score": round(score, 4),
                    }
                )
        candidates_per_frame.append((frame_index, t_sec, candidates))
        detector_frames.append(
            {
                "fi": frame_index,
                "t": round(t_sec, 4),
                "peaks": [
                    {
                        "u": round(float(peak["u"]), 2),
                        "v": round(float(peak["v"]), 2),
                        "score": round(float(peak["score"]), 4),
                    }
                    for peak in peaks
                ],
                "rink_candidates": rink_records,
            }
        )
        stats.inference_frames += 1
        stats.raw_peaks += len(peaks)
        stats.rink_candidates += len(candidates)
    stats.projection_s += time.perf_counter() - started


def _finalize_segment_outputs(
    job: SegmentJob,
    *,
    candidates_per_frame: list[tuple[int, float, list[PuckCandidateObs]]],
    detector_frames: list[dict],
    cameras: BatchCameraSource,
    stats: SegmentStats,
    checkpoint: Path,
    checkpoint_sha256: str,
    puck_version: str,
    stride: int,
    k: int,
    track_cfg,
    track_k: int | None,
    candidates_dir: Path | None,
    source_fps: float,
    solve_width: int,
    solve_height: int,
    temporal_offsets: tuple[int, ...],
) -> tuple[dict, SegmentStats]:
    # K-split (mirrors puck_track --k/--track-k): extraction may run
    # wider than the tracker consumes so candidate caches carry the full
    # width. NOTE extraction is not prefix-invariant (top-k peaks, THEN ice
    # veto), so first-track_k at wide k can differ from a narrow-k run on
    # frames whose top peaks include off-ice detections.
    if candidates_dir is not None:
        from deephockeyvision.tracking.puck_track import candidate_cache_payload

        candidates_dir.mkdir(parents=True, exist_ok=True)
        cache = candidate_cache_payload(
            job.clip_id, candidates_per_frame,
            checkpoint=str(checkpoint), stride=stride, k=k,
            meta={"track_k": track_k if track_k is not None else k,
                  "window_mode": "active_play_segment",
                  "window_sec": [round(job.window_sec[0], 4),
                                 round(job.window_sec[1], 4)],
                  "native_frame_span": [job.first_center, job.last_center]})
        write_json(candidates_dir / f"{job.clip_id}.json", cache)
    track_input = (candidates_per_frame if track_k is None else
                   [(fi, t, list(cands)[:track_k])
                    for fi, t, cands in candidates_per_frame])
    tracker_started = time.perf_counter()
    result = track_clip(track_input, track_cfg, blocked_frame_indices=[
        fi for fi, _t, _c in track_input if cameras.validity.blocked_at_frame(fi)])
    stats.tracker_s = time.perf_counter() - tracker_started

    by_segment: dict[int, list] = {}
    for frame in result.frames:
        if frame.segment_id is not None:
            by_segment.setdefault(int(frame.segment_id), []).append(frame)
    payload = {
        "clip_id": job.clip_id,
        "game_segment": int(job.clip_id.rsplit("seg", 1)[1]),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "puck_version": puck_version,
        "tracker_preset": "production",
        "track_config": asdict(track_cfg),
        "window_mode": "active_play_segment",
        "window_sec": [round(job.window_sec[0], 4), round(job.window_sec[1], 4)],
        "native_frame_span": [job.first_center, job.last_center],
        "source_fps": source_fps,
        "frame_size": [solve_width, solve_height],
        "camera_fingerprint": camera_output_fingerprint(job.payload),
        "temporal_offsets": list(temporal_offsets),
        "n_segments": result.n_segments,
        "segments": [
            {
                "id": segment_id,
                "t0": round(min(frame.t_sec for frame in frames), 4),
                "t1": round(max(frame.t_sec for frame in frames), 4),
                "n_tracked": sum(frame.state == "tracked" for frame in frames),
            }
            for segment_id, frames in sorted(by_segment.items())
        ],
        "frames": [
            {
                "fi": frame.frame_index,
                "t": round(frame.t_sec, 4),
                "x": round(frame.x_in, 1),
                "y": round(frame.y_in, 1),
                "vx": round(frame.vx_in_s, 1),
                "vy": round(frame.vy_in_s, 1),
                "sigma": round(frame.sigma_in, 1),
                "state": frame.state,
                "score": None if frame.score is None else round(frame.score, 3),
                "seg": frame.segment_id,
            }
            for frame in result.frames
        ],
        "detector_frames": detector_frames,
        "stats": {
            **asdict(stats),
            "tracked_frames": sum(frame.state == "tracked" for frame in result.frames),
            "coasted_frames": sum(frame.state == "coasted" for frame in result.frames),
            "emitted_frames": len(result.frames),
            "emitted_coverage_pct": round(
                100.0 * len(result.frames) / max(stats.inference_frames, 1), 2
            ),
        },
    }
    return payload, stats


def _parallel_chunk_decode_worker(
    job: SegmentJob,
    *,
    chunk_centers: list[int],
    offsets: tuple[int, ...],
    batch: int,
    out: queue.Queue,
    stop: threading.Event,
    solve_size: tuple[int, int] | None = None,
    shared_cap: cv2.VideoCapture | None = None,
    viewport_960: tuple[int, int, int, int] | None = None,
) -> None:
    """Decode only frames needed for ``chunk_centers`` (skipping ``no_camera`` spans)
    and emit bounded uint8 stack batches into ``out``."""
    started = time.perf_counter()
    decoded = 0
    if not chunk_centers:
        _queue_put(out, ("worker_done", {"decoded_frames": 0, "decode_s": 0.0}), stop)
        return
    own_cap = shared_cap is None
    cap = shared_cap if shared_cap is not None else _open_puck_capture(job.video_path, fast_decode=True)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"could not open {job.video_path}")
        n_frames = len(offsets)
        needed_sorted = sorted({c + off for c in chunk_centers for off in offsets})
        needed_set = set(needed_sorted)
        center_set = set(chunk_centers)
        max_off = offsets[-1]
        min_off = offsets[0]
        span_off = max_off - min_off

        frames: dict[int, np.ndarray] = {}
        batch_array: np.ndarray | None = None
        batch_centers: list[int] = []

        cap.set(cv2.CAP_PROP_POS_FRAMES, float(needed_sorted[0]))
        expected = needed_sorted[0]
        last_needed = needed_sorted[-1]
        need_idx = 0
        n_need = len(needed_sorted)

        while expected <= last_needed and not stop.is_set():
            while need_idx < n_need and needed_sorted[need_idx] < expected:
                need_idx += 1
            if need_idx >= n_need:
                break
            next_need = needed_sorted[need_idx]
            gap = next_need - expected
            if gap > 180:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(next_need))
                expected = next_need
                frames.clear()
                gap = 0
            if gap > 0:
                # Skip unneeded frames cheaply with cap.grab() (no YUV->BGR or resize).
                for _ in range(gap):
                    if stop.is_set():
                        return
                    if not cap.grab():
                        raise RuntimeError(f"video ended at frame {expected}, need through {last_needed}")
                    expected += 1
                continue
            ok, raw_frame = cap.read()
            if not ok:
                raise RuntimeError(f"video ended at frame {expected}, need through {last_needed}")
            actual = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES))) - 1
            if actual != expected:
                raise RuntimeError(f"decoder frame mismatch: expected {expected}, got {actual}")
            decoded += 1
            frame = _to_solve_size(raw_frame, solve_size, viewport_960=viewport_960)
            frames[actual] = frame
            center = actual - max_off
            if center in center_set:
                source_indices = tuple(center + off for off in offsets)
                if all(idx in frames for idx in source_indices):
                    if batch_array is None:
                        height, width = frame.shape[:2]
                        batch_array = np.empty(
                            (batch, n_frames, height, width, 3), dtype=np.uint8
                        )
                    row = len(batch_centers)
                    for i, source_index in enumerate(source_indices):
                        np.copyto(batch_array[row, i], frames[source_index])
                    batch_centers.append(center)
                    if len(batch_centers) == batch:
                        if not _queue_put(out, ("batch", batch_centers, batch_array), stop):
                            return
                        batch_array = None
                        batch_centers = []
            oldest_future_source = actual - span_off + 1
            if len(frames) > span_off + 2:
                for idx in tuple(frames):
                    if idx < oldest_future_source:
                        del frames[idx]
            expected += 1

        if batch_centers and batch_array is not None and not stop.is_set():
            _queue_put(out, ("batch", batch_centers, batch_array[: len(batch_centers)]), stop)
        if not stop.is_set():
            _queue_put(
                out,
                ("worker_done", {"decoded_frames": decoded, "decode_s": time.perf_counter() - started}),
                stop,
            )
    except BaseException as exc:  # noqa: BLE001
        _queue_put(out, ("error", f"{type(exc).__name__}: {exc}"), stop)
        stop.set()
    finally:
        if own_cap:
            cap.release()


def _run_segment_gpu(
    job: SegmentJob,
    inferencer,
    *,
    checkpoint: Path,
    checkpoint_sha256: str,
    puck_version: str,
    stride: int,
    k: int,
    batch: int,
    prefetch_batches: int,
    track_cfg,
    shared_cap: cv2.VideoCapture | None = None,
    ring_cache: dict | None = None,
    fast_decode: bool = False,
    viewport_960: tuple[int, int, int, int] | None = None,
    fast_puck: bool = False,
    reuse=None,
):
    """Run decode + GPU inference + peak projection for one segment.

    Returns ``(abstained_payload_or_None, finalizer_state_or_None, stats)``.
    """
    temporal_offsets = _inferencer_temporal_offsets(inferencer)
    cameras = BatchCameraSource(job.payload)
    stats = SegmentStats()
    if not cameras.n_frames:
        eligible_frames = (job.last_center - job.first_center) // stride + 1
        stats.no_camera_frames = eligible_frames
        source_fps = float(job.payload.get("source_fps") or 59.94)
        frame_size = job.payload.get("frame_size") or [1920, 1080]
        return {
            "clip_id": job.clip_id,
            "game_segment": int(job.clip_id.rsplit("seg", 1)[1]),
            "status": "abstained",
            "abstain_reason": "no_trusted_smoothed_cameras",
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha256,
            "puck_version": puck_version,
            "tracker_preset": "production",
            "track_config": asdict(track_cfg),
            "window_mode": "active_play_segment",
            "window_sec": [round(job.window_sec[0], 4), round(job.window_sec[1], 4)],
            "native_frame_span": [job.first_center, job.last_center],
            "source_fps": source_fps,
            "frame_size": [int(frame_size[0]), int(frame_size[1])],
            "camera_fingerprint": camera_output_fingerprint(job.payload),
            "temporal_offsets": list(temporal_offsets),
            "n_segments": 0,
            "segments": [],
            "frames": [],
            "detector_frames": [],
            "stats": {
                **asdict(stats),
                "eligible_inference_frames": eligible_frames,
                "tracked_frames": 0,
                "coasted_frames": 0,
                "emitted_frames": 0,
                "emitted_coverage_pct": 0.0,
            },
        }, None, stats

    import torch

    nearest_player = _player_lookup(job.payload)
    source_fps = float(job.payload.get("source_fps") or 59.94)
    frame_size = job.payload.get("frame_size") or [1920, 1080]
    solve_width, solve_height = int(frame_size[0]), int(frame_size[1])
    candidates_per_frame: list[tuple[int, float, list[PuckCandidateObs]]] = []
    detector_frames: list[dict] = []
    stop = threading.Event()
    solve_size_arg = (solve_width, solve_height) if job.payload.get("frame_size") else None

    if fast_puck:
        all_centers = list(range(job.first_center, job.last_center + 1, stride))
        valid_centers: list[int] = []
        nocam_centers: list[int] = []
        for c in all_centers:
            if cameras.camera_at_frame(c, solve_width, solve_height) is not None:
                valid_centers.append(c)
            else:
                nocam_centers.append(c)

        if reuse is not None and viewport_960 is None:
            # Only submit holes to the existing exact-index decoder. Both paths
            # must project against today's camera and nearest-player lookup.
            hits = [c for c in valid_centers if c in reuse.rows]
            valid_centers = [c for c in valid_centers if c not in reuse.rows]
            for c in hits:
                _process_peaks(
                    [c], [reuse.peaks(c)], source_fps=source_fps, width=solve_width,
                    height=solve_height, cameras=cameras, nearest_player=nearest_player,
                    candidates_per_frame=candidates_per_frame,
                    detector_frames=detector_frames, stats=stats,
                )
        if not valid_centers:
            for c in nocam_centers:
                t_sec = c / source_fps
                candidates_per_frame.append((c, t_sec, []))
                detector_frames.append(
                    {"fi": c, "t": round(t_sec, 4), "peaks": [], "rink_candidates": []}
                )
                stats.no_camera_frames += 1
                stats.inference_frames += 1
            candidates_per_frame.sort(key=lambda row: row[0])
            detector_frames.sort(key=lambda row: row["fi"])
            state = {
                "candidates_per_frame": candidates_per_frame,
                "detector_frames": detector_frames,
                "cameras": cameras,
                "source_fps": source_fps,
                "solve_width": solve_width,
                "solve_height": solve_height,
                "temporal_offsets": temporal_offsets,
            }
            return None, state, stats

        n_workers = 1
        if len(valid_centers) >= 400:
            n_workers = min(4, max(1, len(valid_centers) // 256))
        if n_workers > 1:
            # Partition valid_centers at exact multiples of `batch` so every non-final GPU batch
            # keeps full size `batch` and identical intra-batch composition.
            raw_chunk = (len(valid_centers) + n_workers - 1) // n_workers
            aligned_chunk = max(batch, ((raw_chunk + batch - 1) // batch) * batch)
            chunks = [
                valid_centers[i : i + aligned_chunk]
                for i in range(0, len(valid_centers), aligned_chunk)
            ]
            n_workers = len(chunks)
        else:
            chunks = [valid_centers]

        messages: queue.Queue = queue.Queue(maxsize=max(prefetch_batches, n_workers * 2))
        producers = [
            threading.Thread(
                target=_parallel_chunk_decode_worker,
                kwargs={
                    "job": job,
                    "chunk_centers": chunk,
                    "offsets": temporal_offsets,
                    "batch": batch,
                    "out": messages,
                    "stop": stop,
                    "solve_size": solve_size_arg,
                    "shared_cap": (shared_cap if n_workers == 1 else None),
                    "viewport_960": viewport_960,
                },
                name=f"puck-decode-{job.clip_id}-w{w_idx}",
                daemon=True,
            )
            for w_idx, chunk in enumerate(chunks)
        ]
        for th in producers:
            th.start()
        expected_workers = len(producers)
    else:
        nocam_centers = []
        messages = queue.Queue(maxsize=max(1, prefetch_batches))
        producers = [
            threading.Thread(
                target=_decode_producer,
                kwargs={
                    "job": job,
                    "temporal_offsets": temporal_offsets,
                    "stride": stride,
                    "batch": batch,
                    "out": messages,
                    "stop": stop,
                    # only when the camera payload states its solve size
                    "solve_size": solve_size_arg,
                    "shared_cap": shared_cap,
                    "fast_decode": fast_decode,
                    "viewport_960": viewport_960,
                },
                name=f"puck-decode-{job.clip_id}",
                daemon=True,
            )
        ]
        producers[0].start()
        expected_workers = 1

    ring = None
    pending = None
    inference_started = time.perf_counter()
    workers_done = 0
    max_worker_decode_s = 0.0
    try:
        while True:
            kind, *parts = messages.get()
            if kind == "error":
                raise RuntimeError(parts[0])
            if kind == "done":
                stats.decoded_frames = int(parts[0]["decoded_frames"])
                stats.decode_s = float(parts[0]["decode_s"])
                break
            if kind == "worker_done":
                stats.decoded_frames += int(parts[0]["decoded_frames"])
                max_worker_decode_s = max(max_worker_decode_s, float(parts[0]["decode_s"]))
                workers_done += 1
                if workers_done >= expected_workers:
                    stats.decode_s = max_worker_decode_s
                    break
                continue
            centers, array = parts
            height, width = int(array.shape[2]), int(array.shape[3])
            if ring is None and inferencer.device == "cuda" and torch.cuda.is_available():
                ring_key = (batch, inferencer.n_frames, height, width, inferencer.device)
                if ring_cache is not None and ring_key in ring_cache:
                    ring = ring_cache[ring_key]
                else:
                    from deephockeyvision.puck.infer import PinnedStackRing

                    ring = PinnedStackRing(
                        batch,
                        inferencer.n_frames,
                        height,
                        width,
                        device=inferencer.device,
                    )
                    if ring_cache is not None:
                        ring_cache[ring_key] = ring
            if ring is None:
                peaks_handle = inferencer.infer_uint8(
                    torch.from_numpy(array), height=height, width=width, k=k
                )
                _process_peaks(
                    centers,
                    peaks_handle,
                    source_fps=source_fps,
                    width=width,
                    height=height,
                    cameras=cameras,
                    nearest_player=nearest_player,
                    candidates_per_frame=candidates_per_frame,
                    detector_frames=detector_frames,
                    stats=stats,
                    viewport_960=viewport_960,
                )
                continue

            slot, _buffer = ring.acquire()
            np.copyto(ring.buffer_numpy(slot)[: len(centers)], array)
            handle = inferencer.submit_peaks(
                inferencer.forward_uint8(ring.upload(slot, len(centers))), k=k
            )
            if pending is not None:
                old_centers, old_handle, old_width, old_height = pending
                peaks = inferencer.collect_peaks(
                    old_handle, height=old_height, width=old_width
                )
                _process_peaks(
                    old_centers,
                    peaks,
                    source_fps=source_fps,
                    width=old_width,
                    height=old_height,
                    cameras=cameras,
                    nearest_player=nearest_player,
                    candidates_per_frame=candidates_per_frame,
                    detector_frames=detector_frames,
                    stats=stats,
                    viewport_960=viewport_960,
                )
            pending = (centers, handle, width, height)

        if pending is not None:
            centers, handle, width, height = pending
            peaks = inferencer.collect_peaks(handle, height=height, width=width)
            _process_peaks(
                centers,
                peaks,
                source_fps=source_fps,
                width=width,
                height=height,
                cameras=cameras,
                nearest_player=nearest_player,
                candidates_per_frame=candidates_per_frame,
                detector_frames=detector_frames,
                stats=stats,
                viewport_960=viewport_960,
            )
    finally:
        stop.set()
        for th in producers:
            th.join(timeout=5.0)
    if fast_puck:
        if nocam_centers:
            for c in nocam_centers:
                t_sec = c / source_fps
                candidates_per_frame.append((c, t_sec, []))
                detector_frames.append(
                    {"fi": c, "t": round(t_sec, 4), "peaks": [], "rink_candidates": []}
                )
                stats.no_camera_frames += 1
                stats.inference_frames += 1
        candidates_per_frame.sort(key=lambda row: row[0])
        detector_frames.sort(key=lambda row: row["fi"])
    stats.inference_s = time.perf_counter() - inference_started

    if len(candidates_per_frame) != ((job.last_center - job.first_center) // stride + 1):
        raise RuntimeError(
            f"{job.clip_id}: emitted {len(candidates_per_frame)} inference frames, "
            f"expected {(job.last_center - job.first_center) // stride + 1}"
        )
    state = {
        "candidates_per_frame": candidates_per_frame,
        "detector_frames": detector_frames,
        "cameras": cameras,
        "source_fps": source_fps,
        "solve_width": solve_width,
        "solve_height": solve_height,
        "temporal_offsets": temporal_offsets,
    }
    return None, state, stats


def _run_segment(
    job: SegmentJob,
    inferencer,
    *,
    checkpoint: Path,
    checkpoint_sha256: str,
    puck_version: str,
    stride: int,
    k: int,
    batch: int,
    prefetch_batches: int,
    track_cfg,
    track_k: int | None = None,
    candidates_dir: Path | None = None,
    shared_cap: cv2.VideoCapture | None = None,
    ring_cache: dict | None = None,
    fast_decode: bool = False,
) -> tuple[dict, SegmentStats]:
    abstained, state, stats = _run_segment_gpu(
        job,
        inferencer,
        checkpoint=checkpoint,
        checkpoint_sha256=checkpoint_sha256,
        puck_version=puck_version,
        stride=stride,
        k=k,
        batch=batch,
        prefetch_batches=prefetch_batches,
        track_cfg=track_cfg,
        shared_cap=shared_cap,
        ring_cache=ring_cache,
        fast_decode=fast_decode,
    )
    if abstained is not None:
        return abstained, stats
    assert state is not None
    return _finalize_segment_outputs(
        job,
        candidates_per_frame=state["candidates_per_frame"],
        detector_frames=state["detector_frames"],
        cameras=state["cameras"],
        stats=stats,
        checkpoint=checkpoint,
        checkpoint_sha256=checkpoint_sha256,
        puck_version=puck_version,
        stride=stride,
        k=k,
        track_cfg=track_cfg,
        track_k=track_k,
        candidates_dir=candidates_dir,
        source_fps=state["source_fps"],
        solve_width=state["solve_width"],
        solve_height=state["solve_height"],
        temporal_offsets=state["temporal_offsets"],
    )


def _build_jobs(
    game_root: Path,
    game_id: str,
    *,
    camera_dir: Path,
    stride: int,
    temporal_offsets,
    video: Path | None = None,
) -> tuple[list[SegmentJob], dict[str, dict]]:
    payloads: dict[str, dict] = {}
    for path in sorted(camera_dir.glob(f"{game_id}_seg*.json")):
        payloads[path.stem] = read_json(path)
    _validate_smoothed_camera_cohort(payloads)

    metas = {
        int(path.stem.split("_")[-1]): read_json(path)
        for path in sorted((game_root / "segments").glob("seg_*.json"))
    }
    jobs: list[SegmentJob] = []
    for clip_id, payload in sorted(payloads.items()):
        segment = int(clip_id.rsplit("seg", 1)[1])
        meta = metas.get(segment)
        if meta is None or not meta.get("video_span_sec"):
            raise ValueError(f"{clip_id}: missing active-play segment metadata")
        video_path = video or Path(payload.get("video_path") or "")
        if not video_path.is_file():
            raise FileNotFoundError(f"{clip_id}: source video missing: {video_path}")
        first, last = _center_bounds(payload, stride, temporal_offsets)
        jobs.append(
            SegmentJob(
                clip_id=clip_id,
                camera_path=camera_dir / f"{clip_id}.json",
                video_path=video_path,
                payload=payload,
                window_sec=(float(meta["video_span_sec"][0]), float(meta["video_span_sec"][1])),
                first_center=first,
                last_center=last,
            )
        )
    return jobs, payloads


def _run_fingerprint(
    job: SegmentJob,
    inferencer,
    *,
    puck_version: str,
    stride: int,
    k: int,
    batch: int,
    track_cfg,
) -> dict:
    from deephockeyvision.video.trimmed_recording import trim_reference

    stat = job.video_path.stat()
    return {
        "contract": GAME_PUCK_CONTRACT,
        "checkpoint_sha256": inferencer.checkpoint_sha256(),
        "puck_version": puck_version,
        "tracker_config": asdict(track_cfg),
        "camera_fingerprint": camera_output_fingerprint(job.payload),
        "video": trim_reference(job.video_path) or {
            "path": str(job.video_path),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        },
        "preproc_version": PREPROC_VERSION,
        "n_frames": inferencer.n_frames,
        "temporal_offsets": list(_inferencer_temporal_offsets(inferencer)),
        "amp": bool(inferencer.use_amp),
        "stride": stride,
        "k": k,
        "batch": batch,
        "window_mode": "active_play_segment",
        "window_sec": list(job.window_sec),
        "native_frame_span": [job.first_center, job.last_center],
    }


def _current_output(path: Path, fingerprint: dict) -> bool:
    try:
        payload = read_json(path)
    except (OSError, json.JSONDecodeError):
        return False
    return payload.get("run_fingerprint_sha256") == _json_sha(fingerprint)


def _prior_inferred_ready(sidecar_dir: Path, clips: list[str],
                          expected: dict) -> bool:
    """Every clip has a sidecar and provenance matches the expected pass
    identity (version/selector/v2b/tau/features)."""
    prov_path = sidecar_dir / "provenance.json"
    if not prov_path.exists():
        return False
    try:
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    from deephockeyvision.puck.prior_inferred_pass import selector_identity

    if any(prov.get(k) != v for k, v in expected.items() if k != "selector_sha256"):
        return False
    if selector_identity(prov.get("selector_sha256")) != selector_identity(expected.get("selector_sha256")):
        return False
    return all((sidecar_dir / f"{c}.json").exists() for c in clips)


def _run_prior_inferred_stage(*, clips: list[str], jobs: dict,
                              camera_dir: Path, tracks_dir: Path,
                              candidates_dir: Path, sidecar_dir: Path,
                              season_start: int, base_directory: str,
                              selector: str | None, v2b: str | None,
                              tau: float | None, force: bool) -> None:
    """The full-game prior_inferred sidecar stage.

    NON-FATAL by contract (a report lane never sinks a puck run): any
    failure downgrades to a warning and the game simply lacks the sidecar
    dir, which every consumer treats as the v003 stream (fail-open)."""
    import subprocess
    import sys as _sys
    import tempfile

    from deephockeyvision.puck import prior_inferred_pass as _pip

    try:
        if not clips:
            print("[game_puck] prior_inferred: no eligible segments; skip",
                  flush=True)
            return
        selector = selector or _pip.DEFAULT_SELECTOR
        v2b = v2b or _pip.DEFAULT_V2B
        tau = _pip.DEFAULT_TAU if tau is None else tau
        from deephockeyvision.puck.selector_features import manifest as _manifest
        expected = {
            "version": _pip.PASS_VERSION,
            "selector_sha256": _file_sha256(Path(selector)),
            "v2b_sha256": _file_sha256(Path(v2b)),
            "tau": tau,
            "feature_manifest": _manifest(),
        }
        if not force and _prior_inferred_ready(sidecar_dir, clips, expected):
            print(f"[game_puck] prior_inferred: {len(clips)} sidecars current; "
                  "skip", flush=True)
            return
        missing = [c for c in clips
                   if not (candidates_dir / f"{c}.json").exists()]
        if missing:
            print(f"[game_puck] WARNING: prior_inferred skipped — "
                  f"{len(missing)} segments lack candidate caches "
                  f"(first: {missing[0]}); rerun with --force to rebuild",
                  flush=True)
            return
        videos = {str(jobs[c].video_path) for c in clips if c in jobs}
        if len(videos) != 1:
            print(f"[game_puck] WARNING: prior_inferred skipped — expected "
                  f"one source video, found {len(videos)}", flush=True)
            return
        sidecar_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
                "w", suffix=".txt", delete=False, dir=str(sidecar_dir),
                encoding="utf-8") as handle:
            handle.write("\n".join(clips) + "\n")
            clips_file = handle.name
        cmd = [
            _sys.executable, "-m", "deephockeyvision.puck.prior_inferred_pass",
            "--clips-file", clips_file,
            "--batch-dir", str(camera_dir),
            "--tracks-dir", str(tracks_dir),
            "--tracks-suffix", ".puck.json",
            "--candidates-dir", str(candidates_dir),
            "--out-dir", str(sidecar_dir),
            "--video-file", videos.pop(),
            "--season-start", str(season_start),
            "--base-directory", str(base_directory),
            "--selector", str(selector),
            "--v2b-checkpoint", str(v2b),
            "--tau", str(tau),
        ]
        print(f"[game_puck] prior_inferred stage: {len(clips)} segments -> "
              f"{sidecar_dir}", flush=True)
        proc = subprocess.run(cmd)
        Path(clips_file).unlink(missing_ok=True)
        if proc.returncode != 0:
            print(f"[game_puck] WARNING: prior_inferred stage failed "
                  f"(exit {proc.returncode}); the game has no sidecar lane "
                  "and consumers degrade to the v003 stream", flush=True)
    except Exception as exc:  # noqa: BLE001 — the report lane never sinks the run
        print(f"[game_puck] WARNING: prior_inferred stage error "
              f"({type(exc).__name__}: {exc}); consumers degrade to the "
              "v003 stream", flush=True)


def _run_occupancy_inferred_stage(*, clips: list[str], jobs: dict,
                                  camera_dir: Path, tracks_dir: Path,
                                  candidates_dir: Path | None, sidecar_dir: Path,
                                  season_start: int, base_directory: str,
                                  v2b: str | None, force: bool) -> None:
    """The full-game occupancy sidecar stage — the same pass the
    goal-clip run uses, one sidecar and one stored-maps file per segment.

    Every tracker-silent lattice frame gets a point and a confidence, and the
    probability maps are stored beside it for possession. NON-FATAL like the
    prior_inferred stage: a failure downgrades to a warning and the game
    simply has no occupancy sidecars. Never touches the puck track."""
    import subprocess
    import sys as _sys
    import tempfile
    from dataclasses import asdict as _asdict

    from deephockeyvision.puck import occupancy_inferred_pass as _occ
    from deephockeyvision.puck.occupancy_smoother import OccupancyConfig as _OccConfig
    from deephockeyvision.puck.occupancy_inferred_pass import (
        occupancy_inferred_ready as _occupancy_inferred_ready,
    )

    try:
        if not clips:
            print("[game_puck] occupancy_inferred: no eligible segments; skip", flush=True)
            return
        v2b = v2b or _occ.DEFAULT_V2B
        expected = {
            "version": _occ.PASS_VERSION,
            "v2b_sha256": _file_sha256(Path(v2b)),
            "config": _asdict(_OccConfig()),
            "scene_evidence": _asdict(_occ.SCENE_EVIDENCE),
            "hop_frames": _occ.HOP_FRAMES,
            "default_min_prob": _occ.DEFAULT_MIN_PROB,
            "maps": _occ.MAPS_ENCODING,
        }
        if not force and _occupancy_inferred_ready(
                sidecar_dir, clips, expected_provenance=expected,
                puck_tracks_dir=tracks_dir, tracks_suffix=".puck.json"):
            print(f"[game_puck] occupancy_inferred: {len(clips)} sidecars current; skip",
                  flush=True)
            return
        videos = {str(jobs[c].video_path) for c in clips if c in jobs}
        if len(videos) != 1:
            print(f"[game_puck] WARNING: occupancy_inferred skipped — expected "
                  f"one source video, found {len(videos)}", flush=True)
            return
        sidecar_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
                "w", suffix=".txt", delete=False, dir=str(sidecar_dir),
                encoding="utf-8") as handle:
            handle.write("\n".join(clips) + "\n")
            clips_file = handle.name
        cmd = [
            _sys.executable, "-m", "deephockeyvision.puck.occupancy_inferred_pass",
            "--clips-file", clips_file,
            "--batch-dir", str(camera_dir),
            "--tracks-dir", str(tracks_dir),
            "--tracks-suffix", ".puck.json",
            "--out-dir", str(sidecar_dir),
            "--video-file", videos.pop(),
            "--v2b-checkpoint", str(v2b),
            "--season-start", str(season_start),
            "--base-directory", str(base_directory),
        ]
        if candidates_dir is not None and all(
                (candidates_dir / f"{c}.json").exists() for c in clips):
            cmd += ["--candidates-dir", str(candidates_dir)]
        print(f"[game_puck] occupancy_inferred stage: {len(clips)} segments -> "
              f"{sidecar_dir}", flush=True)
        proc = subprocess.run(cmd)
        Path(clips_file).unlink(missing_ok=True)
        if proc.returncode != 0:
            print(f"[game_puck] WARNING: occupancy_inferred stage failed "
                  f"(exit {proc.returncode}); the game has no occupancy sidecars",
                  flush=True)
    except Exception as exc:  # noqa: BLE001 — a sidecar stage never sinks the run
        print(f"[game_puck] WARNING: occupancy_inferred stage error "
              f"({type(exc).__name__}: {exc}); the game has no occupancy sidecars",
              flush=True)


def _run_fused_inferred_stage(
    *,
    clips: list[str],
    jobs: dict,
    camera_dir: Path,
    tracks_dir: Path,
    candidates_dir: Path | None,
    prior_dir: Path,
    occ_dir: Path,
    season_start: int,
    base_directory: str,
    selector: str | None,
    v2b: str | None,
    tau: float | None,
    force: bool,
    device: str | None = None,
    viewport_normalize: bool = False,
    viewport_960: tuple[int, int, int, int] | None = None,
    viewport_probed: bool = False,
) -> tuple[bool, bool]:
    """Single-pass fused ``prior_inferred`` + ``occupancy_inferred`` stage.

    Returns ``(prior_handled, occ_handled)`` so callers only invoke a
    standalone fallback if one lane was not handled. NON-FATAL by contract.
    """
    import subprocess
    import sys as _sys
    import tempfile
    from dataclasses import asdict as _asdict

    from deephockeyvision.puck import occupancy_inferred_pass as _occ
    from deephockeyvision.puck import prior_inferred_pass as _pip
    from deephockeyvision.puck.occupancy_inferred_pass import (
        occupancy_inferred_ready as _occupancy_inferred_ready,
    )
    from deephockeyvision.puck.occupancy_smoother import OccupancyConfig as _OccConfig
    from deephockeyvision.puck.selector_features import manifest as _manifest

    try:
        if not clips:
            print("[game_puck] fused_inferred: no eligible segments; skip", flush=True)
            return True, True
        selector = selector or _pip.DEFAULT_SELECTOR
        v2b = v2b or _pip.DEFAULT_V2B
        tau = _pip.DEFAULT_TAU if tau is None else tau
        v2b_sha = _file_sha256(Path(v2b))
        expected_prior = {
            "version": _pip.PASS_VERSION,
            "selector_sha256": _file_sha256(Path(selector)),
            "v2b_sha256": v2b_sha,
            "tau": tau,
            "feature_manifest": _manifest(),
        }
        expected_occ = {
            "version": _occ.PASS_VERSION,
            "v2b_sha256": v2b_sha,
            "config": _asdict(_OccConfig()),
            "scene_evidence": _asdict(_occ.SCENE_EVIDENCE),
            "hop_frames": _occ.HOP_FRAMES,
            "default_min_prob": _occ.DEFAULT_MIN_PROB,
            "maps": _occ.MAPS_ENCODING,
        }
        prior_ready = (not force) and _prior_inferred_ready(prior_dir, clips, expected_prior)
        occ_ready = (not force) and _occupancy_inferred_ready(
            occ_dir,
            clips,
            expected_provenance=expected_occ,
            puck_tracks_dir=tracks_dir,
            tracks_suffix=".puck.json",
        )
        if prior_ready and occ_ready:
            print(
                f"[game_puck] fused_inferred: {len(clips)} prior+occupancy sidecars current; skip",
                flush=True,
            )
            return True, True
        if prior_ready or occ_ready:
            # Only one lane needs work; let the dedicated stage run it.
            return prior_ready, occ_ready
        if candidates_dir is None or any(not (candidates_dir / f"{c}.json").exists() for c in clips):
            return False, False
        videos = {str(jobs[c].video_path) for c in clips if c in jobs}
        if len(videos) != 1:
            print(
                f"[game_puck] WARNING: fused_inferred skipped — expected one source video, found {len(videos)}",
                flush=True,
            )
            return True, True
        prior_dir.mkdir(parents=True, exist_ok=True)
        occ_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", suffix=".txt", delete=False, dir=str(prior_dir), encoding="utf-8"
        ) as handle:
            handle.write("\n".join(clips) + "\n")
            clips_file = handle.name
        cmd = [
            _sys.executable,
            "-m",
            "deephockeyvision.puck.fused_inferred_pass",
            "--clips-file",
            clips_file,
            "--batch-dir",
            str(camera_dir),
            "--tracks-dir",
            str(tracks_dir),
            "--tracks-suffix",
            ".puck.json",
            "--candidates-dir",
            str(candidates_dir),
            "--prior-out-dir",
            str(prior_dir),
            "--occupancy-out-dir",
            str(occ_dir),
            "--video-file",
            videos.pop(),
            "--season-start",
            str(season_start),
            "--base-directory",
            str(base_directory),
            "--selector",
            str(selector),
            "--v2b-checkpoint",
            str(v2b),
            "--tau",
            str(tau),
            "--fast-read",
        ]
        if device:
            cmd += ["--device", str(device)]
        cmd += ["--viewport-normalize" if viewport_normalize else "--no-viewport-normalize"]
        if viewport_probed:
            from deephockeyvision.tracking.viewport_crop import format_viewport_arg

            cmd += ["--viewport", format_viewport_arg(viewport_960)]
        print(
            f"[game_puck] fused_inferred stage (single-pass v2b): {len(clips)} segments -> "
            f"{prior_dir} + {occ_dir}",
            flush=True,
        )
        proc = subprocess.run(cmd)
        Path(clips_file).unlink(missing_ok=True)
        if proc.returncode != 0:
            print(
                f"[game_puck] WARNING: fused_inferred stage failed (exit {proc.returncode}); "
                "falling back to standalone sidecar stages",
                flush=True,
            )
            return False, False
        return True, True
    except Exception as exc:  # noqa: BLE001 — non-fatal by contract
        print(
            f"[game_puck] WARNING: fused_inferred stage error ({type(exc).__name__}: {exc}); "
            "falling back to standalone sidecar stages",
            flush=True,
        )
        return False, False


def _parse_segments(value: str | None) -> set[int] | None:
    if not value:
        return None
    out: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = (int(piece) for piece in part.split("-", 1))
            out.update(range(lo, hi + 1))
        else:
            out.add(int(part))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--game", required=True)
    parser.add_argument("--video", type=Path, help="A local copy of the camera run's recording")
    parser.add_argument("--season-start", type=int, default=None)
    parser.add_argument("--base-directory", default=str(t_config.DEFAULT_BASE_DIRECTORY))
    parser.add_argument("--camera-dir", default=None, help="Default: games/<game>/camera_smoothed")
    parser.add_argument("--out-dir", default=None, help="Default: games/<game>/puck")
    parser.add_argument("--checkpoint", default=str(PRODUCTION_PUCK_CHECKPOINT))
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--track-k", type=int, default=None,
                        help="Tracker intake width when extracting wider than "
                             "the tracker consumes (--k 50 --track-k 5"
                             " keeps tracker intake at 5 while candidate "
                             "caches carry 50). Default: same as --k.")
    parser.add_argument("--write-candidates-dir", default=None,
                        help="Write reusable puck_track_candidates_v001 "
                             "caches per segment (prior_inferred input).")
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--prefetch-batches", type=int, default=DEFAULT_PREFETCH_BATCHES)
    parser.add_argument("--segments", default=None, help="Optional comma/range subset, e.g. 0,3-5")
    parser.add_argument("--reuse-detections-from", type=Path)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--prior-inferred", dest="prior_inferred",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="After the puck stage, run the prior_inferred "
                             "sidecar pass over the game (the "
                             "v004 entry stack consumes it; NON-FATAL — a "
                             "report lane never sinks a puck run). Implies "
                             "the K-split (k=50, track-k 5) and "
                             "candidate caches unless overridden.")
    parser.add_argument("--prior-inferred-dir", default=None,
                        help="Sidecar output dir (default: sibling "
                             "'prior_inferred' of --out-dir — the location "
                             "metrics.puck_entries auto-discovers)")
    parser.add_argument("--occupancy-inferred", dest="occupancy_inferred",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="After the puck stage, run the occupancy "
                             "pass over the game: a point and a confidence for "
                             "every tracker-silent frame, plus the stored "
                             "probability maps possession reads. NON-FATAL; "
                             "never changes the puck track.")
    parser.add_argument("--occupancy-inferred-dir", default=None,
                        help="Sidecar output dir (default: sibling "
                             "'occupancy_inferred' of --out-dir)")
    parser.add_argument("--prior-selector", default=None)
    parser.add_argument("--prior-v2b", default=None)
    parser.add_argument("--prior-tau", type=float, default=None)
    parser.add_argument("--fused-inferred", dest="fused_inferred",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="Run prior_inferred + occupancy_inferred in a single "
                             "fused v2b video pass (--no-fused-inferred rolls back).")
    parser.add_argument("--fast-decode", dest="fast_decode",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="Reuse video capture/pinned buffers and overlap 1080p->720p "
                             "resize with decode (--no-fast-decode rolls back).")
    parser.add_argument("--fast-puck", dest="fast_puck",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="Parallel chunked decode, skip no_camera inference, async segment "
                             "finalizer, and hardware-aware AMP (--no-fast-puck rolls back).")
    parser.add_argument("--viewport-normalize", dest="viewport_normalize",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="Normalize bordered broadcast viewports before puck_net_v012 and v2b "
                             "(--no-viewport-normalize rolls back).")
    parser.add_argument("--viewport", default=None,
                        help="Optional explicit 960x540 viewport 'x0,y0,x1,y1' or 'fullscreen' (skips video probe).")
    args = parser.parse_args(argv)
    use_fused_inferred = _flag_enabled(
        args.fused_inferred, "HOCKEYVISION_FUSED_INFERRED", DEFAULT_FUSED_INFERRED
    )
    use_fast_decode = _flag_enabled(
        args.fast_decode, "HOCKEYVISION_FAST_PUCK_DECODE", DEFAULT_FAST_DECODE
    )
    from deephockeyvision.puck.infer import fast_puck_infer_enabled

    use_fast_puck = fast_puck_infer_enabled(args.fast_puck)
    from deephockeyvision.tracking.viewport_crop import (
        detect_active_viewport,
        parse_viewport_arg,
        viewport_normalize_enabled,
    )

    use_viewport_normalize = viewport_normalize_enabled(args.viewport_normalize)
    vp_specified, viewport_960 = parse_viewport_arg(args.viewport)
    viewport_probed = vp_specified
    if args.prior_inferred and args.k == DEFAULT_K and args.track_k is None:
        # production convention: extraction widens to K=50, the
        # tracker consumes the first 5 (NOT prefix-invariant vs a k=5 run:
        # top-k peaks are extracted THEN ice-vetoed, so wider k backfills
        # vetoed slots — measured aggregate-neutral; runs made with the
        # split are a new fingerprint generation)
        args.k, args.track_k = 50, 5

    season_start = args.season_start if args.season_start is not None else int(args.game[:4])
    game_root = i_config.identity_intermediate_dir(season_start, args.base_directory) / "games" / args.game
    from deephockeyvision.metrics.gamedata import pinned_recording_inputs
    pinned = pinned_recording_inputs(game_root)
    camera_dir = Path(args.camera_dir) if args.camera_dir else game_root / "camera_smoothed"
    out_dir = Path(args.out_dir) if args.out_dir else game_root / "puck"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.prior_inferred and not args.write_candidates_dir:
        args.write_candidates_dir = str(out_dir.parent / "puck_candidates")
    sidecar_dir = (Path(args.prior_inferred_dir) if args.prior_inferred_dir
                   else out_dir.parent / "prior_inferred")

    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise SystemExit(f"puck checkpoint missing: {checkpoint}")
    from deephockeyvision.model_registry import original_sha256

    actual_sha = original_sha256(_file_sha256(checkpoint))  # a release copy is its original
    if checkpoint.resolve() == PRODUCTION_PUCK_CHECKPOINT.resolve() and actual_sha != PRODUCTION_PUCK_SHA256:
        raise SystemExit(
            f"production puck checkpoint digest mismatch: expected {PRODUCTION_PUCK_SHA256}, got {actual_sha}"
        )
    puck_version = (
        PRODUCTION_PUCK_VERSION
        if actual_sha == PRODUCTION_PUCK_SHA256
        else f"custom:{checkpoint.stem}"
    )

    from deephockeyvision.puck.infer import PuckInferencer

    inferencer = PuckInferencer.load(checkpoint, device=args.device, fast=use_fast_puck)
    track_cfg = production_tracker_config()
    all_jobs, all_payloads = _build_jobs(
        game_root,
        args.game,
        camera_dir=camera_dir,
        stride=args.stride,
        temporal_offsets=_inferencer_temporal_offsets(inferencer),
        video=args.video or (pinned[0] if pinned else None),
    )
    selected = _parse_segments(args.segments)
    jobs = [
        job
        for job in all_jobs
        if selected is None or int(job.clip_id.rsplit("seg", 1)[1]) in selected
    ]
    if selected is not None:
        found = {int(job.clip_id.rsplit("seg", 1)[1]) for job in jobs}
        missing = sorted(selected - found)
        if missing:
            raise SystemExit(f"requested segments do not exist: {missing}")
    print(
        f"[game_puck] {args.game}: {len(jobs)} active-play segments, "
        f"checkpoint={puck_version}, stride={args.stride}, batch={args.batch}",
        flush=True,
    )

    started = time.time()
    rows = []
    total_inference = 0
    ring_cache: dict = {}
    shared_caps: dict[str, cv2.VideoCapture] = {}
    candidates_dir_path = Path(args.write_candidates_dir) if args.write_candidates_dir else None

    def _get_shared_cap(video_path: Path) -> cv2.VideoCapture | None:
        if not use_fast_decode:
            return None
        key = str(video_path)
        cap = shared_caps.get(key)
        if cap is None or not cap.isOpened():
            cap = _open_puck_capture(video_path, fast_decode=True)
            shared_caps[key] = cap
        return cap

    def _finish_and_record(
        *,
        index: int,
        job: SegmentJob,
        path: Path,
        fingerprint: dict,
        abstained: dict | None,
        state: dict | None,
        stats: SegmentStats,
        segment_started: float,
    ) -> dict:
        if abstained is not None:
            payload = abstained
        else:
            assert state is not None
            payload, stats = _finalize_segment_outputs(
                job,
                candidates_per_frame=state["candidates_per_frame"],
                detector_frames=state["detector_frames"],
                cameras=state["cameras"],
                stats=stats,
                checkpoint=checkpoint,
                checkpoint_sha256=actual_sha,
                puck_version=puck_version,
                stride=args.stride,
                k=args.k,
                track_cfg=track_cfg,
                track_k=args.track_k,
                candidates_dir=candidates_dir_path,
                source_fps=state["source_fps"],
                solve_width=state["solve_width"],
                solve_height=state["solve_height"],
                temporal_offsets=state["temporal_offsets"],
            )
        if reuse is not None and state is not None:
            reused = [f["fi"] for f in payload["detector_frames"] if f["peaks"] and f["fi"] in reuse.rows]
            if reused:
                payload["detection_reuse"] = dict(
                    source_manifest_sha256=reuse_digest, frame_indices=reused,
                    release=os.environ.get("DHV_RELEASE"),
                )
        if args.reuse_detections_from and (viewport_by_video.get(str(job.video_path)) is not None or vp_specified):
            payload["viewport_960"] = list(viewport_by_video.get(str(job.video_path)) or viewport_960 or ())
        payload["run_fingerprint"] = fingerprint
        payload["run_fingerprint_sha256"] = _json_sha(fingerprint)
        payload["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write_json(path, payload)
        status = "abstain" if payload.get("status") == "abstained" else "ok"
        row = {
            "clip_id": job.clip_id,
            "status": status,
            "inference_frames": stats.inference_frames,
            "emitted_frames": len(payload["frames"]),
            **({"reused_frames": len(payload.get("detection_reuse", {}).get("frame_indices", []))}
               if reuse is not None else {}),
            "elapsed_s": round(time.time() - segment_started, 1),
        }
        return {
            "row": row,
            "status": status,
            "index": index,
            "clip_id": job.clip_id,
            "abstain_reason": payload.get("abstain_reason"),
            "inference_frames": stats.inference_frames,
            "emitted_frames": len(payload["frames"]),
            "rink_candidates": stats.rink_candidates,
        }

    def _log_finished(rec: dict) -> None:
        nonlocal total_inference
        total_inference += rec["inference_frames"]
        rows.append(rec["row"])
        elapsed_now = time.time() - started
        fps_now = total_inference / max(elapsed_now, 1e-9)
        if rec["status"] == "abstain":
            print(
                f"[game_puck] {rec['index']}/{len(jobs)} {rec['clip_id']}: abstained "
                f"({rec['abstain_reason']})",
                flush=True,
            )
        else:
            print(
                f"[game_puck] {rec['index']}/{len(jobs)} {rec['clip_id']}: "
                f"{rec['inference_frames']} infer, {rec['emitted_frames']} emitted, "
                f"{rec['rink_candidates']} candidates; run {fps_now:.1f} fps",
                flush=True,
            )

    viewport_by_video: dict[str, tuple[int, int, int, int] | None] = {}
    probe_failed = set()

    def _viewport_for_video(video_path: Path) -> tuple[int, int, int, int] | None:
        nonlocal viewport_probed, viewport_960
        if not use_viewport_normalize:
            return None
        if vp_specified:
            return viewport_960
        key = str(video_path)
        if key not in viewport_by_video:
            probe_fis: list[int] = []
            for j in all_jobs:
                if str(j.video_path) == key:
                    probe_fis.append(int(j.first_center))
                    probe_fis.append(int((j.first_center + j.last_center) // 2))
            cap = _get_shared_cap(video_path)
            own = cap is None
            if cap is None:
                cap = _open_puck_capture(video_path, fast_decode=use_fast_decode)
            try:
                if not cap.isOpened():
                    probe_failed.add(key)
                vp_det = detect_active_viewport(cap, probe_fis) if cap.isOpened() else None
            finally:
                if own:
                    cap.release()
            viewport_by_video[key] = vp_det
            viewport_960 = vp_det
            viewport_probed = True
            print(
                f"[game_puck] viewport {video_path.name}: "
                f"{vp_det if vp_det is not None else 'fullscreen'}",
                flush=True,
            )
        return viewport_by_video[key]

    reuse = None
    reuse_digest = None
    if (args.reuse_detections_from and use_fast_puck and use_viewport_normalize
            and not vp_specified and jobs and actual_sha == PRODUCTION_PUCK_SHA256
            and all(j.video_path == jobs[0].video_path
                    and j.payload["frame_size"] == jobs[0].payload["frame_size"]
                    and j.payload["source_fps"] == jobs[0].payload["source_fps"] for j in all_jobs)):
        from deephockeyvision.detection.reuse import source_for
        from deephockeyvision.tracking.puck_reuse import PuckIndex

        first = jobs[0]
        source = source_for(args.reuse_detections_from, game_root, args.game, first.video_path)
        if (source is not None and _viewport_for_video(first.video_path) is None
                and str(first.video_path) not in probe_failed):
            expected = _run_fingerprint(first, inferencer, puck_version=puck_version, stride=args.stride,
                                        k=args.k, batch=args.batch, track_cfg=track_cfg)
            reuse = PuckIndex.load(source, args.game, expected, first.payload["source_fps"],
                                   first.payload["frame_size"], _json_sha)
            reuse_receipt = reuse.receipt()
            reuse_digest = _json_sha(reuse_receipt)
            write_json(out_dir / f"reused_puck_sources_{reuse_digest}.json", reuse_receipt)
    if args.reuse_detections_from and reuse is None:
        print("[reuse] No compatible fullscreen puck source, running fresh", flush=True)

    finalizer_pool = (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="puck-finalize")
        if use_fast_puck
        else None
    )
    pending_finalize = None
    try:
        for index, job in enumerate(jobs, 1):
            path = out_dir / f"{job.clip_id}.puck.json"
            fingerprint = _run_fingerprint(
                job,
                inferencer,
                puck_version=puck_version,
                stride=args.stride,
                k=args.k,
                batch=args.batch,
                track_cfg=track_cfg,
            )
            # only a non-default track_k enters the fingerprint, so existing
            # production artifacts (no split) stay resume-current
            if args.track_k is not None:
                fingerprint["track_k"] = args.track_k
            if reuse_digest:
                fingerprint["reuse_manifest_sha256"] = reuse_digest
            if not args.force and _current_output(path, fingerprint):
                if pending_finalize is not None:
                    _log_finished(pending_finalize.result())
                    pending_finalize = None
                payload = read_json(path)
                n = int((payload.get("stats") or {}).get("inference_frames") or 0)
                total_inference += n
                rows.append({"clip_id": job.clip_id, "status": "skip", "inference_frames": n})
                print(f"[game_puck] {index}/{len(jobs)} {job.clip_id} current; skip", flush=True)
                continue
            segment_started = time.time()
            abstained, state, stats = _run_segment_gpu(
                job,
                inferencer,
                checkpoint=checkpoint,
                checkpoint_sha256=actual_sha,
                puck_version=puck_version,
                stride=args.stride,
                k=args.k,
                batch=args.batch,
                prefetch_batches=args.prefetch_batches,
                track_cfg=track_cfg,
                shared_cap=_get_shared_cap(job.video_path),
                ring_cache=ring_cache if use_fast_decode else None,
                fast_decode=use_fast_decode,
                viewport_960=_viewport_for_video(job.video_path),
                fast_puck=use_fast_puck,
                reuse=reuse,
            )
            if finalizer_pool is not None:
                if pending_finalize is not None:
                    _log_finished(pending_finalize.result())
                    pending_finalize = None
                pending_finalize = finalizer_pool.submit(
                    _finish_and_record,
                    index=index,
                    job=job,
                    path=path,
                    fingerprint=fingerprint,
                    abstained=abstained,
                    state=state,
                    stats=stats,
                    segment_started=segment_started,
                )
            else:
                rec = _finish_and_record(
                    index=index,
                    job=job,
                    path=path,
                    fingerprint=fingerprint,
                    abstained=abstained,
                    state=state,
                    stats=stats,
                    segment_started=segment_started,
                )
                _log_finished(rec)
        if pending_finalize is not None:
            _log_finished(pending_finalize.result())
            pending_finalize = None
    finally:
        if finalizer_pool is not None:
            finalizer_pool.shutdown(wait=True)
        for cap in shared_caps.values():
            cap.release()
        shared_caps.clear()

    expected_ids = sorted(all_payloads)
    current_ids = []
    total_emitted = total_tracked = total_candidates = total_reused = 0
    abstained_segments: list[str] = []
    abstention_reasons = {}
    for job in all_jobs:
        fingerprint = _run_fingerprint(
            job,
            inferencer,
            puck_version=puck_version,
            stride=args.stride,
            k=args.k,
            batch=args.batch,
            track_cfg=track_cfg,
        )
        if args.track_k is not None:
            fingerprint["track_k"] = args.track_k
        path = out_dir / f"{job.clip_id}.puck.json"
        if reuse_digest:
            fingerprint["reuse_manifest_sha256"] = reuse_digest
        if not _current_output(path, fingerprint):
            continue
        payload = read_json(path)
        current_ids.append(job.clip_id)
        if payload.get("status") == "abstained":
            abstained_segments.append(job.clip_id)
            reason = str(payload.get("abstain_reason") or "unspecified")
            abstention_reasons[reason] = abstention_reasons.get(reason, 0) + 1
        stats = payload.get("stats") or {}
        total_reused += len(payload.get("detection_reuse", {}).get("frame_indices", []))
        total_emitted += int(stats.get("emitted_frames") or 0)
        total_tracked += int(stats.get("tracked_frames") or 0)
        total_candidates += int(stats.get("rink_candidates") or 0)
    complete = current_ids == expected_ids
    elapsed = time.time() - started
    summary = {
        "contract": GAME_PUCK_CONTRACT,
        "game": args.game,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "camera_dir": str(camera_dir),
        "out_dir": str(out_dir),
        "window_mode": "active_play_segments",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": actual_sha,
        "puck_version": puck_version,
        "camera_fingerprints": sorted(
            {camera_output_fingerprint(job.payload) for job in all_jobs}
        ),
        "tracker_config": asdict(track_cfg),
        "expected_segments": len(expected_ids),
        "current_segments": len(current_ids),
        "complete": complete,
        "abstained_segments": abstained_segments,
        "abstention_reasons": abstention_reasons,
        "elapsed_s": round(elapsed, 1),
        "run_inference_frames": total_inference,
        "run_fps": round(total_inference / max(elapsed, 1e-9), 2),
        "total_emitted_frames": total_emitted,
        **({"total_reused_frames": total_reused} if args.reuse_detections_from else {}),
        "total_tracked_frames": total_tracked,
        "total_rink_candidates": total_candidates,
        "segments": rows,
    }
    write_json(out_dir / "game_puck_summary.json", summary)
    if not complete and args.segments is None:
        raise SystemExit(
            f"full-game puck validation failed: {len(current_ids)}/{len(expected_ids)} segments current"
        )
    print(
        f"[game_puck] done: {len(current_ids)}/{len(expected_ids)} segments, "
        f"{total_emitted} emitted frames -> {out_dir}",
        flush=True,
    )
    occ_sidecar_dir = (
        Path(args.occupancy_inferred_dir)
        if args.occupancy_inferred_dir
        else out_dir.parent / "occupancy_inferred"
    )
    prior_done = False
    occ_done = False
    # Prior/occupancy maps depend on the new projections, not just the clip names.
    force_sidecars = args.force or bool(args.reuse_detections_from and total_inference)
    if use_fused_inferred and args.prior_inferred and args.occupancy_inferred:
        clips = [c for c in current_ids if c not in set(abstained_segments)]
        prior_done, occ_done = _run_fused_inferred_stage(
            clips=clips,
            jobs={job.clip_id: job for job in all_jobs},
            camera_dir=camera_dir,
            tracks_dir=out_dir,
            candidates_dir=candidates_dir_path,
            prior_dir=sidecar_dir,
            occ_dir=occ_sidecar_dir,
            season_start=season_start,
            base_directory=args.base_directory,
            selector=args.prior_selector,
            v2b=args.prior_v2b,
            tau=args.prior_tau,
            force=force_sidecars,
            device=args.device,
            viewport_normalize=use_viewport_normalize,
            viewport_960=viewport_960,
            viewport_probed=viewport_probed,
        )
    if args.prior_inferred and not prior_done:
        clips = [c for c in current_ids if c not in set(abstained_segments)]
        _run_prior_inferred_stage(
            clips=clips,
            jobs={job.clip_id: job for job in all_jobs},
            camera_dir=camera_dir,
            tracks_dir=out_dir,
            candidates_dir=Path(args.write_candidates_dir),
            sidecar_dir=sidecar_dir,
            season_start=season_start,
            base_directory=args.base_directory,
            selector=args.prior_selector,
            v2b=args.prior_v2b,
            tau=args.prior_tau,
            force=force_sidecars,
        )
    if args.occupancy_inferred and not occ_done:
        clips = [c for c in current_ids if c not in set(abstained_segments)]
        _run_occupancy_inferred_stage(
            clips=clips,
            jobs={job.clip_id: job for job in all_jobs},
            camera_dir=camera_dir,
            tracks_dir=out_dir,
            candidates_dir=(Path(args.write_candidates_dir)
                            if args.write_candidates_dir else None),
            sidecar_dir=occ_sidecar_dir,
            season_start=season_start,
            base_directory=args.base_directory,
            v2b=args.prior_v2b,
            force=force_sidecars,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
