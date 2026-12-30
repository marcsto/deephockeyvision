"""Full-game camera solve over the identity pipeline's play segments.

``rink.batch_process`` solves goal CLIPS (one small mp4 each). A full game is
one long broadcast (HLS m3u8) with play segments already found by
``identity.game_pipeline`` (maximal advancing-clock spans; each segment JSON
carries ``video_span_sec``). This runner solves the camera over exactly those
spans — the full-game analog of the goal-clip live window — writing one
batch-schema JSON per segment into ``games/<game_id>/camera/``. A successful
full-game run then automatically executes ``tracking.smooth_clips`` over the
whole game into ``games/<game_id>/camera_smoothed``; ``--no-smooth`` is an
explicit diagnostic opt-out.

Reuses ``batch_process``'s worker pipeline; the only difference is the reader:
a goal clip is read from frame 0, but a segment deep into a 150-minute
broadcast must SEEK first (sequential grab() to reach minute 100 would cost
hours across 67 segments). Frame indices stay global to the broadcast so the
outputs join with the identity segments' tracklet frames.

Run::

    python -m deephockeyvision.rink.game_batch --game 2025030127 --season-start 2025 \
        --xy-model <playerxy>/runs/v001/best.pt --workers 10 --stride 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.detection import team_classification as teamcls
from deephockeyvision.detection.person_detector import DEFAULT_PERSON_MODEL as DEFAULT_YOLO_MODEL
from deephockeyvision.identity import config as i_config
from deephockeyvision.rink import batch_worker as bp
from deephockeyvision.rink.evidence_provider import (
    EVIDENCE_PROVIDER_CONTRACT,
    LOCAL_EVIDENCE_TOPOLOGY,
    SHARED_EVIDENCE_TOPOLOGY,
    EvidenceProviderConfig,
    SharedEvidenceServer,
    claim_shared_evidence_client,
    evidence_config_fingerprint,
    resolve_camera_player_type_selection,
)
from deephockeyvision.rink.provenance import (
    CAMERA_SMOOTHER_CONTRACT,
    camera_component_fingerprints,
    camera_pipeline_provenance,
    is_valid_stamp,
)
from deephockeyvision.device import default_device

SEGMENT_MARGIN_SEC = 1.0


def _schedule_longest_windows_first(jobs: list[tuple]) -> list[tuple]:
    """LPT scheduling for independent play spans, without changing their contents.

    A full-game solve contains a few spans that are much longer than the rest.
    Feeding them to ``imap_unordered`` in period/segment order can start the
    longest span near the end of the run, leaving one worker active while the
    other solver workers and evidence actors sit idle.  Window duration is an
    input-known, quality-independent work estimate, so longest-processing-time
    order removes that tail without splitting a warm-start chain or changing a
    single per-segment operation.

    This must be called *after* the game-centre bundle.  The bundle deliberately
    samples chronological windows; scheduling order is execution metadata, not
    an input to that shared camera solution.
    """
    return sorted(
        jobs,
        key=lambda job: (-(float(job[5][1]) - float(job[5][0])), str(job[0])),
    )


def _resume_game_bundle_center(
    jobs: list[list],
    acceptable_fingerprints: set[str],
) -> tuple[float, float, float] | None:
    """Reuse one compatible interrupted run's game-level mount solution.

    Mixing a newly bundled centre into the remaining segments would violate
    the full-game mount lock. Only payloads with a current final or resumable
    pre-XY fingerprint and the exact segment window are eligible.
    """
    centers: list[tuple[float, float, float]] = []
    for job in jobs:
        path = Path(job[2])
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            fingerprint = str((payload.get("camera_provenance") or {}).get("fingerprint"))
            stored_window = payload.get("solve_window_sec")
            expected_window = job[5]
            same_window = (
                isinstance(stored_window, list)
                and len(stored_window) == 2
                and all(abs(float(a) - float(b)) < 1e-3 for a, b in zip(stored_window, expected_window))
            )
            center = payload.get("camera_center_inches")
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
        if (
            fingerprint not in acceptable_fingerprints
            or not same_window
            or payload.get("camera_center_source") != "game_bundle"
            or not isinstance(center, list)
            or len(center) != 3
        ):
            continue
        centers.append(tuple(float(value) for value in center))
    if not centers:
        return None
    reference = centers[0]
    if any(max(abs(a - b) for a, b in zip(reference, center)) > 0.11 for center in centers[1:]):
        raise RuntimeError("compatible resume payloads disagree on the game-bundle camera centre")
    return reference


def _to_solve_resolution(frame):
    """Downscale a native-1080p broadcast frame to the 720p the camera stack was tuned at.

    The whole stack (feature_seg, template priors, solver tuning, xy crops) was trained on
    1280x720 goal clips of these same broadcasts; at native 1080p the solve degrades and
    chamfer reads ~0 (degenerate). Calibration frames must go through the SAME resize as
    the per-frame pass or the bundle would fit a different geometry than the segments do.
    """
    if frame is not None and frame.shape[1] > 1280:
        return cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
    return frame


def _resolve_arena_center(args) -> tuple[float, float, float] | None:
    """This game's arena/season mount position — ON BY DEFAULT from the committed calibration.

    Falls back to the newest earlier season when this one has no file. A known arena with no
    calibration in ANY season raises (see ``arena_centers.resolve_center``) rather than silently
    using the global canonical centre, which is wrong by up to ~450in depending on arena.
    """
    from deephockeyvision.rink import arena_centers as arena_centers_mod

    if getattr(args, "no_arena_centers", False):
        return None
    directory = Path(args.arena_centers).parent if getattr(args, "arena_centers", None) else None
    try:
        got = arena_centers_mod.center_for_clip(
            args.game, args.season_start, args.base_directory, directory=directory
        )
    except arena_centers_mod.MissingArenaCenterError as exc:
        # Recoverable when bundling is on: the mount is derived from this game's own footage.
        # That is what makes neutral-site games and non-NHL video work uncalibrated.
        if getattr(args, "bundle_frames", 0) > 0:
            print(
                f"[game_batch] no calibrated centre for arena {exc.arena!r}; deriving it by bundle "
                f"adjustment over this game ({args.bundle_frames} frames). To make it permanent, "
                f"calibrate once (rink.arena_center_calibration) and commit.",
                flush=True,
            )
            return None
        raise
    if got is None:
        return None
    center, season, arena = got
    note = "" if season == args.season_start else f" (from {arena_centers_mod.season_label(season)})"
    print(f"[game_batch] arena {arena} centre prior: {[round(c, 1) for c in center]}{note}", flush=True)
    return center


def _sample_game_bundle_specs(
    windows,
    seg_ids: list[str] | None,
    fps: float,
    n_frames: int,
) -> list[tuple[str | None, int]]:
    """Spread interior calibration timestamps evenly across ALL game segments/periods.

    Avoids ``w[0]`` faceoff/cutaway boundaries and ensures P1/P2/P3 pan diversity.
    """
    import math
    import numpy as np

    if not windows or n_frames <= 0:
        return []
    n_target = max(int(n_frames), 36)
    indexed = [
        (seg_ids[i] if (seg_ids is not None and i < len(seg_ids)) else None, float(w[0]), float(w[1]))
        for i, w in enumerate(windows)
    ]
    eligible = [item for item in indexed if (item[2] - item[1]) >= 4.0]
    if len(eligible) < 2:
        eligible = indexed

    specs: list[tuple[str | None, int]] = []
    if len(eligible) >= n_target:
        picks = np.linspace(0, len(eligible) - 1, n_target).round().astype(int)
        for k, idx in enumerate(picks):
            sid, w0, w1 = eligible[int(idx)]
            frac = 0.22 + 0.56 * ((k * 0.61803398875) % 1.0)
            t = w0 + frac * max(0.0, w1 - w0)
            specs.append((sid, max(0, int(round(t * fps)))))
    else:
        per = max(1, math.ceil(n_target / max(1, len(eligible))))
        fracs = [0.5] if per == 1 else list(np.linspace(0.20, 0.80, per))
        for sid, w0, w1 in eligible:
            dur = max(0.0, w1 - w0)
            for frac in fracs:
                specs.append((sid, max(0, int(round((w0 + float(frac) * dur) * fps)))))
                if len(specs) >= n_target:
                    break
            if len(specs) >= n_target:
                break
    return specs


def _load_cached_segment_detections(
    detections_dir: str | Path | None,
    seg_id: str | None,
    dst_w: int,
    dst_h: int,
    cache_memo: dict[str, tuple[dict[int, list[dict]], tuple[int, int]] | None],
) -> tuple[dict[int, list[dict]], tuple[int, int]] | None:
    if not detections_dir or not seg_id:
        return None
    if seg_id not in cache_memo:
        path = Path(detections_dir) / f"{seg_id}.json"
        if not path.is_file():
            cache_memo[seg_id] = None
        else:
            try:
                doc = json.loads(path.read_bytes())
                fmap = {
                    int(r["frame_index"]): list(r.get("detections") or [])
                    for r in (doc.get("frames") or [])
                    if r.get("frame_index") is not None
                }
                if doc.get("width") and doc.get("height"):
                    src_size = (int(doc["width"]), int(doc["height"]))
                else:
                    fs = doc.get("frame_size")
                    src_size = (
                        (int(fs[0]), int(fs[1]))
                        if isinstance(fs, (list, tuple)) and len(fs) == 2
                        else (dst_w, dst_h)
                    )
                cache_memo[seg_id] = (fmap, src_size)
            except Exception:  # noqa: BLE001
                cache_memo[seg_id] = None
    return cache_memo.get(seg_id)


def _snap_cached_frame_index(
    detections_dir: str | Path | None,
    seg_id: str | None,
    frame_index: int,
    cache_memo: dict[str, tuple[dict[int, list[dict]], tuple[int, int]] | None],
    *,
    default_size: tuple[int, int] = (960, 540),
) -> int:
    """Snap a sampled frame index to the nearest cached detection frame within +-2 frames."""
    entry = _load_cached_segment_detections(
        detections_dir, seg_id, default_size[0], default_size[1], cache_memo
    )
    if entry is None:
        return frame_index
    fmap, _ = entry
    if frame_index in fmap:
        return frame_index
    for delta in (1, -1, 2, -2):
        cand = frame_index + delta
        if cand in fmap:
            return cand
    return frame_index


def _lookup_cached_frame_detections(
    detections_dir: str | Path | None,
    seg_id: str | None,
    frame_index: int,
    dst_w: int,
    dst_h: int,
    cache_memo: dict[str, tuple[dict[int, list[dict]], tuple[int, int]] | None],
) -> list[dict]:
    """Read cached Stage-1 person boxes for one calibration frame (zero RT-DETR cost)."""
    entry = _load_cached_segment_detections(detections_dir, seg_id, dst_w, dst_h, cache_memo)
    if entry is None:
        return []
    fmap, (src_w, src_h) = entry
    if not fmap:
        return []
    raw_dets = fmap.get(frame_index)
    if raw_dets is None:
        for delta in (1, -1, 2, -2):
            raw_dets = fmap.get(frame_index + delta)
            if raw_dets is not None:
                break
    if not raw_dets:
        return []
    sx = float(dst_w) / float(max(src_w, 1))
    sy = float(dst_h) / float(max(src_h, 1))
    out: list[dict] = []
    for d in raw_dets:
        bb = d.get("bbox") or d.get("bbox_xyxy")
        if bb and len(bb) == 4:
            out.append({"bbox": [float(bb[0]) * sx, float(bb[1]) * sy, float(bb[2]) * sx, float(bb[3]) * sy]})
    return out


def _solve_game_center(
    video_path,
    windows,
    args,
    *,
    center_init,
    n_frames: int,
    evidence_provider=None,
    timings_ms: dict[str, float] | None = None,
    viewport_960: tuple[int, int, int, int] | None = None,
    seg_ids: list[str] | None = None,
    detections_dir: str | Path | None = None,
    center_is_prior: bool = False,
    robust: bool | None = None,
):
    """Bundle ONE camera centre from frames sampled across all of the game's segments."""
    import numpy as np

    from deephockeyvision.rink.rink_pipeline import RinkCameraPipeline, robust_game_center_enabled

    use_robust = robust_game_center_enabled(robust)
    total_started = time.perf_counter()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        if timings_ms is not None:
            timings_ms["worker_wall"] = (time.perf_counter() - total_started) * 1000.0
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 60.0
    samples = []
    detections_per_frame: list[list[dict]] | None = [] if use_robust else None
    if use_robust:
        det_cache_memo: dict[str, tuple[dict[int, list[dict]], tuple[int, int]] | None] = {}
        det_dir_use = detections_dir if detections_dir is not None else getattr(args, "detections_dir", None)
        for sid, fi in _sample_game_bundle_specs(windows, seg_ids, fps, n_frames):
            read_fi = _snap_cached_frame_index(det_dir_use, sid, fi, det_cache_memo)
            cap.set(cv2.CAP_PROP_POS_FRAMES, read_fi)
            ok, img = cap.read()
            if ok:
                resized = _to_solve_resolution(img)
                samples.append(resized)
                assert detections_per_frame is not None
                detections_per_frame.append(
                    _lookup_cached_frame_detections(
                        det_dir_use, sid, read_fi, resized.shape[1], resized.shape[0], det_cache_memo
                    )
                )
    else:
        # Spread the sample over the whole game so pan/zoom diversity constrains the centre.
        per_window = max(1, n_frames // max(1, len(windows)))
        for w in windows:
            for t in np.linspace(w[0], w[1], per_window):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
                ok, img = cap.read()
                if ok:
                    samples.append(_to_solve_resolution(img))
                if len(samples) >= n_frames:
                    break
            if len(samples) >= n_frames:
                break
    cap.release()
    if len(samples) < 2:
        if timings_ms is not None:
            timings_ms["worker_wall"] = (time.perf_counter() - total_started) * 1000.0
            timings_ms["decode_and_other"] = timings_ms["worker_wall"]
        return None
    pipe = RinkCameraPipeline(
        args.model, device=args.device, season_start=args.season_start,
        base_directory=args.base_directory, yolo_model=args.yolo_model, team_classify=False,
        center_inches=center_init,
        evidence_provider=evidence_provider,
        viewport=viewport_960,
    )
    inner: dict[str, float] = {}
    if use_robust:
        solved = pipe.solve_shared_center(
            samples,
            center_init=center_init,
            timings_ms=inner,
            detections_per_frame=detections_per_frame,
            center_is_prior=center_is_prior,
            require_pan_diversity=True,
            robust=True,
        )
    else:
        solved = pipe.solve_shared_center(samples, center_init=center_init, timings_ms=inner, robust=False)
    if timings_ms is not None:
        timings_ms.update(inner)
        timings_ms["worker_wall"] = (time.perf_counter() - total_started) * 1000.0
        timings_ms["decode_and_other"] = max(
            0.0, timings_ms["worker_wall"] - inner.get("total", 0.0)
        )
    return solved


def _cached_grid_start(cached_indices, start_index: int, end_index: int, stride: int) -> int:
    """First frame of the identity stage's camera grid inside ``[start_index, end_index]``.

    ``identity.game_pipeline`` builds the shared detection cache from the unrounded
    segment times, but the segment JSON keeps them rounded to 0.01 s. Recomputing
    the grid from the rounded span can land one frame off phase, and then no cached
    row matches (2026020251: 52 of 56 segments, a 60.000 fps recording whose spans
    all rounded across a frame boundary). The cache is the contract, so take its
    phase. Only the phase moves: every solved frame stays inside the window, and a
    cache that matches no nearby phase still fails closed in ``rows_for``.
    """
    present = set(int(i) for i in cached_indices)
    for candidate in (start_index, start_index - 1, start_index + 1):
        if candidate < 0 or candidate not in present:
            continue
        if candidate + stride <= end_index and candidate + stride not in present:
            continue
        return candidate if candidate >= start_index else candidate + stride
    return start_index


def _cache_window_end(cached_indices: set[int], start_index: int, end_index: int,
                      stride: int, window_end_sec: float, fps: float) -> int:
    """Exclude only an extra terminal sample explained by centisecond rounding.

    Identity samples before serializing video_span_sec. At 59.94 fps the
    rounded end plus margin can cross a frame boundary (2025020895 seg 2).
    Require the preceding camera sample to be the last verified cache row.
    All other missing rows, including interior holes, still fail in rows_for.
    """
    if (end_index >= start_index + stride
            and (end_index - start_index) % stride == 0
            and int((window_end_sec - 0.005) * fps) == end_index - 1
            and max(cached_indices, default=-1) == end_index - stride):
        return end_index - 1
    return end_index


def _process_segment(job: tuple) -> dict:
    """Solve one segment window of the game broadcast (seek, then sequential/chunked)."""
    (
        seg_id,
        video_path,
        out_path,
        stride,
        overwrite,
        window,
        chunk_frames,
        game_center,
        game_center_source,
    ) = job
    task_started = time.perf_counter()
    out = Path(out_path)
    cached_boxes = None
    if bp._WORKER_CFG.get("detections_dir"):
        from deephockeyvision.detection.shared_cache import read_cache, rows_for
        cached_boxes = read_cache(Path(bp._WORKER_CFG["detections_dir"]) / f"{seg_id}.json", video_path, bp._WORKER_CFG["yolo_model"])
    if out.exists() and not overwrite:
        mismatch = bp._existing_payload_mismatch(
            out,
            window,
            acceptable_fingerprints=set(bp._WORKER_CFG.get("resume_camera_fingerprints") or ()),
        )
        if cached_boxes is not None and json.loads(out.read_text(encoding="utf-8")).get("person_detection_cache_fingerprint") != cached_boxes["fingerprint"]:
            mismatch = "shared detections changed"
        if mismatch is None:
            existing = json.loads(out.read_text(encoding="utf-8"))
            existing_fp = str((existing.get("camera_provenance") or {}).get("fingerprint"))
            final_fp = str(bp._WORKER_CFG["camera_provenance"]["fingerprint"])
            return {
                "clip_id": seg_id,
                "status": "skip",
                "reason": "exists",
                "needs_xy_enrichment": existing_fp != final_fp,
            }
    assert bp._PIPELINE is not None
    pipe = bp._PIPELINE
    # One game = one physical mount, so every segment shares the game-level centre solved
    # up front (see main). A single-frame solve barely observes position, so without this
    # each frame re-solves the centre and can settle into a wrong-but-low-chamfer alias.
    prev_center = pipe.center_inches
    prev_viewport = pipe.viewport
    if game_center:
        pipe.center_inches = tuple(game_center)
    worker_vp = bp._WORKER_CFG.get("viewport_960")
    pipe.viewport = tuple(int(v) for v in worker_vp) if worker_vp is not None else None
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"clip_id": seg_id, "status": "error", "reason": "cannot open video"}
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 60.0
    start_index = max(0, int(window[0] * fps))
    end_index = int(window[1] * fps)
    if cached_boxes is not None:
        present = {int(r["frame_index"]) for r in cached_boxes["frames"]}
        start_index = _cached_grid_start(present, start_index, end_index, stride)
        end_index = _cache_window_end(present, start_index, end_index, stride, window[1], fps)
    # HLS seek lands on a keyframe near the target; read forward from there.
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_index)

    t0 = time.perf_counter()
    frames_out: list[dict] = []
    frame_size: list[int] | None = None
    prev_solution = None
    prev_prev_solution = None
    solve_ms_sum = 0.0
    timing_sums_ms = {name.removesuffix("_ms"): 0.0 for name in bp._FRAME_TIMING_FIELDS}
    gate_pass = 0
    processed = 0
    index = start_index
    chunk_buf: list[tuple[int, object]] = []
    def boxes_for(items):
        if cached_boxes is None:
            return None
        try:
            rows = rows_for(cached_boxes, [i for i, _ in items],
                            width=items[0][1].shape[1], height=items[0][1].shape[0])
        except ValueError as exc:
            raise ValueError(f"{seg_id}: {exc}") from exc
        return [r["detections"] for r in rows]


    def _emit(idx: int, result) -> None:
        nonlocal frame_size, solve_ms_sum, gate_pass, processed
        if frame_size is None:
            frame_size = [int(result.width), int(result.height)]
        frames_out.append(
            bp._frame_record(
                idx,
                idx / fps,
                result,
                preserve_xy_inputs=bool(bp._WORKER_CFG.get("two_phase_xy")),
            )
        )
        solve_ms_sum += result.timings.solve_ms
        timing_dict = result.timings.to_dict()
        for field in bp._FRAME_TIMING_FIELDS:
            timing_sums_ms[field.removesuffix("_ms")] += float(timing_dict.get(field, 0.0))
        gate_pass += int(result.passed_gate)
        processed += 1

    def _flush_chunk() -> None:
        nonlocal prev_solution, prev_prev_solution
        if not chunk_buf:
            return
        results = pipe.process_chunk(
            [f for _, f in chunk_buf], warm_from=prev_solution, warm_from_prev=prev_prev_solution,
            **({"detections_per_frame": boxes_for(chunk_buf)} if cached_boxes is not None else {})
        )
        for (idx, _f), result in zip(chunk_buf, results):
            _emit(idx, result)
            if "cold" in result.timings.solve_mode:
                prev_prev_solution = None  # shot boundary: no velocity across it
            else:
                prev_prev_solution = prev_solution
            prev_solution = result.solution
        chunk_buf.clear()

    try:
        while index <= end_index:
            if (index - start_index) % stride != 0:
                if not cap.grab():
                    break
                index += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            # The whole camera stack (feature_seg, template priors, solver
            # tuning, xy crops) was trained/tuned at 1280x720 goal clips of
            # these same broadcasts; at native 1080p the solve degrades and
            # chamfer reads ~0 (degenerate — verified visually on seg 40).
            # Solve in 720p coordinates; the payload is self-consistent
            # (frame_size/u/v/bbox all 720p) and joins scale identity boxes.
            frame = _to_solve_resolution(frame)
            if chunk_frames > 1:
                chunk_buf.append((index, frame))
                if len(chunk_buf) >= chunk_frames:
                    _flush_chunk()
            else:
                result = pipe.process(frame, warm_from=prev_solution,
                    **({"detections": boxes_for([(index, frame)])[0]} if cached_boxes is not None else {}))
                prev_solution = result.solution
                _emit(index, result)
            index += 1
        _flush_chunk()
    finally:
        cap.release()
        pipe.center_inches = prev_center   # worker pipelines are reused across segments
        pipe.viewport = prev_viewport

    pipeline_wall_ms = (time.perf_counter() - t0) * 1000.0
    clip_timing = {
        "contract": "rink_clip_timing_v1",
        "bundle": {},
        "main": {
            **{name: round(float(value), 3) for name, value in timing_sums_ms.items()},
            "pipeline_wall": round(pipeline_wall_ms, 3),
        },
    }
    evidence_metadata = pipe.evidence_provider.metadata()
    payload = {
        "clip_id": seg_id,
        "camera_center_inches": [round(float(c), 1) for c in (game_center or pipe.center_inches)],
        "camera_center_source": game_center_source,
        "video_path": video_path,
        "model": pipe.model_path,
        "camera_provenance": bp._WORKER_CFG["output_camera_provenance"],
        "camera_provenance_components": bp._WORKER_CFG["output_camera_provenance_components"],
        "evidence_provider": {
            "contract": EVIDENCE_PROVIDER_CONTRACT,
            "topology": pipe.evidence_topology,
            "config_fingerprint": pipe.evidence_config_fingerprint,
            "sub_batch": int(evidence_metadata["sub_batch"]),
            "actor_index": int(evidence_metadata.get("actor_index", 0)),
            "actor_count": int(evidence_metadata.get("actor_count", 1)),
            "team_backend": pipe.team_backend,
        },
        "device": pipe.device,
        "yolo_model": pipe.yolo_model_name,
        "person_detection_cache_fingerprint": cached_boxes["fingerprint"] if cached_boxes else None,
        "team_classify": pipe.team_classify,
        "source_fps": fps,
        "frame_count": 0,
        "frame_size": frame_size,
        "stride": stride,
        "chunk_frames": chunk_frames,
        "bundle_frames": int(bp._WORKER_CFG.get("bundle_frames", 0)),
        "solve_window_sec": [round(window[0], 3), round(window[1], 3)],
        "window_mode": "window_file",
        "processed_frames": processed,
        "timing_ms": clip_timing,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "frames": frames_out,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    write_started = time.perf_counter()
    bp._atomic_write_json(out, payload)
    artifact_write_ms = (time.perf_counter() - write_started) * 1000.0
    elapsed = time.perf_counter() - t0
    return {
        "clip_id": seg_id,
        "status": "ok",
        "processed_frames": processed,
        "gate_pass_frac": round(gate_pass / processed, 3) if processed else None,
        "mean_solve_ms": round(solve_ms_sum / processed, 1) if processed else None,
        "elapsed_sec": round(elapsed, 1),
        "fps": round(processed / elapsed, 2) if elapsed > 0 else None,
        "out_path": str(out),
        "evidence_actor_index": int(evidence_metadata.get("actor_index", 0)),
        "timing_ms": {
            "bundle": {},
            "main": {
                **timing_sums_ms,
                "pipeline_wall": pipeline_wall_ms,
                "artifact_write": artifact_write_ms,
                "worker_wall": elapsed * 1000.0,
            },
            "task_wall": (time.perf_counter() - task_started) * 1000.0,
        },
    }


def game_dirs(game_id: str, season_start: int, base_directory) -> tuple[Path, Path]:
    root = i_config.identity_intermediate_dir(season_start, base_directory) / "games" / game_id
    return root / "segments", root / "camera"


def _default_smoothed_dir(out_dir: Path) -> Path:
    """Use the canonical full-game name; keep custom/debug outputs isolated."""
    return out_dir.parent / "camera_smoothed" if out_dir.name == "camera" else Path(f"{out_dir}_smoothed_p1")


def _precheck_existing_raw_segments(
    jobs: list[list],
    *,
    detections_dir: str | None,
    yolo_model: str,
    resume_camera_fingerprints: set[str],
    final_fp: str,
    overwrite: bool,
) -> tuple[bool, list[dict], list[str]]:
    """Return ``(all_raw_current, rows, xy_enrich_segments)`` when no raw solving is needed.

    Matches ``_process_segment``'s exact skip contract so a smooth-only or
    XY-only refresh never spins up shared GPU actors or solver worker pools.
    """
    if overwrite or not jobs:
        return False, [], []
    read_cache_fn = None
    if detections_dir:
        from deephockeyvision.detection.shared_cache import read_cache as read_cache_fn
    rows: list[dict] = []
    xy_enrich: list[str] = []
    for job in jobs:
        seg_id, video_path, out_path, _stride, _ow, window, _chunk = job[:7]
        out = Path(out_path)
        if not out.exists():
            return False, [], []
        mismatch = bp._existing_payload_mismatch(
            out,
            window,
            expected_fingerprint=final_fp,
            acceptable_fingerprints=resume_camera_fingerprints,
        )
        if mismatch is not None:
            return False, [], []
        try:
            existing = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False, [], []
        if read_cache_fn is not None:
            try:
                cached_boxes = read_cache_fn(Path(detections_dir) / f"{seg_id}.json", video_path, yolo_model)
            except Exception:  # noqa: BLE001
                return False, [], []
            if existing.get("person_detection_cache_fingerprint") != cached_boxes["fingerprint"]:
                return False, [], []
        existing_fp = str((existing.get("camera_provenance") or {}).get("fingerprint"))
        needs_xy = existing_fp != final_fp
        if needs_xy:
            xy_enrich.append(str(seg_id))
        rows.append(
            {
                "clip_id": str(seg_id),
                "status": "skip",
                "reason": "exists",
                "needs_xy_enrichment": needs_xy,
            }
        )
    return True, rows, xy_enrich


def _validate_smoothed_game(
    raw_dir: Path,
    smooth_dir: Path,
    clip_ids: list[str],
    *,
    require_camera_trust: bool = False,
) -> None:
    """Fail closed unless every requested segment is game-locked to its raw generation."""
    trust_check = None
    if require_camera_trust:
        from deephockeyvision.tracking.camera_trust import trust_payload_valid as trust_check
    expected = sorted(clip_ids)
    expected_set = set(expected)
    actual_set = {path.stem for path in smooth_dir.glob("*.json")}
    missing = sorted(expected_set - actual_set)
    extra = sorted(actual_set - expected_set)
    failures: list[str] = []
    if missing:
        failures.append(f"missing={missing[:5]}{'...' if len(missing) > 5 else ''}")
    if extra:
        failures.append(f"extra={extra[:5]}{'...' if len(extra) > 5 else ''}")

    for clip_id in expected:
        raw_path = raw_dir / f"{clip_id}.json"
        smooth_path = smooth_dir / f"{clip_id}.json"
        if not raw_path.is_file() or not smooth_path.is_file():
            continue
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        smoothed = json.loads(smooth_path.read_text(encoding="utf-8"))
        raw_stamp = raw.get("camera_provenance")
        smoother_stamp = (smoothed.get("camera_smooth") or {}).get("provenance")
        if not is_valid_stamp(raw_stamp):
            failures.append(f"{clip_id}: invalid raw camera provenance")
            continue
        if not is_valid_stamp(smoother_stamp):
            failures.append(f"{clip_id}: invalid smoother provenance")
            continue
        if smoother_stamp.get("contract") != CAMERA_SMOOTHER_CONTRACT:
            failures.append(f"{clip_id}: wrong smoother contract")
        if smoother_stamp.get("source_camera_fingerprint") != raw_stamp.get("fingerprint"):
            failures.append(f"{clip_id}: smoother is not bound to raw camera")
        if smoother_stamp.get("game_lock") is not True:
            failures.append(f"{clip_id}: game mount lock is off")
        if sorted(smoother_stamp.get("game_lock_members") or []) != expected:
            failures.append(f"{clip_id}: incomplete game-lock membership")
        if trust_check is not None and not trust_check(smoothed):
            failures.append(f"{clip_id}: invalid or missing camera trust verdicts")
    if failures:
        preview = "; ".join(failures[:8])
        raise RuntimeError(f"full-game camera smoothing validation failed: {preview}")


def main(argv: list[str] | None = None) -> int:
    import multiprocessing as mp

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", required=True, help="Game id with an identity game_pipeline run (segments/*.json).")
    ap.add_argument("--model", default=None, help="feature_seg checkpoint; default = production checkpoint.")
    ap.add_argument("--video", default=None, help="Broadcast video; default = the game summary.json 'video'.")
    ap.add_argument("--out-dir", default=None, help="Default: games/<game>/camera next to segments/.")
    ap.add_argument("--identity-dir", help="Explicit identity game directory (isolated integration runs).")
    ap.add_argument("--segments", default=None, help="Comma-separated segment numbers (default: all).")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--evidence-actors",
        type=int,
        default=1,
        help="Independent shared HRNet+YOLO actors (execution-only throughput knob; "
        "pair each actor with enough CPU solver workers).",
    )
    ap.add_argument("--stride", type=int, default=2, help="Every Nth frame (2 = 30 fps on a 60 fps broadcast).")
    ap.add_argument(
        "--chunk-frames",
        type=int,
        default=8,
        help="Batch this many consecutive frames through one vectorized warm solve + one "
        "seg/YOLO forward (several times faster). 0/1 = the legacy per-frame path.",
    )
    ap.add_argument("--margin-sec", type=float, default=SEGMENT_MARGIN_SEC)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--device", default=default_device())
    ap.add_argument(
        "--evidence-topology",
        choices=("shared", "local"),
        default="shared",
        help="Load YOLO/feature-seg once in a shared actor (production) or once per "
        "segment worker (local parity reference).",
    )
    ap.add_argument("--evidence-timeout-sec", type=float, default=180.0)
    ap.add_argument("--detections-dir", default=None, help="Required exact-frame shared person-box caches.")
    ap.add_argument("--person-model", "--yolo-model", dest="yolo_model", default=DEFAULT_YOLO_MODEL)
    ap.add_argument("--team-model", default=str(teamcls.DEFAULT_PLAYER_TYPE_MODEL))
    team_group = ap.add_mutually_exclusive_group()
    team_group.add_argument(
        "--legacy-team-classify",
        action="store_true",
        help="A/B compatibility only: run the superseded TFLite model before camera solving.",
    )
    team_group.add_argument(
        "--no-team-classify",
        action="store_true",
        help="Explicitly require the production no-classifier camera path (also the default).",
    )
    ap.add_argument("--xy-model", default=None, help="playerxy checkpoint.")
    ap.add_argument(
        "--arena-centers",
        default=None,
        help="Override the calibration FILE (default: the committed data/arena_centers for this "
        "season, falling back to the newest earlier season).",
    )
    ap.add_argument(
        "--no-arena-centers",
        action="store_true",
        help="Disable per-arena centres and use the single global canonical centre (debug only).",
    )
    ap.add_argument(
        "--bundle-frames",
        type=int,
        default=24,
        help="Bundle-solve ONE game-level camera centre from this many frames sampled across "
        "all segments before solving (0 = off). The mount is fixed for the game; a single-frame "
        "solve barely observes position, so this stops it drifting into wrong-but-low-chamfer aliases.",
    )
    ap.add_argument(
        "--no-smooth",
        action="store_true",
        help="Skip the automatic production P1 smoothing pass (diagnostic only). By default a "
        "successful full-game solve finishes in camera_smoothed with a validated game mount lock.",
    )
    ap.add_argument(
        "--no-camera-trust",
        action="store_true",
        help="Disable the non-broadcast camera trust veto during smoothing (rollback only).",
    )
    ap.add_argument(
        "--smooth-out-dir",
        default=None,
        help="Where smoothed segments go (default: sibling camera_smoothed for the canonical camera dir).",
    )
    ap.add_argument(
        "--viewport-normalize",
        dest="viewport_normalize",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Normalize bordered broadcast viewports for Stage 2 HRNet + solver (--no-viewport-normalize rolls back).",
    )
    ap.add_argument(
        "--viewport",
        default=None,
        help="Optional explicit 960x540 viewport 'x0,y0,x1,y1' or 'fullscreen' (skips video probe).",
    )
    ap.add_argument("--season-start", type=int, default=t_config.DEFAULT_SEASON_START)
    ap.add_argument("--base-directory", default=str(t_config.DEFAULT_BASE_DIRECTORY))
    args = ap.parse_args(argv)

    if args.segments and not args.no_smooth:
        raise SystemExit(
            "--segments is a partial-game diagnostic and cannot produce the canonical game mount lock; "
            "pass --no-smooth, then run the complete game to smooth automatically"
        )

    if not args.model:
        from deephockeyvision.rink.feature_seg import production_checkpoint

        args.model = str(production_checkpoint(args.season_start, args.base_directory))
        print(f"[game_batch] --model not given; using production checkpoint {args.model}", flush=True)

    segments_dir, camera_dir = game_dirs(args.game, args.season_start, args.base_directory)
    if args.identity_dir:
        segments_dir = Path(args.identity_dir) / "segments"
        camera_dir = Path(args.identity_dir) / "camera"
    out_dir = Path(args.out_dir) if args.out_dir else camera_dir
    if not segments_dir.exists():
        raise SystemExit(f"no identity segments at {segments_dir} — run identity.game_pipeline first")
    video = args.video
    if not video:
        from deephockeyvision.metrics.gamedata import pinned_recording_inputs
        pinned = pinned_recording_inputs(segments_dir.parent)
        if pinned:
            video = str(pinned[0])
        else:
            summary = json.loads((segments_dir.parent / "summary.json").read_text(encoding="utf-8"))
            video = summary.get("video")
    if not video or not Path(video).exists():
        raise SystemExit(f"broadcast video not found: {video}")

    wanted = {int(s) for s in args.segments.split(",")} if args.segments else None
    jobs = []
    for path in sorted(segments_dir.glob("seg_*.json")):
        seg = json.loads(path.read_text(encoding="utf-8"))
        num = int(seg["segment"])
        if wanted is not None and num not in wanted:
            continue
        span = seg.get("video_span_sec")
        if not span:
            continue
        seg_id = f"{args.game}_seg{num:04d}"
        window = (max(0.0, float(span[0]) - args.margin_sec), float(span[1]) + args.margin_sec)
        jobs.append([seg_id, video, str(out_dir / f"{seg_id}.json"), args.stride, args.overwrite, window, args.chunk_frames])
    if not jobs:
        raise SystemExit("no segments matched")
    out_dir.mkdir(parents=True, exist_ok=True)

    team_selection = resolve_camera_player_type_selection(
        legacy_team_classify=args.legacy_team_classify,
        no_team_classify=args.no_team_classify,
        legacy_model_path=args.team_model,
    )
    team_backend = team_selection.backend
    team_model_path = team_selection.model_path
    team_classify = team_selection.enabled
    if team_classify and not Path(str(team_model_path)).is_file():
        raise SystemExit(f"[game_batch] {team_backend} checkpoint not found: {team_model_path}")

    workers = max(1, min(args.workers, len(jobs)))
    if args.evidence_actors < 1:
        raise SystemExit("--evidence-actors must be >= 1")
    total_sec = sum(float(j[5][1]) - float(j[5][0]) for j in jobs)
    ctx = mp.get_context("spawn")
    evidence_topology = (
        SHARED_EVIDENCE_TOPOLOGY if args.evidence_topology == "shared" else LOCAL_EVIDENCE_TOPOLOGY
    )
    if evidence_topology != SHARED_EVIDENCE_TOPOLOGY and args.evidence_actors != 1:
        raise SystemExit("--evidence-actors > 1 requires --evidence-topology shared")
    evidence_actors = min(int(args.evidence_actors), workers)
    evidence_cfg = EvidenceProviderConfig(
        model_path=str(args.model),
        device=str(args.device),
        yolo_model=str(args.yolo_model),
        yolo_cache_dir=str(
            t_config.temporal_intermediate_dir(args.season_start, args.base_directory) / "model_cache" / "yolo"
        ),
        team_classify=team_classify,
        team_model_path=str(team_model_path or args.team_model),
        team_backend=team_backend,
        team_workers=(4 if evidence_topology == SHARED_EVIDENCE_TOPOLOGY else 1)
        if team_backend == "legacy_tflite"
        else 1,
    )
    evidence_fp = evidence_config_fingerprint(evidence_cfg, evidence_topology)
    two_phase_xy = bool(args.xy_model) and evidence_topology == SHARED_EVIDENCE_TOPOLOGY

    def _pipeline_stamp(xy_model):
        return camera_pipeline_provenance(
            feature_seg_checkpoint=args.model,
            stride=args.stride,
            bundle_frames=args.bundle_frames,
            window_mode="window_file",
            max_frames=None,
            yolo_model=args.yolo_model,
            team_classify=team_classify,
            team_model=team_model_path,
            xy_model=xy_model,
            arena_centers_enabled=not args.no_arena_centers,
            chunk_frames=args.chunk_frames,
            evidence_topology=evidence_topology,
            evidence_contract=EVIDENCE_PROVIDER_CONTRACT,
            evidence_config_fingerprint=evidence_fp,
        )

    def _component_stamps(xy_model):
        return camera_component_fingerprints(
            feature_seg_checkpoint=args.model,
            stride=args.stride,
            bundle_frames=args.bundle_frames,
            window_mode="window_file",
            max_frames=None,
            yolo_model=args.yolo_model,
            team_classify=team_classify,
            team_model=team_model_path,
            xy_model=xy_model,
            arena_centers_enabled=not args.no_arena_centers,
            chunk_frames=args.chunk_frames,
            evidence_topology=evidence_topology,
            evidence_contract=EVIDENCE_PROVIDER_CONTRACT,
            evidence_config_fingerprint=evidence_fp,
        )

    final_provenance = _pipeline_stamp(args.xy_model)
    final_components = _component_stamps(args.xy_model)
    pre_xy_provenance = _pipeline_stamp(None) if two_phase_xy else final_provenance
    pre_xy_components = _component_stamps(None) if two_phase_xy else final_components
    resume_camera_fingerprints = {str(final_provenance["fingerprint"])}
    if two_phase_xy:
        resume_camera_fingerprints.add(str(pre_xy_provenance["fingerprint"]))
    resume_game_center = (
        None
        if args.overwrite
        else _resume_game_bundle_center(jobs, resume_camera_fingerprints)
    )
    camera_started = time.perf_counter()
    all_raw_current, prechecked_rows, prechecked_xy = _precheck_existing_raw_segments(
        jobs,
        detections_dir=args.detections_dir,
        yolo_model=args.yolo_model,
        resume_camera_fingerprints=resume_camera_fingerprints,
        final_fp=str(final_provenance["fingerprint"]),
        overwrite=bool(args.overwrite),
    )
    from deephockeyvision.tracking.viewport_crop import (
        detect_viewport_for_video,
        format_viewport_arg,
        parse_viewport_arg,
        viewport_normalize_enabled,
    )

    use_viewport_normalize = viewport_normalize_enabled(args.viewport_normalize)
    vp_specified, viewport_960 = parse_viewport_arg(args.viewport)
    probed_viewport = vp_specified

    t0 = time.perf_counter()
    total_frames = 0
    game_bundle_timing: dict[str, float] = {}
    if all_raw_current:
        counts = {"ok": 0, "skip": len(jobs), "error": 0}
        result_rows = prechecked_rows
        xy_enrich_segments = prechecked_xy if two_phase_xy else []
        print(
            f"[game_batch] {args.game}: all {len(jobs)} raw camera segment(s) already current; "
            "skipping raw solve",
            flush=True,
        )
    else:
        if use_viewport_normalize and not probed_viewport:
            probe_cap = cv2.VideoCapture(str(video))
            try:
                probe_fps = float(probe_cap.get(cv2.CAP_PROP_FPS) or 0.0) or 60.0
                probe_fis: list[int] = []
                for job in jobs:
                    w0_sec, w1_sec = job[5]
                    probe_fis.append(max(0, int(w0_sec * probe_fps)))
                    probe_fis.append(max(0, int(0.5 * (w0_sec + w1_sec) * probe_fps)))
                from deephockeyvision.tracking.viewport_crop import detect_active_viewport

                viewport_960 = (
                    detect_active_viewport(probe_cap, probe_fis)
                    if probe_cap.isOpened()
                    else None
                )
            finally:
                probe_cap.release()
            probed_viewport = True
            print(
                f"[game_batch] viewport {Path(video).name}: "
                f"{viewport_960 if viewport_960 is not None else 'fullscreen'}",
                flush=True,
            )
        elif not use_viewport_normalize:
            viewport_960 = None
        evidence_servers: list[SharedEvidenceServer] = []
        evidence_specs = []
        if evidence_topology == SHARED_EVIDENCE_TOPOLOGY:
            try:
                for actor_index in range(evidence_actors):
                    actor_workers = workers // evidence_actors + int(actor_index < workers % evidence_actors)
                    # Actor zero has one extra reply slot for the parent-side game bundle.
                    reply_slots = actor_workers + int(actor_index == 0)
                    server = SharedEvidenceServer(
                        evidence_cfg,
                        client_slots=reply_slots,
                        mp_context=ctx,
                        timeout_sec=args.evidence_timeout_sec,
                    )
                    server.start()
                    evidence_servers.append(server)
                    evidence_specs.append(
                        server.client_spec(actor_index=actor_index, actor_count=evidence_actors)
                    )
                    print(
                        f"[game_batch] shared evidence actor {actor_index + 1}/{evidence_actors} "
                        f"pid={server.pid}, sub_batch={evidence_cfg.sub_batch}, "
                        f"solver_workers={actor_workers}",
                        flush=True,
                    )
            except BaseException:
                for server in reversed(evidence_servers):
                    server.close()
                raise

        # -- game-level shared camera centre ------------------------------------
        # The broadcast camera is bolted down for the whole game, but a single-frame solve
        # only weakly observes position, so solving it per frame lets it drift. Bundle a
        # spread of frames sampled ACROSS segments (maximum pan/zoom diversity) into ONE
        # centre; the per-frame solves then only have to fit pan/tilt/zoom.
        game_center = resume_game_center or _resolve_arena_center(args)
        game_center_source = (
            "game_bundle"
            if resume_game_center is not None
            else ("arena_prior" if game_center else "global_canonical")
        )
        bundle_client = claim_shared_evidence_client(evidence_specs[0]) if evidence_specs else None
        try:
            if resume_game_center is not None:
                print(
                    f"[game_batch] reusing interrupted run's game camera centre: "
                    f"{[round(c, 1) for c in game_center]}",
                    flush=True,
                )
            elif args.bundle_frames > 0:
                solved = _solve_game_center(
                    video,
                    [j[5] for j in jobs],
                    args,
                    center_init=game_center,
                    n_frames=args.bundle_frames,
                    evidence_provider=bundle_client,
                    timings_ms=game_bundle_timing,
                    viewport_960=viewport_960,
                    seg_ids=[j[0] for j in jobs],
                    detections_dir=args.detections_dir,
                    center_is_prior=(game_center_source == "arena_prior"),
                )
                if solved is not None:
                    game_center = solved
                    game_center_source = "game_bundle"
                    print(f"[game_batch] game camera centre (bundle): {[round(c, 1) for c in game_center]}", flush=True)
                else:
                    print("[game_batch] game-centre bundle failed; falling back to prior", flush=True)
        except BaseException:
            for server in reversed(evidence_servers):
                server.close()
            raise
        finally:
            if bundle_client is not None:
                bundle_client.close()
        for j in jobs:
            j.append(list(game_center) if game_center else None)
            j.append(game_center_source)
        jobs = [tuple(j) for j in jobs]
        jobs = _schedule_longest_windows_first(jobs)

        worker_cfg = {
            "model_path": args.model,
            "device": args.device,
            "season_start": args.season_start,
            "base_directory": args.base_directory,
            "yolo_model": args.yolo_model,
            "detections_dir": args.detections_dir,
            "team_classify": team_classify,
            "team_model_path": str(team_model_path or args.team_model),
            "team_backend": team_backend,
            "xy_model_path": None if two_phase_xy else args.xy_model,
            "camera_provenance": final_provenance,
            "camera_provenance_components": final_components,
            "output_camera_provenance": pre_xy_provenance,
            "output_camera_provenance_components": pre_xy_components,
            "resume_camera_fingerprints": tuple(sorted(resume_camera_fingerprints)),
            "evidence_client_spec": None,
            "evidence_client_specs": evidence_specs or None,
            "evidence_actor_counter": ctx.Value("i", 0) if evidence_specs else None,
            "evidence_actor_lock": ctx.Lock() if evidence_specs else None,
            "two_phase_xy": two_phase_xy,
            "bundle_frames": args.bundle_frames,
            "viewport_960": list(viewport_960) if viewport_960 is not None else None,
        }
        print(
            f"[game_batch] {args.game}: {len(jobs)} segments, {total_sec/60:.1f} min of play, "
            f"{workers} workers, {evidence_actors} evidence actor(s), stride={args.stride}",
            flush=True,
        )

        t0 = time.perf_counter()
        done = 0
        counts = {"ok": 0, "skip": 0, "error": 0}
        xy_enrich_segments: list[str] = []
        result_rows: list[dict] = []
        try:
            with ctx.Pool(processes=workers, initializer=bp._init_worker, initargs=(worker_cfg,)) as pool:
                for row in pool.imap_unordered(_process_segment, jobs):
                    result_rows.append(row)
                    done += 1
                    counts[row["status"]] = counts.get(row["status"], 0) + 1
                    if row["status"] == "ok":
                        if two_phase_xy:
                            xy_enrich_segments.append(str(row["clip_id"]))
                        total_frames += row["processed_frames"]
                    elif row.get("needs_xy_enrichment"):
                        xy_enrich_segments.append(str(row["clip_id"]))
                    elapsed = time.perf_counter() - t0
                    eta = (len(jobs) - done) * (elapsed / max(done, 1))
                    extra = (
                        f"{row['processed_frames']}f @ {row['fps']}fps/worker gate={row['gate_pass_frac']}"
                        if row["status"] == "ok"
                        else row.get("reason", "")
                    )
                    if row.get("timing_ms"):
                        main_t = row["timing_ms"]["main"]
                        extra += (
                            f" timing(evidence={main_t.get('evidence', 0.0)/1000:.1f}s "
                            f"queue={main_t.get('queue_wait', 0.0)/1000:.1f}s "
                            f"solve[w/r/c]={main_t.get('warm_solve', 0.0)/1000:.1f}/"
                            f"{main_t.get('retry_solve', 0.0)/1000:.1f}/"
                            f"{main_t.get('cold_solve', 0.0)/1000:.1f}s)"
                        )
                    print(
                        f"[game_batch] {done}/{len(jobs)} {row['clip_id']} {row['status'].upper()} {extra} | "
                        f"eta {eta/60:.1f} min",
                        flush=True,
                    )
        finally:
            for server in reversed(evidence_servers):
                server.close()
    camera_elapsed = time.perf_counter() - camera_started
    xy_rc = 0
    if two_phase_xy and xy_enrich_segments:
        xy_rc = bp._enrich_xy_only(args, sorted(set(xy_enrich_segments)), out_dir)
    timing_report = bp._build_timing_report(
        result_rows,
        observed_camera_wall_sec=camera_elapsed,
        workers=workers,
        evidence_topology=evidence_topology,
        total_frames=total_frames,
        fixed_serial_timing_ms=game_bundle_timing,
        evidence_actors=evidence_actors,
    )
    timing_report["created_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    timing_report["game_id"] = args.game
    timing_report["schedule"] = "longest_window_first"
    timing_report_path = out_dir / "_reports" / "batch_timing_summary.json"
    timing_report_path.parent.mkdir(parents=True, exist_ok=True)
    bp._atomic_write_json(timing_report_path, timing_report)
    print(
        f"[game_batch] raw done: {counts} | {total_frames} frames in "
        f"{(time.perf_counter()-t0)/60:.1f} min -> {out_dir} | "
        f"timing={timing_report_path} | critical={timing_report['critical_path']}",
        flush=True,
    )
    raw_rc = 1 if counts.get("error", 0) or xy_rc else 0
    smooth_rc = 0
    smooth_dir = Path(args.smooth_out_dir) if args.smooth_out_dir else _default_smoothed_dir(out_dir)
    if not args.no_smooth and not raw_rc:
        from deephockeyvision.tracking import smooth_clips

        print(f"[game_batch] smoothing complete game -> {smooth_dir}", flush=True)
        smooth_argv = [
            "--batch-dir", str(out_dir),
            "--out-dir", str(smooth_dir),
            "--all",
            "--season-start", str(args.season_start),
            "--base-directory", str(args.base_directory),
            "--video", str(video),
        ]
        if not args.no_camera_trust:
            smooth_argv += ["--camera-trust", "--device", str(args.device)]
        smooth_argv += ["--viewport-normalize" if use_viewport_normalize else "--no-viewport-normalize"]
        if probed_viewport:
            smooth_argv += ["--viewport", format_viewport_arg(viewport_960)]
        smooth_rc = smooth_clips.main(smooth_argv)
        if not smooth_rc:
            _validate_smoothed_game(
                out_dir,
                smooth_dir,
                [str(job[0]) for job in jobs],
                require_camera_trust=not args.no_camera_trust,
            )
    elif args.no_smooth:
        print("[game_batch] smoothing explicitly disabled (--no-smooth)", flush=True)
    else:
        print("[game_batch] smoothing skipped because raw/PlayerXY processing failed", flush=True)

    if not raw_rc and not smooth_rc and not args.no_smooth:
        print(f"[game_batch] done: validated smoothed game -> {smooth_dir}", flush=True)
    return 1 if raw_rc or smooth_rc else 0


if __name__ == "__main__":
    sys.exit(main())
