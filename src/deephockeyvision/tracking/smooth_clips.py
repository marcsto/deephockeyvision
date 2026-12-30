"""Smooth batch_process camera trajectories into a new out-dir.

Two-pass over a ``rink.batch_process`` out-dir:

1. **Game-level mount lock** (default): per clip, a robust center from its
   best-chamfer frames; per game (clip-id prefix), the weighted
   component-wise median across its clips. One physical mount per game —
   contaminated or sparse clips inherit the game's center.
2. **P1 smoothing** (``camera_smooth.smooth_cameras_p1``): segmentation at
   cold fallbacks / solve gaps, locked-center 4-DOF refit, graded weak
   observations (chamfer-scaled sigmas; prior deviation demoted to a soft
   signal), robust rejection, and a per-frame trusted OUTPUT gate written
   as ``passed_gate`` (raw gate preserved as ``passed_gate_raw``).

Output files keep the batch filename (``<clip_id>.json``) so
``rink.eval_camera`` / ``eval_e2e --homography-source batch`` score a
smoothed run by just pointing ``--batch-dir`` at the out-dir. Raw batch
JSONs are never touched.

Run::

    python -m deephockeyvision.tracking.smooth_clips \
        --batch-dir <rink_batch>/v001 --out-dir <rink_batch>/v001_smoothed_p1 --fast
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.alignment.temporal.data_models import read_json, write_json
from deephockeyvision.rink.provenance import camera_smoother_provenance, is_valid_stamp
from deephockeyvision.tracking.camera_smooth import CameraSmoothP1Config, estimate_clip_center, smooth_cameras_p1
from deephockeyvision.device import default_device

FAST_SET_PATH = Path(__file__).resolve().parents[3] / "data" / "identity_e2e_fast_v001.json"
DEFAULT_VIEWPORT_AWARE_TRUST = True
# Production default (shared across production_game_run and production_goal_run):
# refine DENSIFY_STEP midpoint cuts on split=True camera_trust run boundaries to
# exact 1-frame precision without modifying SHA-pinned camera_trust.py.
# Set HOCKEYVISION_REFINE_TRUST_BOUNDARIES=0 to roll back bit-identically.
DEFAULT_REFINE_TRUST_BOUNDARIES = True


def _viewport_aware_trust_enabled(cli_override: bool | None = None) -> bool:
    if cli_override is not None:
        return bool(cli_override)
    env = os.environ.get("HOCKEYVISION_VIEWPORT_AWARE_TRUST", "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        return True
    if env in ("0", "false", "no", "off"):
        return False
    return bool(DEFAULT_VIEWPORT_AWARE_TRUST)


def _refine_trust_boundaries_enabled(override: bool | None = None) -> bool:
    if override is not None:
        return bool(override)
    env = os.environ.get("HOCKEYVISION_REFINE_TRUST_BOUNDARIES", "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        return True
    if env in ("0", "false", "no", "off"):
        return False
    return bool(DEFAULT_REFINE_TRUST_BOUNDARIES)


def _refine_trust_split_boundaries(
    raw_payload: dict,
    smoothed_payload: dict,
    runs: list[dict],
    *,
    score_frame,
    smooth_kwargs: dict | None = None,
) -> tuple[dict, list[dict]]:
    """Refine ``split=True`` broadcast/non_broadcast boundaries to 1-frame precision.

    ``camera_trust.split_on_change_points`` densifies at ``DENSIFY_STEP`` (3) and
    places the cut at the arithmetic midpoint ``(i0 + i1 + 1) // 2``, which can
    overshoot by 1-2 payload frames into wide broadcast (wiping valid skaters) or
    undershoot into a cutaway. Probing the ``<= 2*(DENSIFY_STEP - 1)`` boundary
    frames with ``score_frame`` and re-invoking ``refine_smoothed(..., reuse_runs)``
    finds the exact transition frame while keeping SHA-pinned ``camera_trust.py``
    and ``trust_payload_valid()`` invariants untouched.
    """
    from deephockeyvision.tracking.camera_trust import (
        COVERED_VETO_MAX,
        DENSIFY_STEP,
        refine_smoothed,
    )

    frames = smoothed_payload.get("frames") or []
    if len(runs) < 2 or not frames:
        return smoothed_payload, runs

    fi_to_idx = {int(f["frame_index"]): i for i, f in enumerate(frames)}
    indexed_runs: list[dict] = []
    for r in runs:
        lo = fi_to_idx.get(int(r["f_lo"]))
        hi = fi_to_idx.get(int(r["f_hi"]))
        if lo is None or hi is None or hi < lo:
            return smoothed_payload, runs
        indexed_runs.append({**r, "lo": lo, "hi": hi})

    max_shift = max(1, int(DENSIFY_STEP) - 1)
    changed = False
    for k in range(len(indexed_runs) - 1):
        ra = indexed_runs[k]
        rb = indexed_runs[k + 1]
        if bool(ra.get("flagged")) == bool(rb.get("flagged")):
            continue
        if not (ra.get("split") or rb.get("split")):
            continue
        if rb["lo"] != ra["hi"] + 1:
            continue

        # Boundary b = rb["lo"]; frames in ra are [ra.lo..b-1], in rb are [b..rb.hi].
        b = rb["lo"]
        left_flagged = bool(ra["flagged"])
        new_b = b

        if not left_flagged:
            # broadcast -> non_broadcast:
            # First check if b (start of non_broadcast) is actually broadcast (cov >= thr)
            shifted = False
            for step in range(max_shift):
                idx = b + step
                if idx >= rb["hi"]:
                    break
                cov = score_frame(idx)
                if cov is not None and cov >= COVERED_VETO_MAX:
                    new_b = idx + 1
                    shifted = True
                else:
                    break
            # Otherwise check if b - 1 (end of broadcast) is actually non_broadcast (cov < thr)
            if not shifted:
                for step in range(1, max_shift + 1):
                    idx = b - step
                    if idx <= ra["lo"]:
                        break
                    cov = score_frame(idx)
                    if cov is not None and cov < COVERED_VETO_MAX:
                        new_b = idx
                    else:
                        break
        else:
            # non_broadcast -> broadcast:
            # First check if b - 1 (end of non_broadcast) is actually broadcast (cov >= thr)
            shifted = False
            for step in range(1, max_shift + 1):
                idx = b - step
                if idx <= ra["lo"]:
                    break
                cov = score_frame(idx)
                if cov is not None and cov >= COVERED_VETO_MAX:
                    new_b = idx
                    shifted = True
                else:
                    break
            # Otherwise check if b (start of broadcast) is actually non_broadcast (cov < thr)
            if not shifted:
                for step in range(max_shift):
                    idx = b + step
                    if idx >= rb["hi"]:
                        break
                    cov = score_frame(idx)
                    if cov is not None and cov < COVERED_VETO_MAX:
                        new_b = idx + 1
                    else:
                        break

        if new_b != b and ra["lo"] <= new_b - 1 and new_b <= rb["hi"]:
            ra["hi"] = new_b - 1
            rb["lo"] = new_b
            changed = True

    if not changed:
        return smoothed_payload, runs

    return refine_smoothed(
        raw_payload,
        smoothed_payload,
        score_frame=score_frame,
        smooth_kwargs=smooth_kwargs,
        reuse_runs=indexed_runs,
    )


def _probe_frame_size(video_path: str | None, clip_id: str, args) -> tuple[int, int] | None:
    override = getattr(args, "video", None)
    path = Path(override) if override and Path(override).exists() else None
    if path is None:
        path = Path(video_path) if video_path else None
    if path is None or not path.exists():
        path = t_config.goal_videos_dir(args.season_start, args.base_directory) / f"{clip_id}.mp4"
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    return (w, h) if w and h else None


def _resolve_trust_segmenter(
    seg: dict,
    clip_id: str,
    season_start: int,
    base_directory: str,
) -> tuple[str, str]:
    """Resolve the feature segmenter checkpoint for camera trust, allowing cross-host paths.

    Uses the recorded checkpoint path when present on this host; otherwise falls
    back to the active production checkpoint and verifies weight equivalence via
    ``model_registry.original_sha256`` (failing closed on any mismatch).
    """
    from deephockeyvision.model_registry import original_sha256
    from deephockeyvision.rink.feature_seg import production_checkpoint
    from deephockeyvision.rink.provenance import sha256_file

    expected_sha = seg.get("sha256")
    expected_orig = original_sha256(expected_sha)
    raw_path = seg.get("path")
    if raw_path and Path(raw_path).is_file():
        candidate = Path(raw_path)
    else:
        candidate = Path(production_checkpoint(season_start, base_directory))
    if not candidate.is_file() or not expected_orig:
        raise RuntimeError(f"{clip_id}: camera trust segmenter SHA mismatch")
    actual_orig = original_sha256(sha256_file(candidate))
    if actual_orig != expected_orig:
        raise RuntimeError(f"{clip_id}: camera trust segmenter SHA mismatch")
    return str(candidate), expected_orig


def _make_trust_scorer(
    smoothed_payload: dict,
    model,
    device: str,
    *,
    video_override: str | None = None,
    capture_cache: dict[str, cv2.VideoCapture] | None = None,
    sub_batch: int = 8,
    agree_workers: int = 4,
    viewport: tuple[int, int, int, int] | None = None,
    viewport_normalize: bool = False,
):
    """Batched per-clip frame-agreement scorer sharing one VideoCapture per video path.

    Preserves exact camera-trust verdicts while avoiding wasted work:
    - skips isolated sub-threshold raw-fail runs (``n < SUSTAINED_MIN_SAMPLES``
      outside any contiguous raw-fail component touching a sustained raw-fail
      run) whose agreement score can never trigger a veto, change-point split,
      or stub absorption;
    - decodes monotonically with sequential ``grab()`` across small gaps
      (<= 64 frames) instead of random seeks;
    - batches feature-seg GPU inference (``sub_batch``) and runs OpenCV
      distance-transform agreement across worker threads.
    """
    from concurrent.futures import ThreadPoolExecutor

    from deephockeyvision.rink.feature_seg import infer as fs_infer
    from deephockeyvision.tracking.camera_trust import (
        AGREE_H,
        AGREE_W,
        DENSIFY_STEP,
        RAW_DISTRUST_MAX,
        SUSTAINED_MIN_SAMPLES,
        frame_agreement,
        mine_state_runs,
        sample_indices,
    )

    video_path = str(video_override) if video_override else str(smoothed_payload["video_path"])
    if capture_cache is not None:
        cap = capture_cache.get(video_path)
        if cap is None or not cap.isOpened():
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise RuntimeError(f"camera trust: cannot open video {video_path}")
            capture_cache[video_path] = cap
        owns_cap = False
    else:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"camera trust: cannot open video {video_path}")
        owns_cap = True

    frames = smoothed_payload["frames"]
    runs = mine_state_runs(frames)
    raw_fail_idx = {idx for idx, r in enumerate(runs) if r.raw_pass < RAW_DISTRUST_MAX}
    eligible_idx = {idx for idx in raw_fail_idx if runs[idx].n >= SUSTAINED_MIN_SAMPLES}
    # Expand across every contiguous raw-fail component touching a sustained run so
    # chained sub-threshold stubs match camera_trust.refine_smoothed() exactly.
    queue_idx = list(eligible_idx)
    while queue_idx:
        cur = queue_idx.pop()
        for nb in (cur - 1, cur + 1):
            if nb in raw_fail_idx and nb not in eligible_idx:
                gap = runs[nb].lo - runs[cur].hi if nb > cur else runs[cur].lo - runs[nb].hi
                if abs(gap) <= 1:
                    eligible_idx.add(nb)
                    queue_idx.append(nb)

    eligible_frame_to_run: dict[int, object] = {}
    initial_indices: list[int] = []
    for idx in sorted(eligible_idx):
        r = runs[idx]
        for j in range(r.lo, r.hi + 1):
            eligible_frame_to_run[j] = r
        initial_indices.extend(sample_indices(r))

    cache: dict[int, float | None] = {}
    cur_pos: int | None = None

    def _decode_frame(target_fi: int) -> np.ndarray:
        nonlocal cur_pos
        if cur_pos is not None and 0 <= target_fi - cur_pos <= 64:
            for _ in range(target_fi - cur_pos):
                if not cap.grab():
                    raise RuntimeError(f"camera trust: failed to decode frame {target_fi}")
        elif cur_pos != target_fi:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_fi)
        ok, img = cap.read()
        if not ok:
            raise RuntimeError(f"camera trust: failed to decode frame {target_fi}")
        cur_pos = target_fi + 1
        if viewport is not None and viewport_normalize:
            from deephockeyvision.tracking.viewport_crop import (
                crop_and_resize_to_frame,
                scale_viewport,
            )

            vp_img = scale_viewport(viewport, AGREE_W, AGREE_H, img.shape[1], img.shape[0])
            return crop_and_resize_to_frame(
                img, vp_img, fs_infer.TRAIN_W, fs_infer.TRAIN_H, interpolation=cv2.INTER_AREA
            )
        return cv2.resize(img, (AGREE_W, AGREE_H))

    def _clean_and_agree(pred, idx: int) -> float | None:
        masks = fs_infer.clean_masks(pred["masks"])
        if viewport is None:
            return frame_agreement(masks, frames[idx]["camera"])["model_covered"]
        from deephockeyvision.tracking.viewport_crop import (
            frame_agreement_in_viewport,
            unmap_masks_to_full_frame,
        )

        if viewport_normalize:
            masks = unmap_masks_to_full_frame(masks, viewport, AGREE_W, AGREE_H)
        return frame_agreement_in_viewport(masks, frames[idx]["camera"], viewport)["model_covered"]

    def _score_batch(indices: list[int]) -> None:
        import queue
        import threading

        needed = sorted({i for i in indices if 0 <= i < len(frames) and i not in cache})
        if not needed:
            return
        to_decode: list[int] = []
        for i in needed:
            if not frames[i].get("camera"):
                cache[i] = None
            else:
                to_decode.append(i)
        if not to_decode:
            return

        # Small batches run inline; larger batches pipeline decode -> GPU -> agreement threads.
        if len(to_decode) <= sub_batch:
            imgs = [_decode_frame(int(frames[i]["frame_index"])) for i in to_decode]
            preds = fs_infer.predict_frames(model, imgs, device=device, clean=False, sub_batch=sub_batch)
            if agree_workers > 1 and len(to_decode) >= 2:
                with ThreadPoolExecutor(max_workers=min(agree_workers, len(to_decode))) as pool:
                    covs = list(pool.map(_clean_and_agree, preds, to_decode))
            else:
                covs = [_clean_and_agree(p, i) for p, i in zip(preds, to_decode)]
            for i, cov in zip(to_decode, covs):
                cache[i] = cov
            return

        q: queue.Queue = queue.Queue(maxsize=2)
        decode_err: list[BaseException] = []

        def _producer() -> None:
            try:
                for start in range(0, len(to_decode), sub_batch):
                    chunk_idx = to_decode[start : start + sub_batch]
                    chunk_imgs = [_decode_frame(int(frames[i]["frame_index"])) for i in chunk_idx]
                    q.put((chunk_idx, chunk_imgs))
            except BaseException as exc:  # noqa: BLE001
                decode_err.append(exc)
            finally:
                q.put(None)

        prod = threading.Thread(target=_producer, daemon=True)
        prod.start()
        futures: list[tuple[int, object]] = []
        with ThreadPoolExecutor(max_workers=max(1, agree_workers)) as pool:
            while True:
                item = q.get()
                if item is None:
                    break
                chunk_idx, chunk_imgs = item
                preds = fs_infer.predict_frames(
                    model, chunk_imgs, device=device, clean=False, sub_batch=sub_batch
                )
                for pred, idx in zip(preds, chunk_idx):
                    futures.append((idx, pool.submit(_clean_and_agree, pred, idx)))
            prod.join()
            if decode_err:
                raise decode_err[0]
            for idx, fut in futures:
                cache[idx] = fut.result()

    # Pre-score all eligible initial run samples in one batched monotonic pass.
    if initial_indices:
        _score_batch(initial_indices)

    def score(i: int):
        if i in cache:
            return cache[i]
        run = eligible_frame_to_run.get(i)
        if run is None:
            # Isolated sub-threshold run: cannot be vetoed, split, or absorbed.
            # If the payload is tiny/synthetic (no sustained runs at all, e.g. unit test),
            # score directly only when the caller calls score(i) outside refine_smoothed.
            if not eligible_frame_to_run and len(frames) < SUSTAINED_MIN_SAMPLES:
                _score_batch([i])
                return cache[i]
            cache[i] = None
            return None
        if run.n >= SUSTAINED_MIN_SAMPLES:
            # Densification loop hit for this run: batch-score the entire densify grid once.
            grid = list(range(run.lo, run.hi + 1, DENSIFY_STEP))
            grid.append(i)
            _score_batch(grid)
        else:
            _score_batch([i])
        return cache[i]

    score.close = cap.release if owns_cap else (lambda: None)
    return score


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--clips", default=None)
    parser.add_argument("--clips-file", default=None)
    parser.add_argument("--fast", action="store_true", help="The frozen 12-clip fast set.")
    parser.add_argument("--all", action="store_true", help="Every clip JSON in --batch-dir.")
    parser.add_argument("--no-game-lock", action="store_true", help="Per-clip centers only (skip pass 1).")
    parser.add_argument("--season-start", type=int, default=t_config.DEFAULT_SEASON_START)
    parser.add_argument("--base-directory", default=str(t_config.DEFAULT_BASE_DIRECTORY))
    parser.add_argument("--video", default=None,
                        help="Optional broadcast video path override for frame probing and camera trust.")
    parser.add_argument("--camera-trust", action="store_true",
                        help="Apply the non-broadcast run guard before publishing cameras.")
    vp_group = parser.add_mutually_exclusive_group()
    vp_group.add_argument("--viewport-aware-trust", dest="viewport_aware_trust",
                          action="store_true", default=None,
                          help="Scope camera-trust agreement to the active broadcast viewport on bordered recordings.")
    vp_group.add_argument("--no-viewport-aware-trust", dest="viewport_aware_trust",
                          action="store_false",
                          help="Disable viewport-aware camera-trust agreement (rollback to full-frame agreement).")
    parser.add_argument("--viewport-normalize", dest="viewport_normalize",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="Normalize bordered broadcast viewports before HRNet trust scoring (--no-viewport-normalize rolls back).")
    parser.add_argument("--viewport", default=None,
                        help="Optional explicit 960x540 viewport 'x0,y0,x1,y1' or 'fullscreen' (skips video probe).")
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args(argv)
    from deephockeyvision.tracking.viewport_crop import parse_viewport_arg, viewport_normalize_enabled

    use_viewport_aware = _viewport_aware_trust_enabled(args.viewport_aware_trust)
    use_viewport_normalize = viewport_normalize_enabled(args.viewport_normalize)
    vp_specified, explicit_viewport = parse_viewport_arg(args.viewport)

    batch_dir = Path(args.batch_dir)
    if args.clips:
        clip_ids = [c.strip() for c in args.clips.split(",") if c.strip()]
    elif args.clips_file:
        clip_ids = [ln.strip() for ln in Path(args.clips_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    elif args.fast:
        clip_ids = json.loads(FAST_SET_PATH.read_text(encoding="utf-8"))["clips"]
    elif args.all:
        clip_ids = sorted(p.stem for p in batch_dir.glob("*.json"))
    else:
        raise SystemExit("provide --clips, --clips-file, --fast, or --all")

    cfg = CameraSmoothP1Config()
    trust_models: dict[tuple[str, str], object] = {}
    resolved_segmenters: dict[tuple[str, str], tuple[str, str]] = {}
    capture_cache: dict[str, cv2.VideoCapture] = {}
    viewport_cache: dict[str, tuple[int, int, int, int] | None] = {}

    # Group by game and process one game at a time. The mount lock (pass 1) is
    # game-local, so this is semantics-identical to loading everything -- but
    # memory stays bounded by one game's clips, which is what lets a corpus-scale
    # run (~8k clips) smooth itself without holding 8k payloads in RAM.
    games: dict[str, list[str]] = defaultdict(list)
    for clip_id in clip_ids:
        games[clip_id.split("_")[0]].append(clip_id)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    done = 0
    unsmoothed = 0  # requested clips that produced NO smoothed artifact
    total = sum(len(v) for v in games.values())
    try:
        for game_id in sorted(games):
            payloads: dict[str, dict] = {}
            for clip_id in games[game_id]:
                path = batch_dir / f"{clip_id}.json"
                if not path.exists():
                    print(f"[smooth] {clip_id} skipped (no batch json)", flush=True)
                    unsmoothed += 1
                    continue
                payload = read_json(path)
                if "frame_size" not in payload or payload["frame_size"] is None:
                    size = _probe_frame_size(payload.get("video_path"), clip_id, args)
                    if size is None:
                        print(f"[smooth] {clip_id} skipped (no frame size / video)", flush=True)
                        unsmoothed += 1
                        continue
                    payload["frame_size"] = list(size)
                payloads[clip_id] = payload

            # Pass 1: per-clip consensus centers -> this game's weighted median (the lock).
            game_center: tuple[float, float, float] | None = None
            inconsistent: set[str] = set()
            if not args.no_game_lock:
                rows: list[tuple[np.ndarray, float]] = []
                for clip_id, payload in payloads.items():
                    est = estimate_clip_center(payload, cfg)
                    if est is not None:
                        center, n_good, diag = est
                        residual = diag.get("center_consensus_residual_px")
                        if residual is not None and residual > cfg.mount_consistent_max_px:
                            inconsistent.add(clip_id)  # no single mount fits: don't rescue, don't pollute the game lock
                        else:
                            rows.append((np.asarray(center, dtype=float), float(n_good)))
                        print(
                            f"[smooth] center {clip_id} {['%.0f' % v for v in center]} "
                            f"({diag.get('center_source')}, res={residual}"
                            f"{', MOUNT-INCONSISTENT' if clip_id in inconsistent else ''})",
                            flush=True,
                        )
                if rows:
                    centers = np.stack([c for c, _ in rows])
                    weights = np.asarray([w for _, w in rows], dtype=float)
                    order = np.argsort(centers, axis=0)
                    # weighted component-wise median
                    med = []
                    for k in range(3):
                        idx = order[:, k]
                        cum = np.cumsum(weights[idx])
                        med.append(float(centers[idx, k][int(np.searchsorted(cum, cum[-1] / 2.0))]))
                    game_center = (med[0], med[1], med[2])

            for clip_id, payload in payloads.items():
                override = None if clip_id in inconsistent else game_center
                refit_cache: dict = {}
                try:
                    result = smooth_cameras_p1(
                        payload,
                        cfg,
                        center_override=override,
                        mount_inconsistent=clip_id in inconsistent,
                        refit_cache=refit_cache,
                    )
                except (ValueError, KeyError) as exc:
                    print(f"[smooth] {clip_id} FAILED: {exc}", flush=True)
                    unsmoothed += 1
                    continue
                smoothed = result.reproject_payload(payload)
                raw_provenance = payload.get("camera_provenance")
                if not is_valid_stamp(raw_provenance):
                    raise RuntimeError(
                        f"{clip_id}: raw camera payload has no valid camera provenance; "
                        "re-run rink.batch_process before production smoothing"
                    )
                smoothed["camera_smooth"]["provenance"] = camera_smoother_provenance(
                    source_camera_fingerprint=raw_provenance["fingerprint"],
                    config=asdict(cfg),
                    game_lock=not args.no_game_lock,
                    game_lock_members=sorted(payloads),
                )
                trust_note = ""
                if args.camera_trust:
                    from deephockeyvision.rink.feature_seg import infer as fs_infer
                    from deephockeyvision.tracking.camera_trust import (
                        production_trust_config, refine_smoothed,
                    )

                    # Agreement must use the same segmenter weights as the raw solve.
                    seg = raw_provenance["feature_seg"]
                    seg_cache_key = (str(seg.get("path") or ""), str(seg.get("sha256") or ""))
                    if seg_cache_key not in resolved_segmenters:
                        resolved_segmenters[seg_cache_key] = _resolve_trust_segmenter(
                            seg, clip_id, args.season_start, args.base_directory
                        )
                    model_path, orig_sha = resolved_segmenters[seg_cache_key]
                    model_key = (model_path, orig_sha)
                    if model_key not in trust_models:
                        trust_models[model_key] = fs_infer.load(model_path, device=args.device)
                    trust_viewport: tuple[int, int, int, int] | None = None
                    if use_viewport_aware:
                        video_key = str(args.video) if args.video else str(smoothed["video_path"])
                        if vp_specified:
                            viewport_cache[video_key] = explicit_viewport
                        elif video_key not in viewport_cache:
                            from deephockeyvision.tracking.viewport_crop import detect_active_viewport

                            cap = capture_cache.get(video_key)
                            if cap is None or not cap.isOpened():
                                cap = cv2.VideoCapture(video_key)
                                if cap.isOpened():
                                    capture_cache[video_key] = cap
                            probe_fis: list[int] = []
                            for pl in payloads.values():
                                pl_vp = str(args.video) if args.video else str(pl.get("video_path") or "")
                                if pl_vp != video_key:
                                    continue
                                fs = pl.get("frames") or []
                                if not fs:
                                    continue
                                probe_fis.append(int(fs[0]["frame_index"]))
                                probe_fis.append(int(fs[len(fs) // 2]["frame_index"]))
                                probe_fis.append(int(fs[-1]["frame_index"]))
                            vp_box = detect_active_viewport(cap, probe_fis) if cap is not None and cap.isOpened() else None
                            viewport_cache[video_key] = vp_box
                            print(
                                f"[smooth] viewport {Path(video_key).name}: "
                                f"{vp_box if vp_box is not None else 'fullscreen'}",
                                flush=True,
                            )
                        trust_viewport = viewport_cache.get(video_key)
                    score = _make_trust_scorer(
                        smoothed,
                        trust_models[model_key],
                        args.device,
                        video_override=args.video,
                        capture_cache=capture_cache,
                        viewport=trust_viewport,
                        viewport_normalize=use_viewport_normalize,
                    )
                    try:
                        trust_smooth_kwargs = {
                            "config": cfg,
                            "center_override": override,
                            "mount_inconsistent": clip_id in inconsistent,
                            "pass1_result": result,
                            "refit_cache": refit_cache,
                        }
                        smoothed, _runs = refine_smoothed(
                            payload,
                            smoothed,
                            score_frame=score,
                            smooth_kwargs=trust_smooth_kwargs,
                        )
                        if _refine_trust_boundaries_enabled() and _runs:
                            smoothed, _runs = _refine_trust_split_boundaries(
                                payload,
                                smoothed,
                                _runs,
                                score_frame=score,
                                smooth_kwargs=trust_smooth_kwargs,
                            )
                    finally:
                        score.close()
                    smoothed["camera_smooth"]["provenance"] = camera_smoother_provenance(
                        source_camera_fingerprint=raw_provenance["fingerprint"],
                        config={**asdict(cfg), "camera_trust": production_trust_config()},
                        game_lock=not args.no_game_lock,
                        game_lock_members=sorted(payloads),
                    )
                    n_flag = int((smoothed.get("camera_trust_stage") or {}).get("n_flagged_frames", 0))
                    trust_note = f" non_broadcast={n_flag}"
                write_json(out_dir / f"{clip_id}.json", smoothed)
                d = result.diagnostics
                done += 1
                print(
                    f"[smooth] {done}/{total} {clip_id} raw_gate={d['n_raw_gate']} solves={d['n_solves']} "
                    f"kept={d['n_obs_kept']} trusted={d['n_trusted']} rescued={d['n_rescued']} "
                    f"refit_p50={d['refit_res_p50_px']}px{trust_note} ({time.time() - t0:.0f}s)",
                    flush=True,
                )
    finally:
        for cap in capture_cache.values():
            cap.release()
    if unsmoothed:
        print(f"[smooth] WARNING: {unsmoothed}/{total} requested clip(s) produced no smoothed output")
    print(f"[smooth] wrote {done} clips to {out_dir}")
    return 1 if unsmoothed else 0


if __name__ == "__main__":
    sys.exit(main())
