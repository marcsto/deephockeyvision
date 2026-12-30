"""One inference per requested frame, shared by production consumers.

Sampling grids are unioned, never approximated by a neighbouring timestamp.
Each atomic artifact pins source metadata, detector recipe, preprocessing and
every result. Readers fail closed on missing frames or changed provenance.
"""
from __future__ import annotations

import copy
import json
import math
import os
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from deephockeyvision.detection.person_detector import (
    load_person_detector,
    model_reference,
    unmap_person_boxes,
)
from deephockeyvision.rink.provenance import stamp, is_valid_stamp, sha256_file
from deephockeyvision.video.trimmed_recording import trim_reference
from deephockeyvision.device import default_device

CONTRACT = "shared_person_boxes_v1"

# Promoted 2026-12-12 (Tier A auto-promote, shared with production_goal_run):
# async decode prefetch + handle reuse (HOCKEYVISION_FAST_SHARED_CACHE=0 rolls back).
DEFAULT_FAST_SHARED_CACHE = True
_FAST_SHARED_CACHE_ENV = "HOCKEYVISION_FAST_SHARED_CACHE"
_DETECT_BATCH_SIZE = 8

# Production defaults (2026-12-15, shared across production_game_run and
# production_goal_run):
# - Stage-1 viewport-normalized person detection on bordered/windowed recordings
#   (fullscreen videos take the exact existing native path for 0-diff parity;
#   HOCKEYVISION_VIEWPORT_PERSON_DETECT=0 rolls back).
# - Single-pass RT-DETR low-confidence [0.25, 0.50) candidate sidecar emission
#   into compact binary <seg>.low_conf.npz (+0.0 MB on detections/*.json,
#   ~11.4 MB/game compressed; HOCKEYVISION_LOW_CONF_CACHE=0 rolls back).
DEFAULT_VIEWPORT_PERSON_DETECT = True
_VIEWPORT_PERSON_DETECT_ENV = "HOCKEYVISION_VIEWPORT_PERSON_DETECT"
DEFAULT_LOW_CONF_CACHE = True
_LOW_CONF_CACHE_ENV = "HOCKEYVISION_LOW_CONF_CACHE"
LOW_CONF_THRESHOLD = 0.25
# Geometric crowd-pruning bounds (viewport-relative) for Stage-1 low-conf sidecar:
# 99.5%+ of real on-ice tracked skaters have height >= 0.062*H and y_bot >= 0.229*H;
# using 0.055 / 0.22 keeps fallen/far-boards skaters while discarding upper-stand crowd boxes.
LOW_CONF_MIN_HEIGHT_FRAC = 0.055
LOW_CONF_MIN_Y_BOT_FRAC = 0.22
LOW_CONF_PRIMARY_DUP_IOU = 0.65

# Single-entry in-memory handoff for adjacent overlapping segment boundary frames
# so ensure_cache never adds transient keys to the stamped JSON payload.
_LAST_LOW_CONF_CACHE: tuple[str, dict[int, list[list]]] | None = None


def low_conf_sidecar_path(cache_path: str | Path) -> Path:
    """Return the compact binary ``.low_conf.npz`` sidecar path beside ``cache_path``."""
    return Path(cache_path).with_suffix(".low_conf.npz")


def save_low_conf_sidecar(
    cache_path: str | Path,
    lc_by_frame: dict[int, list[list]],
    *,
    width: int,
    height: int,
    cache_fingerprint: str = "",
) -> Path:
    """Atomically write ``[x1, y1, x2, y2, conf]`` low-conf boxes to a compressed NPZ sidecar."""
    sidecar = low_conf_sidecar_path(cache_path)
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    fis: list[int] = []
    offs: list[int] = [0]
    boxes_list: list[list[int]] = []
    confs_list: list[int] = []
    for fi in sorted(lc_by_frame):
        rows = lc_by_frame[fi]
        if not rows:
            continue
        fis.append(int(fi))
        for r in rows:
            boxes_list.append([int(r[0]), int(r[1]), int(r[2]), int(r[3])])
            c_q = max(0, min(255, int(round(float(r[4]) * 255.0))))
            confs_list.append(c_q)
        offs.append(len(boxes_list))
    boxes_arr = (
        np.asarray(boxes_list, dtype=np.int16).reshape(-1, 4)
        if boxes_list
        else np.empty((0, 4), dtype=np.int16)
    )
    confs_arr = np.asarray(confs_list, dtype=np.uint8)
    tmp = sidecar.with_suffix(f".{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as fh:
            np.savez_compressed(
                fh,
                width=np.int32(int(width)),
                height=np.int32(int(height)),
                cache_fingerprint=np.asarray(str(cache_fingerprint)),
                frame_indices=np.asarray(fis, dtype=np.int32),
                offsets=np.asarray(offs, dtype=np.int32),
                boxes=boxes_arr,
                confs=confs_arr,
            )
        os.replace(tmp, sidecar)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return sidecar


def load_low_conf_sidecar(
    cache_path: str | Path,
    indices: list[int] | set[int] | None = None,
    *,
    width: int | None = None,
    height: int | None = None,
    compact: bool = True,
    expected_fingerprint: str | None = None,
) -> dict[int, list]:
    """Load scaled low-conf boxes from ``<cache>.low_conf.npz`` without parsing the JSON cache."""
    sidecar = low_conf_sidecar_path(cache_path)
    if not sidecar.is_file():
        return {}
    wanted = {int(i) for i in indices} if indices is not None else None
    try:
        with np.load(sidecar, allow_pickle=False) as z:
            if expected_fingerprint:
                stored_fp = str(z["cache_fingerprint"].item()) if "cache_fingerprint" in z else ""
                if stored_fp and stored_fp != expected_fingerprint:
                    return {}
            src_w = float(z["width"].item())
            src_h = float(z["height"].item())
            fis = z["frame_indices"]
            offs = z["offsets"]
            boxes = z["boxes"]
            confs = z["confs"]
    except (OSError, ValueError, KeyError):
        return {}
    if len(fis) == 0:
        return {}
    sx = float(width or src_w) / max(src_w, 1.0)
    sy = float(height or src_h) / max(src_h, 1.0)
    boxes_f = boxes.astype(np.float32)
    if abs(sx - 1.0) >= 1e-9 or abs(sy - 1.0) >= 1e-9:
        boxes_f[:, 0] *= sx
        boxes_f[:, 2] *= sx
        boxes_f[:, 1] *= sy
        boxes_f[:, 3] *= sy
    confs_f = confs.astype(np.float32) * (1.0 / 255.0)

    out: dict[int, list] = {}
    fis_list = fis.tolist()
    offs_list = offs.tolist()
    boxes_list = boxes_f.tolist()
    confs_list = confs_f.tolist()
    for idx, fi in enumerate(fis_list):
        if wanted is not None and fi not in wanted:
            continue
        s, e = offs_list[idx], offs_list[idx + 1]
        if e <= s:
            continue
        if compact:
            out[fi] = [
                [boxes_list[k][0], boxes_list[k][1], boxes_list[k][2], boxes_list[k][3], confs_list[k]]
                for k in range(s, e)
            ]
        else:
            out[fi] = [
                {"bbox": boxes_list[k], "conf": confs_list[k]}
                for k in range(s, e)
            ]
    return out


def fast_shared_cache_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether async decode prefetch / shared-handle fast path is active."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_FAST_SHARED_CACHE_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_FAST_SHARED_CACHE)


def viewport_person_detect_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether Stage-1 viewport-normalized person detection is active."""
    if explicit is not None:
        return bool(explicit)
    from deephockeyvision.tracking.viewport_crop import viewport_normalize_enabled

    if not viewport_normalize_enabled():
        return False
    raw = os.environ.get(_VIEWPORT_PERSON_DETECT_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_VIEWPORT_PERSON_DETECT)


def low_conf_cache_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether single-pass RT-DETR low-conf detections are emitted to cache."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_LOW_CONF_CACHE_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_LOW_CONF_CACHE)


def detect_viewport_native_for_video(
    video: str | Path,
    *,
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    """Detect static borders once and scale to native ``(width, height)`` pixels."""
    from deephockeyvision.tracking.viewport_crop import (
        AGREE_H,
        AGREE_W,
        detect_viewport_for_video,
        scale_viewport,
    )

    vp960 = detect_viewport_for_video(video)
    if vp960 is None:
        return None
    return scale_viewport(vp960, AGREE_W, AGREE_H, int(width), int(height))


def video_reference(video):
    path = Path(video).resolve()
    managed = trim_reference(path)
    if managed:
        return managed
    stat = path.stat()
    ref = {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if path.suffix.lower() == ".m3u8":
        # A manifest can stay unchanged while its transport-stream files change.
        ref["manifest_sha256"] = sha256_file(path)
        refs = []
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if line and not line.startswith("#"):
                part = path.parent / line
                s = part.stat()
                refs.append([line, s.st_size, s.st_mtime_ns])
        ref["segments"] = refs
    return ref


def video_info(video):
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise FileNotFoundError(video)
        return {"source_fps": float(cap.get(cv2.CAP_PROP_FPS)) or 60.,
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    finally:
        cap.release()


def frame_grid(window, fps, stride, *, phase=0, count=None):
    lo = max(0, math.ceil(float(window[0]) * fps - 1e-8))
    hi = math.floor(float(window[1]) * fps + 1e-8)
    if count and count > 0:
        hi = min(hi, count - 1)
    lo += (phase - lo) % stride
    return list(range(lo, hi + 1, stride))


def read_cache(path, video, model, *, video_ref: dict | None = None):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not is_valid_stamp(payload) or payload.get("contract") != CONTRACT:
        raise ValueError(f"invalid detection cache: {path}")
    expected_video = video_ref if video_ref is not None else video_reference(video)
    if payload["video"] != expected_video or payload["detector"] != model_reference(model):
        raise ValueError(f"stale detection cache: {path}")
    return payload


def rows_for(payload, indices, *, width=None, height=None):
    by_index = {int(r["frame_index"]): r for r in payload["frames"]}
    missing = set(indices) - by_index.keys()
    if missing:
        raise ValueError(f"detection cache missing {len(missing)} exact frames, e.g. {sorted(missing)[:4]}")
    rows = copy.deepcopy([by_index[i] for i in indices])
    sx = (width or payload["width"]) / payload["width"]
    sy = (height or payload["height"]) / payload["height"]
    for row in rows:
        for d in row["detections"]:
            d["bbox"] = [v * s for v, s in zip(d["bbox"], (sx, sy, sx, sy))]
        if "low_conf_detections" in row:
            scaled_lc = []
            for d in row["low_conf_detections"]:
                if isinstance(d, dict):
                    d["bbox"] = [v * s for v, s in zip(d["bbox"], (sx, sy, sx, sy))]
                    scaled_lc.append(d)
                else:
                    scaled_lc.append([d[0] * sx, d[1] * sy, d[2] * sx, d[3] * sy, d[4]])
            row["low_conf_detections"] = scaled_lc
    return rows


def low_conf_rows_for(
    payload: dict,
    indices: list[int] | set[int] | None = None,
    *,
    width: int | None = None,
    height: int | None = None,
    compact: bool = False,
) -> dict[int, list]:
    """Return ``{frame_index: [scaled low_conf dets]}`` from a shared cache.

    Supports both compact 5-element ``[x1, y1, x2, y2, conf]`` arrays and legacy
    ``{"bbox": [...], "conf": ...}`` dicts. Backward-compatible with pre-low-conf
    ``shared_person_boxes_v1`` caches (missing entries are simply omitted).
    """
    frames = payload.get("frames") or ()
    wanted = {int(i) for i in indices} if indices is not None else None
    src_w = float(payload.get("width") or width or 1.0)
    src_h = float(payload.get("height") or height or 1.0)
    sx = float(width or src_w) / src_w
    sy = float(height or src_h) / src_h
    same_scale = abs(sx - 1.0) < 1e-9 and abs(sy - 1.0) < 1e-9
    out: dict[int, list] = {}
    for r in frames:
        fi = int(r["frame_index"])
        if wanted is not None and fi not in wanted:
            continue
        lc = r.get("low_conf_detections")
        if not lc:
            continue
        if compact:
            if same_scale:
                items = [
                    [float(d["bbox"][0]), float(d["bbox"][1]), float(d["bbox"][2]), float(d["bbox"][3]), float(d["conf"])]
                    if isinstance(d, dict)
                    else d
                    for d in lc
                ]
            else:
                items = [
                    [float(d["bbox"][0]) * sx, float(d["bbox"][1]) * sy, float(d["bbox"][2]) * sx, float(d["bbox"][3]) * sy, float(d["conf"])]
                    if isinstance(d, dict)
                    else [float(d[0]) * sx, float(d[1]) * sy, float(d[2]) * sx, float(d[3]) * sy, float(d[4])]
                    for d in lc
                ]
        else:
            items = []
            for d in lc:
                if isinstance(d, dict):
                    b = d["bbox"]
                    c = float(d["conf"])
                else:
                    b = d[:4]
                    c = float(d[4])
                items.append(
                    {
                        "bbox": [float(b[0]) * sx, float(b[1]) * sy, float(b[2]) * sx, float(b[3]) * sy],
                        "conf": c,
                    }
                )
        if items:
            out[fi] = items
    return out


def _box_iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = a[0] if a[0] > b[0] else b[0]
    iy1 = a[1] if a[1] > b[1] else b[1]
    ix2 = a[2] if a[2] < b[2] else b[2]
    iy2 = a[3] if a[3] < b[3] else b[3]
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max((a[2] - a[0]) * (a[3] - a[1]), 0.0)
    area_b = max((b[2] - b[0]) * (b[3] - b[1]), 0.0)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def _compact_low_conf(
    boxes: list[dict],
    primary_boxes: list[dict] | None = None,
    *,
    viewport_y0: float = 0.0,
    viewport_h: float | None = None,
    min_height_frac: float = LOW_CONF_MIN_HEIGHT_FRAC,
    min_y_bot_frac: float = LOW_CONF_MIN_Y_BOT_FRAC,
    primary_dup_iou: float = LOW_CONF_PRIMARY_DUP_IOU,
) -> list[list]:
    """Filter obvious upper-stand/duplicate low-conf boxes and pack as ``[x1, y1, x2, y2, conf]``."""
    pboxes = [
        (float(p["bbox"][0]), float(p["bbox"][1]), float(p["bbox"][2]), float(p["bbox"][3]))
        for p in (primary_boxes or ())
        if p.get("bbox") and len(p["bbox"]) == 4
    ]
    min_bh = (viewport_h * min_height_frac) if (viewport_h and viewport_h > 0.0 and min_height_frac > 0.0) else 0.0
    min_y2 = (viewport_y0 + viewport_h * min_y_bot_frac) if (viewport_h and viewport_h > 0.0 and min_y_bot_frac > 0.0) else -1e9
    out: list[list] = []
    for d in boxes:
        b = d["bbox"]
        x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        if (y2 - y1) < min_bh or y2 < min_y2:
            continue
        if pboxes and primary_dup_iou < 1.0:
            bt = (x1, y1, x2, y2)
            if any(_box_iou_xyxy(bt, pb) >= primary_dup_iou for pb in pboxes):
                continue
        out.append([int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)), round(float(d["conf"]), 2)])
    return out


def ensure_cache(path, video, model, indices, *, device=None, model_cache_dir=None, detector=None,
                 previous_cache=None, cap=None, cap_pos: list[int] | None = None,
                 info: dict | None = None, video_ref: dict | None = None,
                 on_frame: Callable[[int, np.ndarray], None] | None = None,
                 fast_cache: bool | None = None,
                 viewport_normalize: bool | None = None,
                 viewport_native: tuple[int, int, int, int] | None = None,
                 viewport_resolved: bool = False,
                 low_conf_cache: bool | None = None,
                 low_conf_threshold: float = LOW_CONF_THRESHOLD):
    device = device or default_device()
    path, video = Path(path), Path(video)
    indices = sorted(set(indices))
    if not indices:
        raise ValueError("cannot produce an empty detection cache")
    use_fast = fast_shared_cache_enabled(fast_cache)
    use_vp = viewport_person_detect_enabled(viewport_normalize)
    use_lc = low_conf_cache_enabled(low_conf_cache)
    info = dict(info) if info is not None else video_info(video)
    vref = video_ref if video_ref is not None else video_reference(video)
    vp_nat: tuple[int, int, int, int] | None = None
    if use_vp:
        if viewport_resolved:
            vp_nat = tuple(int(v) for v in viewport_native) if viewport_native is not None else None
        elif viewport_native is not None:
            vp_nat = tuple(int(v) for v in viewport_native)
        else:
            vp_nat = detect_viewport_native_for_video(
                video, width=int(info["width"]), height=int(info["height"])
            )
    expected_vp_list = list(vp_nat) if vp_nat is not None else None
    try:
        payload = read_cache(path, video, model, video_ref=vref)
        if payload.get("viewport_native") != expected_vp_list:
            raise ValueError("viewport_native mismatch")
    except (OSError, ValueError, KeyError):
        payload = {"contract": CONTRACT, "video": vref,
                   "detector": model_reference(model), **info,
                   "preprocess": "native_bgr", "frames": [], "inferred_frames": 0,
                   "detector_seconds": 0., "decode_seconds": 0.}
        if expected_vp_list is not None:
            payload["viewport_native"] = expected_vp_list
    present = {r["frame_index"] for r in payload["frames"]}
    global _LAST_LOW_CONF_CACHE
    lc_by_frame: dict[int, list[list]] = {}
    if use_lc:
        existing_fp = str(payload.get("fingerprint") or "")
        if existing_fp and low_conf_sidecar_path(path).is_file():
            lc_by_frame = load_low_conf_sidecar(
                path, present, compact=True, expected_fingerprint=existing_fp
            )
    # Adjacent full-game segment padding can overlap. Reuse those exact rows
    # as well; only the previous segment is retained in memory.
    if (previous_cache is not None and is_valid_stamp(previous_cache)
            and previous_cache["video"] == payload["video"]
            and previous_cache["detector"] == payload["detector"]
            and previous_cache.get("viewport_native") == expected_vp_list):
        wanted = set(indices)
        reused = [copy.deepcopy(r) for r in previous_cache["frames"]
                  if r["frame_index"] in wanted and r["frame_index"] not in present]
        payload["frames"].extend(reused)
        present.update(r["frame_index"] for r in reused)
        if use_lc and reused and _LAST_LOW_CONF_CACHE is not None:
            prev_fp = str(previous_cache.get("fingerprint") or "")
            if prev_fp and _LAST_LOW_CONF_CACHE[0] == prev_fp:
                prev_lc = _LAST_LOW_CONF_CACHE[1]
                for r in reused:
                    rfi = int(r["frame_index"])
                    if rfi in prev_lc and rfi not in lc_by_frame:
                        lc_by_frame[rfi] = prev_lc[rfi]
    missing = [i for i in indices if i not in present]
    if not missing and is_valid_stamp(payload):
        if use_lc and not low_conf_sidecar_path(path).is_file():
            # Cache JSON already valid, but binary low-conf sidecar was not yet generated;
            # fall through only if caller explicitly wants low-conf sidecar populated.
            missing = list(indices)
            payload["frames"] = []
            present = set()
            lc_by_frame = {}
        else:
            if use_lc and lc_by_frame:
                _LAST_LOW_CONF_CACHE = (str(payload.get("fingerprint") or ""), lc_by_frame)
            return payload
    detector = detector or load_person_detector(model, model_cache_dir=model_cache_dir, device=device)

    own_cap = cap is None
    if own_cap:
        cap = cv2.VideoCapture(str(video))
        position = -1
    else:
        position = int(cap_pos[0]) if (cap_pos is not None and len(cap_pos) > 0) else -1

    is_cuda = str(device).startswith("cuda")

    def _run_batch(batch_frames: list[np.ndarray], batch_ids: list[int]) -> None:
        if not batch_frames:
            return
        infer_frames = batch_frames
        if vp_nat is not None:
            x0, y0, x1, y1 = vp_nat
            infer_frames = [np.ascontiguousarray(f[y0:y1, x0:x1]) for f in batch_frames]
        if is_cuda:
            import torch
            torch.cuda.synchronize()
        t = time.perf_counter()
        if use_lc and hasattr(detector, "predict_people_with_low_conf"):
            predictions, low_preds = detector.predict_people_with_low_conf(
                infer_frames, low_conf_threshold=low_conf_threshold
            )
        else:
            predictions = detector.predict_people(infer_frames)
            low_preds = None
        if is_cuda:
            import torch
            torch.cuda.synchronize()
        payload["detector_seconds"] += time.perf_counter() - t
        full_w, full_h = int(info["width"]), int(info["height"])
        if vp_nat is not None:
            predictions = [unmap_person_boxes(b, vp_nat, full_w, full_h) for b in predictions]
            if low_preds is not None:
                low_preds = [unmap_person_boxes(b, vp_nat, full_w, full_h) for b in low_preds]
        if low_preds is not None:
            vp_y0 = float(vp_nat[1]) if vp_nat is not None else 0.0
            vp_h = float(vp_nat[3] - vp_nat[1]) if vp_nat is not None else float(full_h)
            for i, boxes, lc_boxes in zip(batch_ids, predictions, low_preds, strict=True):
                payload["frames"].append({"frame_index": i, "video_time_sec": i / info["source_fps"],
                                          "detections": boxes})
                if lc_boxes:
                    packed_lc = _compact_low_conf(
                        lc_boxes,
                        boxes,
                        viewport_y0=vp_y0,
                        viewport_h=vp_h,
                    )
                    if packed_lc:
                        lc_by_frame[int(i)] = packed_lc
        else:
            for i, boxes in zip(batch_ids, predictions, strict=True):
                payload["frames"].append({"frame_index": i, "video_time_sec": i / info["source_fps"],
                                          "detections": boxes})
        payload["inferred_frames"] += len(batch_frames)
        if payload["inferred_frames"] % 2048 == 0:
            print(f"[person] {path.stem}: {payload['inferred_frames']} frames inferred", flush=True)

    try:
        if use_fast and len(missing) > _DETECT_BATCH_SIZE:
            # Overlap sequential CPU decode (+ optional in-memory frame hook)
            # with batch-8 GPU inference on the main thread.
            batch_q: queue.Queue = queue.Queue(maxsize=2)
            stop_ev = threading.Event()
            decode_sec = [0.0]
            end_pos = [position]
            err_holder: list[BaseException] = []

            def _decode_producer() -> None:
                pos = position
                p_frames: list[np.ndarray] = []
                p_ids: list[int] = []
                try:
                    for i in missing:
                        if stop_ev.is_set():
                            return
                        t = time.perf_counter()
                        if pos < 0 or i < pos or i - pos > 120:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                            pos = i
                        while pos < i:
                            if not cap.grab():
                                raise RuntimeError(f"decode failed before frame {i}")
                            pos += 1
                        ok, frame = cap.read()
                        pos = i + 1
                        if not ok:
                            raise RuntimeError(f"decode failed at frame {i}")
                        if on_frame is not None:
                            on_frame(i, frame)
                        decode_sec[0] += time.perf_counter() - t
                        p_frames.append(frame)
                        p_ids.append(i)
                        if len(p_frames) == _DETECT_BATCH_SIZE:
                            while not stop_ev.is_set():
                                try:
                                    batch_q.put((p_frames, p_ids), timeout=0.25)
                                    break
                                except queue.Full:
                                    continue
                            p_frames, p_ids = [], []
                    if p_frames and not stop_ev.is_set():
                        while not stop_ev.is_set():
                            try:
                                batch_q.put((p_frames, p_ids), timeout=0.25)
                                break
                            except queue.Full:
                                continue
                except BaseException as exc:  # noqa: BLE001
                    err_holder.append(exc)
                finally:
                    end_pos[0] = pos
                    while True:
                        try:
                            batch_q.put(None, timeout=0.25)
                            break
                        except queue.Full:
                            if stop_ev.is_set():
                                try:
                                    batch_q.get_nowait()
                                except queue.Empty:
                                    pass

            producer = threading.Thread(target=_decode_producer, name="shared-cache-decode", daemon=True)
            producer.start()
            try:
                while True:
                    item = batch_q.get()
                    if item is None:
                        break
                    b_frames, b_ids = item
                    _run_batch(b_frames, b_ids)
            except BaseException:
                stop_ev.set()
                raise
            finally:
                producer.join()
                if cap_pos is not None and len(cap_pos) > 0:
                    cap_pos[0] = end_pos[0]
            if err_holder:
                raise err_holder[0]
            payload["decode_seconds"] += decode_sec[0]
        else:
            pending, pending_ids = [], []
            for i in missing:
                t = time.perf_counter()
                if position < 0 or i < position or i - position > 120:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                    position = i
                while position < i:
                    if not cap.grab():
                        raise RuntimeError(f"decode failed before frame {i}")
                    position += 1
                ok, frame = cap.read()
                position = i + 1
                if not ok:
                    raise RuntimeError(f"decode failed at frame {i}")
                if on_frame is not None:
                    on_frame(i, frame)
                payload["decode_seconds"] += time.perf_counter() - t
                pending.append(frame)
                pending_ids.append(i)
                if len(pending) == _DETECT_BATCH_SIZE:
                    _run_batch(pending, pending_ids)
                    pending, pending_ids = [], []
            _run_batch(pending, pending_ids)
            if cap_pos is not None and len(cap_pos) > 0:
                cap_pos[0] = position
    finally:
        if own_cap:
            cap.release()
    payload["frames"].sort(key=lambda r: r["frame_index"])
    rows_for(payload, indices)  # Assert every requested row was actually produced.
    payload = stamp(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.replace(temporary, path)
    if use_lc:
        fp = str(payload.get("fingerprint") or "")
        save_low_conf_sidecar(
            path,
            lc_by_frame,
            width=int(info["width"]),
            height=int(info["height"]),
            cache_fingerprint=fp,
        )
        _LAST_LOW_CONF_CACHE = (fp, lc_by_frame)
    return payload


def ensure_goal_cache(path, video, model, window, camera_stride=4, *, device=None, detector=None,
                      viewport_normalize: bool | None = None, low_conf_cache: bool | None = None):
    device = device or default_device()
    info = video_info(video)
    fps = info["source_fps"]
    identity_stride = max(1, round(fps / 30.))
    identity_ids = frame_grid(window, fps, identity_stride, count=info["frame_count"])
    camera_ids = frame_grid(window, fps, camera_stride, count=info["frame_count"])
    payload = ensure_cache(
        path, video, model, identity_ids + camera_ids,
        device=device, detector=detector, info=info,
        viewport_normalize=viewport_normalize, low_conf_cache=low_conf_cache,
    )
    meta = {k: payload[k] for k in ("source_fps", "width", "height")}
    meta["stride"] = identity_stride
    return payload, (rows_for(payload, identity_ids), meta)
