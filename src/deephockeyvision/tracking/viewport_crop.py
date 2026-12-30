"""Active broadcast viewport detection and viewport-scoped camera agreement.

Windowed/browser-bordered broadcast recordings embed the live hockey feed inside
static UI chrome and dark margins (often 20-45% of the 1920x1080 frame). Because
``feature_seg`` outputs zero rink masks in those static margins, projecting the
full-frame rink model against the uncropped frame artificially depresses
``model_covered`` in ``camera_trust.frame_agreement`` and causes live broadcast
segments to be falsely flagged as ``non_broadcast``.

This module detects the active broadcast rectangle once per video from temporal
frame-to-frame differences (invariant to dark/light browser chrome, scrollbars,
and 2-sided or 4-sided window layouts) and scopes rink-model agreement strictly
to the visible broadcast viewport. Fullscreen recordings fail closed to ``None``
and delegate directly to ``camera_trust.frame_agreement`` for bit-exact parity.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from deephockeyvision.rink.projection import image_to_rink, invert_homography, look_at_homography
from deephockeyvision.tracking.camera_geometry import CameraParams
from deephockeyvision.tracking.camera_trust import (
    AGREE_H,
    AGREE_TOL_PX,
    AGREE_W,
    frame_agreement,
)

DEFAULT_SAMPLE_FRAMES = 16
MOTION_PIXEL_PCT = 90.0
BORDER_SCAN_PASS1_PCT = 85.0
BORDER_SCAN_PASS2_PCT = 80.0
MOTION_THRESHOLD = 10.0
MIN_TRIM_FRAC = 0.025
SNAP_MARGIN_PX = 4
MIN_ACTIVE_AREA_FRAC = 0.45
MIN_INSIDE_MOTION = 15.0
DEFAULT_BORDER_PAD_PX = 6

# Default-on switch for Stage 2 camera & Stage 4 puck viewport normalization on
# bordered recordings (promoted 2026-12-12, Tier A auto-promote).
# HOCKEYVISION_VIEWPORT_NORMALIZE=0 or --no-viewport-normalize rolls back.
DEFAULT_VIEWPORT_NORMALIZE = True
_VIEWPORT_NORMALIZE_ENV = "HOCKEYVISION_VIEWPORT_NORMALIZE"


def viewport_normalize_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether viewport-normalized Stage 2/4 inference is active."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_VIEWPORT_NORMALIZE_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_VIEWPORT_NORMALIZE)


def parse_viewport_arg(value: str | None) -> tuple[bool, tuple[int, int, int, int] | None]:
    """Parse an optional CLI ``--viewport`` override.

    Returns ``(specified, viewport_960)``:
    - ``None`` / empty -> ``(False, None)`` (auto-detect if enabled)
    - ``"fullscreen"`` / ``"none"`` -> ``(True, None)`` (known fullscreen, skip probe)
    - ``"x0,y0,x1,y1"`` -> ``(True, (x0, y0, x1, y1))`` in ``AGREE_W x AGREE_H`` coords
    """
    if value is None:
        return False, None
    s = str(value).strip().lower()
    if not s:
        return False, None
    if s in ("none", "fullscreen", "full"):
        return True, None
    parts = [int(round(float(p.strip()))) for p in s.split(",")]
    if len(parts) != 4:
        raise ValueError(f"expected 'x0,y0,x1,y1' or 'fullscreen', got {value!r}")
    x0, y0, x1, y1 = parts
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"invalid viewport rectangle: {parts}")
    return True, (x0, y0, x1, y1)


def format_viewport_arg(viewport: tuple[int, int, int, int] | None) -> str:
    """Serialize ``viewport`` for CLI ``--viewport`` pass-through."""
    if viewport is None:
        return "fullscreen"
    return ",".join(str(int(v)) for v in viewport)


def scale_viewport(
    viewport: tuple[int, int, int, int],
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> tuple[int, int, int, int]:
    """Scale a viewport rectangle ``(x0, y0, x1, y1)`` from ``(src_w, src_h)`` to ``(dst_w, dst_h)``."""
    sx = float(dst_w) / float(src_w)
    sy = float(dst_h) / float(src_h)
    x0 = max(0, min(dst_w - 1, int(round(float(viewport[0]) * sx))))
    y0 = max(0, min(dst_h - 1, int(round(float(viewport[1]) * sy))))
    x1 = max(x0 + 1, min(dst_w, int(round(float(viewport[2]) * sx))))
    y1 = max(y0 + 1, min(dst_h, int(round(float(viewport[3]) * sy))))
    return (x0, y0, x1, y1)


def crop_and_resize_to_frame(
    img: np.ndarray,
    viewport: tuple[int, int, int, int] | None,
    dst_w: int,
    dst_h: int,
    *,
    interpolation: int = cv2.INTER_AREA,
) -> np.ndarray:
    """Crop ``img`` to ``viewport`` (in ``img`` pixel coords) and resize to ``(dst_w, dst_h)``."""
    src = img
    if viewport is not None:
        h, w = img.shape[:2]
        x0 = max(0, min(w - 1, int(viewport[0])))
        y0 = max(0, min(h - 1, int(viewport[1])))
        x1 = max(x0 + 1, min(w, int(viewport[2])))
        y1 = max(y0 + 1, min(h, int(viewport[3])))
        src = img[y0:y1, x0:x1]
    if src.shape[1] == dst_w and src.shape[0] == dst_h:
        return src
    return cv2.resize(src, (int(dst_w), int(dst_h)), interpolation=interpolation)


def unmap_masks_to_full_frame(
    masks: dict[str, np.ndarray],
    viewport: tuple[int, int, int, int],
    full_w: int,
    full_h: int,
) -> dict[str, np.ndarray]:
    """Embed viewport-space boolean masks into full-frame ``(full_h, full_w)`` canvases."""
    x0 = max(0, min(full_w - 1, int(viewport[0])))
    y0 = max(0, min(full_h - 1, int(viewport[1])))
    x1 = max(x0 + 1, min(full_w, int(viewport[2])))
    y1 = max(y0 + 1, min(full_h, int(viewport[3])))
    vp_w = x1 - x0
    vp_h = y1 - y0
    out: dict[str, np.ndarray] = {}
    for name, mask in masks.items():
        m = np.asarray(mask, dtype=bool)
        canvas = np.zeros((int(full_h), int(full_w)), dtype=bool)
        if m.any():
            if m.shape[1] != vp_w or m.shape[0] != vp_h:
                resized = cv2.resize(
                    m.view(np.uint8), (vp_w, vp_h), interpolation=cv2.INTER_NEAREST
                ) > 0
            else:
                resized = m
            canvas[y0:y1, x0:x1] = resized
        out[name] = canvas
    return out


def unmap_uv_from_viewport(
    u: float,
    v: float,
    viewport: tuple[int, int, int, int],
    vp_w: int,
    vp_h: int,
) -> tuple[float, float]:
    """Map a pixel ``(u, v)`` from viewport-cropped ``(vp_w, vp_h)`` back to full-frame coords."""
    x0, y0, x1, y1 = viewport
    u_full = float(x0) + float(u) * (float(x1 - x0) / float(vp_w))
    v_full = float(y0) + float(v) * (float(y1 - y0) / float(vp_h))
    return u_full, v_full


def unmap_uv_array_from_viewport(
    uv: np.ndarray,
    viewport: tuple[int, int, int, int],
    vp_w: int,
    vp_h: int,
) -> np.ndarray:
    """Vectorized :func:`unmap_uv_from_viewport` for ``[N, 2]`` image coordinates."""
    pts = np.asarray(uv, dtype=float).copy()
    x0, y0, x1, y1 = viewport
    pts[..., 0] = float(x0) + pts[..., 0] * (float(x1 - x0) / float(vp_w))
    pts[..., 1] = float(y0) + pts[..., 1] * (float(y1 - y0) / float(vp_h))
    return pts


def viewport_affine_matrix(
    viewport: tuple[int, int, int, int],
    vp_w: int,
    vp_h: int,
) -> np.ndarray:
    """3x3 affine matrix mapping homogeneous viewport ``(vp_w, vp_h)`` coords to full-frame coords."""
    x0, y0, x1, y1 = viewport
    return np.array(
        [
            [float(x1 - x0) / float(vp_w), 0.0, float(x0)],
            [0.0, float(y1 - y0) / float(vp_h), float(y0)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def scale_fov_for_viewport(
    fov_deg: float,
    viewport: tuple[int, int, int, int],
    full_h: int,
) -> float:
    """Convert vertical FOV (deg) of the cropped viewport into full-frame vertical FOV (deg)."""
    h_vp = max(1.0, float(viewport[3] - viewport[1]))
    half_rad = math.radians(float(fov_deg)) * 0.5
    full_half = math.atan(math.tan(half_rad) * (float(full_h) / h_vp))
    return float(math.degrees(2.0 * full_half))


def map_viewport_pose_to_full_frame(
    pose_vp: tuple[float, float, float],
    center_inches: tuple[float, float, float],
    viewport: tuple[int, int, int, int],
    full_w: int,
    full_h: int,
) -> tuple[float, float, float]:
    """Convert HRNet viewport pose ``(tx_vp, ty_vp, fov_vp)`` to full-frame ``(tx, ty, fov)``.

    Handles both centered 4-sided borders (pure FOV scale) and asymmetric 2-sided
    borders (FOV scale + principal-point shift to the full-frame optical center).
    """
    tx_vp, ty_vp, fov_vp = (float(v) for v in pose_vp)
    x0, y0, x1, y1 = (float(v) for v in viewport)
    w_vp = max(1.0, x1 - x0)
    h_vp = max(1.0, y1 - y0)
    fov_full = scale_fov_for_viewport(fov_vp, viewport, full_h)
    try:
        h_vp_mat = look_at_homography(
            tuple(center_inches), (tx_vp, ty_vp), fov_vp, int(full_w), int(full_h)
        )
        u_c = (float(full_w) * 0.5 - x0) * (float(full_w) / w_vp)
        v_c = (float(full_h) * 0.5 - y0) * (float(full_h) / h_vp)
        tx_full, ty_full = image_to_rink(invert_homography(h_vp_mat), u_c, v_c)
        if math.isfinite(tx_full) and math.isfinite(ty_full):
            return (float(tx_full), float(ty_full), float(fov_full))
    except Exception:  # noqa: BLE001 — fail safe to unshifted target + scaled FOV
        pass
    return (tx_vp, ty_vp, float(fov_full))


def detect_viewport_for_video(
    video_path: str | Path,
    frame_indices: Sequence[int] | None = None,
    *,
    width: int = AGREE_W,
    height: int = AGREE_H,
    n_samples: int = DEFAULT_SAMPLE_FRAMES,
) -> tuple[int, int, int, int] | None:
    """Open ``video_path``, detect an active bordered viewport in ``(width, height)``, and close."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None
        return detect_active_viewport(
            cap, frame_indices, width=width, height=height, n_samples=n_samples
        )
    finally:
        cap.release()


def _find_active_span(profile: np.ndarray, threshold: float) -> tuple[int, int]:
    """Return ``(lo, hi)`` trimming contiguous outer indices below ``threshold``."""
    n = int(len(profile))
    lo = 0
    while lo < n and float(profile[lo]) < threshold:
        lo += 1
    hi = n
    while hi > lo and float(profile[hi - 1]) < threshold:
        hi -= 1
    return lo, hi


def detect_viewport_from_frames(
    frames: Sequence[np.ndarray],
    *,
    width: int = AGREE_W,
    height: int = AGREE_H,
    motion_pixel_pct: float = MOTION_PIXEL_PCT,
    motion_threshold: float = MOTION_THRESHOLD,
    min_trim_frac: float = MIN_TRIM_FRAC,
    snap_margin_px: int = SNAP_MARGIN_PX,
    min_active_area_frac: float = MIN_ACTIVE_AREA_FRAC,
    min_inside_motion: float = MIN_INSIDE_MOTION,
) -> tuple[int, int, int, int] | None:
    """Detect a static-bordered active video rectangle ``(x0, y0, x1, y1)`` or ``None``.

    Returns ``None`` on fullscreen video, insufficient samples, static/frozen
    captures, or crops smaller than ``min_active_area_frac``.
    """
    if len(frames) < 4:
        return None

    resized: list[np.ndarray] = []
    for img in frames:
        if img is None or img.size == 0:
            continue
        if img.shape[1] != width or img.shape[0] != height:
            resized.append(cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA))
        else:
            resized.append(img)
    if len(resized) < 4:
        return None

    diffs = []
    for prev_img, curr_img in zip(resized, resized[1:]):
        diff = np.abs(curr_img.astype(np.int16) - prev_img.astype(np.int16))
        if diff.ndim == 3:
            diff = diff.max(axis=2)
        diffs.append(diff)

    pixel_motion = np.percentile(np.stack(diffs, axis=0), motion_pixel_pct, axis=0)

    # Pass 1: coarse row/col scan with high percentile so wide side/top bars
    # do not hide live motion while small animated UI icons stay ignored.
    y0, y1 = _find_active_span(
        np.percentile(pixel_motion, BORDER_SCAN_PASS1_PCT, axis=1), motion_threshold
    )
    if y1 <= y0:
        return None
    x0, x1 = _find_active_span(
        np.percentile(pixel_motion[y0:y1, :], BORDER_SCAN_PASS1_PCT, axis=0), motion_threshold
    )
    if x1 <= x0:
        return None

    # Pass 2: refine each axis strictly inside the active span of the other axis.
    y0, y1 = _find_active_span(
        np.percentile(pixel_motion[:, x0:x1], BORDER_SCAN_PASS2_PCT, axis=1), motion_threshold
    )
    if y1 <= y0:
        return None
    x0, x1 = _find_active_span(
        np.percentile(pixel_motion[y0:y1, :], BORDER_SCAN_PASS2_PCT, axis=0), motion_threshold
    )
    if x1 <= x0:
        return None

    # Snap negligible 1-3 px encoding borders on unbordered sides back to full frame.
    if x0 < snap_margin_px:
        x0 = 0
    if width - x1 < snap_margin_px:
        x1 = width
    if y0 < snap_margin_px:
        y0 = 0
    if height - y1 < snap_margin_px:
        y1 = height

    trim_l = x0
    trim_r = width - x1
    trim_t = y0
    trim_b = height - y1
    min_trim_x = max(1, int(round(width * min_trim_frac)))
    min_trim_y = max(1, int(round(height * min_trim_frac)))
    if max(trim_l, trim_r) < min_trim_x and max(trim_t, trim_b) < min_trim_y:
        return None

    area_frac = ((x1 - x0) * (y1 - y0)) / float(width * height)
    if area_frac < min_active_area_frac:
        return None

    inside_motion = float(np.median(pixel_motion[y0:y1, x0:x1]))
    if inside_motion < min_inside_motion:
        return None

    return (int(x0), int(y0), int(x1), int(y1))


def detect_active_viewport(
    cap: cv2.VideoCapture,
    frame_indices: Sequence[int] | None = None,
    *,
    width: int = AGREE_W,
    height: int = AGREE_H,
    n_samples: int = DEFAULT_SAMPLE_FRAMES,
    motion_pixel_pct: float = MOTION_PIXEL_PCT,
    motion_threshold: float = MOTION_THRESHOLD,
    min_trim_frac: float = MIN_TRIM_FRAC,
    snap_margin_px: int = SNAP_MARGIN_PX,
    min_active_area_frac: float = MIN_ACTIVE_AREA_FRAC,
    min_inside_motion: float = MIN_INSIDE_MOTION,
) -> tuple[int, int, int, int] | None:
    """Sample frames from ``cap`` and detect a static-bordered active viewport.

    Returns ``(x0, y0, x1, y1)`` in ``(width, height)`` agreement coordinates, or
    ``None`` when the recording is fullscreen (or cannot be verified as bordered).
    """
    if cap is None or not cap.isOpened():
        return None

    candidates = sorted({int(fi) for fi in (frame_indices or ()) if int(fi) >= 0})
    if len(candidates) < 4:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total < 4:
            return None
        lo = max(0, int(round(total * 0.05)))
        hi = max(lo + 3, int(round(total * 0.95)) - 1)
        hi = min(hi, total - 1)
        candidates = sorted({int(v) for v in np.linspace(lo, hi, min(n_samples, total), dtype=int)})

    if len(candidates) > n_samples:
        pick = np.linspace(0, len(candidates) - 1, n_samples, dtype=int)
        sample_fis = [candidates[int(i)] for i in pick]
    else:
        sample_fis = candidates

    imgs: list[np.ndarray] = []
    cur_pos: int | None = None
    for fi in sample_fis:
        if cur_pos is not None and 0 <= fi - cur_pos <= 64:
            ok_grab = True
            for _ in range(fi - cur_pos):
                if not cap.grab():
                    ok_grab = False
                    break
            if not ok_grab:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        elif cur_pos != fi:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, img = cap.read()
        if ok and img is not None:
            imgs.append(cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA))
            cur_pos = fi + 1
        else:
            cur_pos = None

    return detect_viewport_from_frames(
        imgs,
        width=width,
        height=height,
        motion_pixel_pct=motion_pixel_pct,
        motion_threshold=motion_threshold,
        min_trim_frac=min_trim_frac,
        snap_margin_px=snap_margin_px,
        min_active_area_frac=min_active_area_frac,
        min_inside_motion=min_inside_motion,
    )


def frame_agreement_in_viewport(
    masks: dict,
    camera: dict,
    viewport: tuple[int, int, int, int] | None,
    *,
    width: int = AGREE_W,
    height: int = AGREE_H,
    tol_px: float = AGREE_TOL_PX,
    border_pad_px: int = DEFAULT_BORDER_PAD_PX,
) -> dict:
    """Two-way rink-model / feature-seg agreement restricted to ``viewport``.

    When ``viewport is None``, delegates directly to
    ``camera_trust.frame_agreement`` for guaranteed bit-exact parity on
    fullscreen recordings.
    """
    if viewport is None:
        return frame_agreement(masks, camera, width=width, height=height, tol_px=tol_px)

    x0 = max(0, min(width, int(viewport[0])))
    y0 = max(0, min(height, int(viewport[1])))
    x1 = max(x0, min(width, int(viewport[2])))
    y1 = max(y0, min(height, int(viewport[3])))
    if x1 <= x0 or y1 <= y0:
        return frame_agreement(masks, camera, width=width, height=height, tol_px=tol_px)

    pad = max(0, int(border_pad_px))
    x_lo = float(x0 + pad) if x0 > 0 else -40.0
    x_hi = float(x1 - pad) if x1 < width else float(width + 40)
    y_lo = float(y0 + pad) if y0 > 0 else -40.0
    y_hi = float(y1 - pad) if y1 < height else float(height + 40)
    if x_lo >= x_hi or y_lo >= y_hi:
        x_lo, x_hi = float(x0), float(x1)
        y_lo, y_hi = float(y0), float(y1)

    from deephockeyvision.alignment.temporal import config as t_config
    from deephockeyvision.rink.sam_camera import rink_primitives as prim
    from deephockeyvision.rink.sam_camera.camera_model import project_points
    from deephockeyvision.rink.sam_camera.rink_primitives import goal_lines

    geometry = t_config.rink_geometry()
    params = CameraParams.from_record(camera)
    try:
        hom = params.rink_to_image(width, height)
        curves = dict(prim.focus_primitives(hom, geometry=geometry))
        curves["red_goal_line"] = goal_lines(geometry)
    except Exception:
        return {"seg_px": 0, "seg_explained": None, "model_covered": None}

    def project(world):
        t = lambda v: torch.tensor(v, dtype=torch.float64)  # noqa: E731
        px, depth = project_points(
            t(params.center),
            t([params.target[0], params.target[1], 0.0]),
            t(np.deg2rad(params.roll_deg)),
            t(np.deg2rad(params.fov_deg)),
            t(np.asarray(world, dtype=float)),
            width,
            height,
        )
        return px.numpy(), depth.numpy()

    seg_px = 0
    explained = 0.0
    covered_n = 0
    covered_hit = 0
    for name, world in curves.items():
        raw_mask = masks.get(name)
        mask = None
        if raw_mask is not None:
            mask = np.zeros((height, width), dtype=bool)
            mask[y0:y1, x0:x1] = np.asarray(raw_mask, dtype=bool)[y0:y1, x0:x1]

        px, depth = project(world)
        ok = (
            (depth > 0)
            & (px[:, 0] > x_lo)
            & (px[:, 0] < x_hi)
            & (px[:, 1] > y_lo)
            & (px[:, 1] < y_hi)
        )
        pts = px[ok]
        if mask is not None and mask.any():
            seg_px += int(mask.sum())
            if len(pts):
                canvas = np.zeros((height, width), np.uint8)
                p = np.clip(pts, [0, 0], [width - 1, height - 1]).astype(int)
                canvas[p[:, 1], p[:, 0]] = 1
                canvas = cv2.dilate(canvas, np.ones((3, 3), np.uint8))
                dist = cv2.distanceTransform(1 - canvas, cv2.DIST_L2, 3)
                explained += float((dist[mask] <= tol_px).sum())
        if len(pts) and mask is not None:
            inv = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
            pi = np.clip(pts, [0, 0], [width - 1, height - 1]).astype(int)
            covered_n += len(pi)
            covered_hit += int((inv[pi[:, 1], pi[:, 0]] <= tol_px).sum())

    return {
        "seg_px": int(seg_px),
        "seg_explained": None if seg_px == 0 else round(explained / seg_px, 4),
        "model_covered": None if covered_n == 0 else round(covered_hit / covered_n, 4),
    }
