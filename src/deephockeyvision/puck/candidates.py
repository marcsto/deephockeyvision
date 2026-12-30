"""Puck candidate observations: SAM text-prompt sidecars joined to stage2 anchors.

One :class:`PuckAnchor` per SAM sidecar frame = the stage2 anchor's timing +
camera (gated ``sam_camera`` preferred, template fallback — the same preference
as ``identity.label_factory.load_anchor_homographies``) plus every SAM mask the
puck prompt produced on that frame. Only bbox-level mask metadata is used; RLE
decode is deliberately avoided so the loaders stay dependency-light and fast.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from deephockeyvision.alignment.temporal.data_models import read_json
from deephockeyvision.puck import config as p_config


@dataclass(frozen=True)
class CameraParams:
    """Pinhole look-at camera (numpy mirror of ``sam_camera.camera_model``)."""

    center_xyz: tuple[float, float, float]
    target_xy: tuple[float, float]
    roll_deg: float
    fov_deg: float


@dataclass(frozen=True)
class PuckCandidate:
    u: float  # bbox center, image px
    v: float
    bbox_xywh: tuple[float, float, float, float]
    area: float
    score: float | None


@dataclass(frozen=True)
class PuckAnchor:
    """One SAM-sidecar frame with its stage2 camera and puck candidates."""

    frame_index: int
    video_time_sec: float
    image_width: int
    image_height: int
    image_path: str | None
    h_image_to_rink: np.ndarray
    h_rink_to_image: np.ndarray
    camera_source: str  # "sam_camera" | "template"
    camera: CameraParams | None  # sam_camera gated params, else template camera (roll=0)
    candidates: tuple[PuckCandidate, ...]


def _camera_from_dicts(label: dict) -> tuple[str, CameraParams | None]:
    sam = label.get("sam_camera") or {}
    if sam.get("passed_gate") and sam.get("center_inches") is not None:
        return "sam_camera", CameraParams(
            center_xyz=tuple(float(c) for c in sam["center_inches"]),
            target_xy=tuple(float(t) for t in sam["target_xy_inches"]),
            roll_deg=float(sam.get("roll_deg") or 0.0),
            fov_deg=float(sam["fov_deg"]),
        )
    cam = label.get("camera") or {}
    if cam.get("center_inches") is not None and cam.get("fov_deg") is not None:
        return "template", CameraParams(
            center_xyz=tuple(float(c) for c in cam["center_inches"]),
            target_xy=tuple(float(t) for t in cam["target_xy_inches"]),
            roll_deg=0.0,
            fov_deg=float(cam["fov_deg"]),
        )
    return "template", None


def _homographies(label: dict) -> tuple[np.ndarray, np.ndarray, str] | None:
    """Best image->rink / rink->image pair, preferring the gated sam_camera solve."""
    sam = label.get("sam_camera") or {}
    if sam.get("passed_gate") and sam.get("homography_image_to_rink") is not None:
        h_i2r = np.asarray(sam["homography_image_to_rink"], dtype=float)
        h_r2i = sam.get("homography_rink_to_image")
        source = "sam_camera"
    else:
        h_i2r = label.get("homography_image_to_rink")
        h_r2i = label.get("homography_rink_to_image")
        source = "template"
        if h_i2r is None:
            return None
        h_i2r = np.asarray(h_i2r, dtype=float)
    if h_r2i is not None:
        h_r2i = np.asarray(h_r2i, dtype=float)
    else:
        h_r2i = np.linalg.inv(h_i2r)
        h_r2i = h_r2i / h_r2i[2, 2]
    return h_i2r, h_r2i, source


def _candidates(sidecar: dict, prompt: str) -> tuple[PuckCandidate, ...]:
    out: list[PuckCandidate] = []
    for mask in sidecar.get("masks", []):
        if mask.get("text") != prompt:
            continue
        bbox = mask.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x, y, w, h = (float(b) for b in bbox)
        out.append(
            PuckCandidate(
                u=x + w / 2.0,
                v=y + h / 2.0,
                bbox_xywh=(x, y, w, h),
                area=float(mask.get("area") or w * h),
                score=None if mask.get("score") is None else float(mask["score"]),
            )
        )
    return tuple(out)


def load_puck_anchors(
    clip_id: str,
    *,
    sam_root: Path,
    stage2_root: Path | None = None,
    prompt: str = p_config.PUCK_PROMPT,
) -> list[PuckAnchor]:
    """All SAM-sidecar frames of a clip as :class:`PuckAnchor` records.

    The stage2 label is resolved through the sidecar's ``source_label_path``
    (its recorded location), with ``stage2_root/<clip>/frames/<stem>.json`` as
    the override/fallback when a root is passed explicitly.
    """
    anchors: list[PuckAnchor] = []
    frames_dir = Path(sam_root) / clip_id / "frames"
    if not frames_dir.exists():
        return anchors
    for sidecar_path in sorted(frames_dir.glob("*_sam.json")):
        try:
            sidecar = read_json(sidecar_path)
        except (json.JSONDecodeError, OSError):
            continue
        label_path = None
        if stage2_root is not None:
            stem = sidecar_path.name.removesuffix("_sam.json")
            label_path = Path(stage2_root) / clip_id / "frames" / f"{stem}.json"
        if label_path is None or not label_path.exists():
            recorded = sidecar.get("source_label_path")
            label_path = Path(recorded) if recorded else None
        if label_path is None or not label_path.exists():
            continue
        try:
            label = read_json(label_path)
        except (json.JSONDecodeError, OSError):
            continue
        if label.get("video_time_sec") is None:
            continue
        pair = _homographies(label)
        if pair is None:
            continue
        h_i2r, h_r2i, source = pair
        _, camera = _camera_from_dicts(label)
        anchors.append(
            PuckAnchor(
                frame_index=int(label.get("frame_index", sidecar.get("frame_index", 0))),
                video_time_sec=float(label["video_time_sec"]),
                image_width=int(label.get("image_width") or sidecar.get("image_width") or 1280),
                image_height=int(label.get("image_height") or sidecar.get("image_height") or 720),
                image_path=label.get("image_path"),
                h_image_to_rink=h_i2r,
                h_rink_to_image=h_r2i,
                camera_source=source,
                camera=camera,
                candidates=_candidates(sidecar, prompt),
            )
        )
    anchors.sort(key=lambda a: a.video_time_sec)
    return anchors
