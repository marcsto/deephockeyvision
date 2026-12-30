"""Camera projection backends used by temporal alignment scoring."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from deephockeyvision.alignment.temporal import config


class Projector(Protocol):
    def project(self, entity: dict, video_time_sec: float) -> tuple[float, float] | None:
        ...


def _homography_from_points(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    if src.shape != (4, 2) or dst.shape != (4, 2):
        raise ValueError("Homography needs exactly four source and destination points")
    rows = []
    for (x, y), (u, v) in zip(src, dst, strict=True):
        rows.append([-x, -y, -1, 0, 0, 0, x * u, y * u, u])
        rows.append([0, 0, 0, -x, -y, -1, x * v, y * v, v])
    _, _, vh = np.linalg.svd(np.asarray(rows, dtype=float))
    h = vh[-1].reshape(3, 3)
    return h / h[2, 2]


def _apply_homography(h: np.ndarray, x: float, y: float) -> tuple[float, float]:
    out = h @ np.asarray([x, y, 1.0], dtype=float)
    if abs(out[2]) < 1e-12:
        raise ValueError("Homogeneous projection has zero scale")
    out = out / out[2]
    return float(out[0]), float(out[1])


@dataclass(frozen=True)
class LinearRinkProjector:
    """Simple deterministic projector for tests and coarse diagnostics."""

    x_scale: float
    y_scale: float
    x_offset: float = 0.0
    y_offset: float = 0.0

    def project(self, entity: dict, video_time_sec: float) -> tuple[float, float]:
        return (
            float(entity["x"]) * self.x_scale + self.x_offset,
            float(entity["y"]) * self.y_scale + self.y_offset,
        )


class TemplateHomographyProjector:
    """Project rink inches to image pixels using template landmark homographies."""

    # Defending/attacking zone faceoff dots in normalized rink coordinates.
    rink_landmarks = np.asarray(
        [
            [31.0 / 200.0, 20.5 / 85.0],
            [169.0 / 200.0, 20.5 / 85.0],
            [169.0 / 200.0, 64.5 / 85.0],
            [31.0 / 200.0, 64.5 / 85.0],
        ],
        dtype=float,
    )

    def __init__(self, frames: list[dict]):
        if not frames:
            raise ValueError("Template homography camera prior needs at least one frame")
        self.frames = sorted(frames, key=lambda frame: float(frame.get("video_time_sec", 0.0)))
        self._homographies = []
        for frame in self.frames:
            landmarks = np.asarray(frame["image_landmarks"], dtype=float)
            self._homographies.append(_homography_from_points(self.rink_landmarks, landmarks))

    def _nearest_homography(self, video_time_sec: float) -> np.ndarray:
        best_index = min(
            range(len(self.frames)),
            key=lambda idx: abs(float(self.frames[idx].get("video_time_sec", 0.0)) - video_time_sec),
        )
        return self._homographies[best_index]

    def project(self, entity: dict, video_time_sec: float) -> tuple[float, float]:
        x_norm = float(entity["x"]) / config.RINK_LENGTH_INCHES
        y_norm = float(entity["y"]) / config.RINK_WIDTH_INCHES
        return _apply_homography(self._nearest_homography(video_time_sec), x_norm, y_norm)


@dataclass(frozen=True)
class PinholeProjector:
    """Minimal pinhole projector for synthetic tests and future PTZ work."""

    camera_center: tuple[float, float, float]
    pan_rad: float
    tilt_rad: float
    focal_length_px: float
    principal_point: tuple[float, float]

    def project(self, entity: dict, video_time_sec: float) -> tuple[float, float] | None:
        point = np.asarray([float(entity["x"]), float(entity["y"]), float(entity.get("z", 0.0))], dtype=float)
        rel = point - np.asarray(self.camera_center, dtype=float)
        cp, sp = math.cos(self.pan_rad), math.sin(self.pan_rad)
        ct, st = math.cos(self.tilt_rad), math.sin(self.tilt_rad)
        yaw = np.asarray([[cp, -sp, 0], [sp, cp, 0], [0, 0, 1]], dtype=float)
        pitch = np.asarray([[1, 0, 0], [0, ct, -st], [0, st, ct]], dtype=float)
        cam = pitch @ yaw @ rel
        if cam[2] <= 1e-9:
            return None
        cx, cy = self.principal_point
        return (
            self.focal_length_px * cam[0] / cam[2] + cx,
            self.focal_length_px * cam[1] / cam[2] + cy,
        )


# --- Look-at pinhole helpers (mirror rink.projection; kept local to avoid a circular
# import, since rink.projection imports from this module). Must stay bit-identical to
# rink.projection so the SolvedCameraProjector reproduces the camera solve's cameras. ---


def _intrinsics_from_fov(fov_deg: float, width: int, height: int) -> np.ndarray:
    f_px = (height / 2.0) / math.tan(math.radians(float(fov_deg)) / 2.0)
    return np.asarray(
        [[f_px, 0.0, width / 2.0], [0.0, f_px, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )


def _look_at_rotation(center_xyz, target_xy, up=(0.0, 0.0, 1.0), roll_deg: float = 0.0) -> np.ndarray:
    center = np.asarray(center_xyz, dtype=float)
    target = np.asarray([target_xy[0], target_xy[1], 0.0], dtype=float)
    up_world = np.asarray(up, dtype=float)
    forward = target - center
    forward /= np.linalg.norm(forward)
    right = np.cross(up_world, forward)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    if roll_deg:
        cos_r = math.cos(math.radians(float(roll_deg)))
        sin_r = math.sin(math.radians(float(roll_deg)))
        right, down = cos_r * right + sin_r * down, -sin_r * right + cos_r * down
    return np.stack([right, down, forward], axis=0)


def _look_at_homography(center_xyz, target_xy, fov_deg, width, height, roll_deg: float = 0.0) -> np.ndarray:
    center = np.asarray(center_xyz, dtype=float)
    rotation = _look_at_rotation(center, target_xy, roll_deg=roll_deg)
    k = _intrinsics_from_fov(fov_deg, width, height)
    third = -rotation @ center
    plane = np.stack([rotation[:, 0], rotation[:, 1], third], axis=1)
    h = k @ plane
    return h / h[2, 2]


class SolvedCameraProjector:
    """Project rink inches to image pixels using per-frame solved look-at cameras.

    The camera solve (``rink.batch_process``) emits a look-at pinhole per frame
    (``center_inches`` / ``target_xy_inches`` / ``fov_deg`` / ``roll_deg``). Unlike
    ``TemplateHomographyProjector``, input ``x/y`` are already in rink inches (top-left
    2400x1020), so no normalization is applied. The nearest-in-time camera is used, and
    frames whose camera params are missing or degenerate are dropped at build time.
    """

    def __init__(self, frames: list[dict], width: int, height: int):
        self.width = int(width)
        self.height = int(height)
        self.frames: list[dict] = []
        self._homographies: list[np.ndarray] = []
        for frame in sorted(frames, key=lambda f: float(f.get("video_time_sec", 0.0))):
            try:
                h = _look_at_homography(
                    frame["center_inches"],
                    frame["target_xy_inches"],
                    float(frame["fov_deg"]),
                    self.width,
                    self.height,
                    roll_deg=float(frame.get("roll_deg", 0.0)),
                )
            except (KeyError, TypeError, ValueError):
                continue
            if not np.isfinite(h).all():
                continue
            self.frames.append(frame)
            self._homographies.append(h)
        if not self._homographies:
            raise ValueError("Solved-camera prior has no usable frames")

    def _nearest_homography(self, video_time_sec: float) -> np.ndarray:
        best_index = min(
            range(len(self.frames)),
            key=lambda idx: abs(float(self.frames[idx].get("video_time_sec", 0.0)) - video_time_sec),
        )
        return self._homographies[best_index]

    def project(self, entity: dict, video_time_sec: float) -> tuple[float, float] | None:
        try:
            return _apply_homography(self._nearest_homography(video_time_sec), float(entity["x"]), float(entity["y"]))
        except (ValueError, KeyError):
            return None


def build_projector(camera_prior: dict) -> Projector:
    model_type = camera_prior.get("model_type")
    if model_type == "linear_rink":
        return LinearRinkProjector(
            x_scale=float(camera_prior["x_scale"]),
            y_scale=float(camera_prior["y_scale"]),
            x_offset=float(camera_prior.get("x_offset", 0.0)),
            y_offset=float(camera_prior.get("y_offset", 0.0)),
        )
    if model_type == "template_homography":
        return TemplateHomographyProjector(camera_prior.get("frames") or [])
    if model_type == "solved_camera":
        return SolvedCameraProjector(
            camera_prior.get("frames") or [],
            width=int(camera_prior.get("width", 1280)),
            height=int(camera_prior.get("height", 720)),
        )
    if model_type == "pinhole":
        center = camera_prior["camera_center"]
        principal = camera_prior.get("principal_point", {"cx": 640.0, "cy": 360.0})
        return PinholeProjector(
            camera_center=(float(center["x"]), float(center["y"]), float(center["z"])),
            pan_rad=float(camera_prior.get("pan_rad", 0.0)),
            tilt_rad=float(camera_prior.get("tilt_rad", 0.0)),
            focal_length_px=float(camera_prior["focal_length_px"]),
            principal_point=(float(principal["cx"]), float(principal["cy"])),
        )
    raise ValueError(f"Unsupported camera prior model_type: {model_type!r}")
