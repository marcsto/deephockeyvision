"""Camera records <-> ground-plane geometry for the smoothing pass.

``rink.batch_process`` stores, per frame, the solved look-at camera
(``center_inches``, ``target_xy_inches``, ``roll_deg``, ``fov_deg``). Together
with the frame size that is the full ground-plane homography, so detections'
stored image footpoints ``(u, v)`` can be re-projected through *any* camera —
in particular a temporally smoothed one — without touching video.

All world coordinates are inches, top-left origin, ice at ``z = 0`` (cameras
sit at negative ``z`` on the active branch, matching ``sam_camera``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from deephockeyvision.rink.projection import invert_homography, look_at_homography


@dataclass(frozen=True)
class CameraParams:
    """One frame's look-at camera, as stored in the batch JSON."""

    center: tuple[float, float, float]  # inches, z < 0 above the ice
    target: tuple[float, float]  # aim point on the ice
    roll_deg: float
    fov_deg: float  # vertical fov

    @classmethod
    def from_record(cls, camera: dict) -> "CameraParams":
        """Parse a ``frames[i]["camera"]`` record from batch_process JSON."""
        cx, cy, cz = (float(v) for v in camera["center_inches"])
        tx, ty = (float(v) for v in camera["target_xy_inches"])
        return cls((cx, cy, cz), (tx, ty), float(camera["roll_deg"]), float(camera["fov_deg"]))

    def rink_to_image(self, width: int, height: int) -> np.ndarray:
        return look_at_homography(self.center, self.target, self.fov_deg, width, height, roll_deg=self.roll_deg)

    def image_to_rink(self, width: int, height: int) -> np.ndarray:
        return invert_homography(self.rink_to_image(width, height))


def apply_homography_points(h: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to ``[N, 2]`` points."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    homog = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    proj = homog @ np.asarray(h, dtype=float).T
    w = proj[:, 2:3]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    return proj[:, :2] / w


def reproject_uv_to_rink(params: CameraParams, width: int, height: int, uv: np.ndarray) -> np.ndarray:
    """Map ``[N, 2]`` image footpoints to rink XY (inches) through ``params``."""
    return apply_homography_points(params.image_to_rink(width, height), uv)
