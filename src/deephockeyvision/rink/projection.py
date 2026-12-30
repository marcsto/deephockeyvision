"""Projection helpers for rink registration.

Reuses Stage 1 homography primitives and adds a fixed-center pinhole model
parameterized as (camera center, aim point on ice, vertical fov) - the natural
3-DOF parameterization that matches the old template generator
(the Unity template renderer draws templates as ``LookAt((xt, yt, 0))`` + fov at a
fixed per-arena position).

All world coordinates are inches, top-left origin, with ``z`` up and the ice at
``z = 0``.
"""

from __future__ import annotations

import math

import numpy as np

from deephockeyvision.alignment.temporal.camera_model import (
    _apply_homography,
    _homography_from_points,
)

__all__ = [
    "apply_homography",
    "homography_from_points",
    "project_world_points",
    "invert_homography",
    "image_to_rink",
    "intrinsics_from_fov",
    "look_at_rotation",
    "look_at_homography",
    "aim_point_on_ice",
]


def apply_homography(h: np.ndarray, x: float, y: float) -> tuple[float, float]:
    return _apply_homography(np.asarray(h, dtype=float), float(x), float(y))


def homography_from_points(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    return _homography_from_points(np.asarray(src, dtype=float), np.asarray(dst, dtype=float))


def project_world_points(h: np.ndarray, points_xy: np.ndarray) -> np.ndarray:
    """Project Nx2 world points (inches, z=0) to Nx2 image pixels via homography."""
    pts = np.asarray(points_xy, dtype=float).reshape(-1, 2)
    homog = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    proj = homog @ np.asarray(h, dtype=float).T
    w = proj[:, 2:3]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    return proj[:, :2] / w


def invert_homography(h: np.ndarray) -> np.ndarray:
    inv = np.linalg.inv(np.asarray(h, dtype=float))
    return inv / inv[2, 2]


def image_to_rink(h_image_to_rink: np.ndarray, u: float, v: float) -> tuple[float, float]:
    """Map an image pixel to rink XY (inches) given an image->rink homography."""
    return _apply_homography(np.asarray(h_image_to_rink, dtype=float), float(u), float(v))


def intrinsics_from_fov(fov_deg: float, width: int, height: int) -> np.ndarray:
    """Pinhole intrinsics from a vertical field of view (Unity convention)."""
    f_px = (height / 2.0) / math.tan(math.radians(float(fov_deg)) / 2.0)
    return np.asarray(
        [[f_px, 0.0, width / 2.0], [0.0, f_px, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )


def look_at_rotation(center_xyz, target_xy, up=(0.0, 0.0, 1.0), roll_deg: float = 0.0) -> np.ndarray:
    """World->camera rotation for a camera at ``center`` aimed at ``(target, 0)``.

    Camera convention: +Z forward (viewing direction), +X image-right,
    +Y image-down. Rows of the returned matrix are the camera axes in world.
    ``roll_deg`` rotates the image-plane axes about the optical axis, matching
    the torch reference (``rink.sam_camera.camera_model.look_at_rotation``).
    """
    cx, cy, cz = float(center_xyz[0]), float(center_xyz[1]), float(center_xyz[2])
    fx, fy, fz = float(target_xy[0]) - cx, float(target_xy[1]) - cy, -cz
    fn = math.hypot(fx, fy, fz)
    fx, fy, fz = fx / fn, fy / fn, fz / fn
    ux, uy, uz = float(up[0]), float(up[1]), float(up[2])
    rx = uy * fz - uz * fy
    ry = uz * fx - ux * fz
    rz = ux * fy - uy * fx
    rn = math.hypot(rx, ry, rz)
    rx, ry, rz = rx / rn, ry / rn, rz / rn
    dx = fy * rz - fz * ry
    dy = fz * rx - fx * rz
    dz = fx * ry - fy * rx
    if roll_deg:
        cos_r = math.cos(math.radians(float(roll_deg)))
        sin_r = math.sin(math.radians(float(roll_deg)))
        rx, ry, rz, dx, dy, dz = (
            cos_r * rx + sin_r * dx,
            cos_r * ry + sin_r * dy,
            cos_r * rz + sin_r * dz,
            -sin_r * rx + cos_r * dx,
            -sin_r * ry + cos_r * dy,
            -sin_r * rz + cos_r * dz,
        )
    return np.array(((rx, ry, rz), (dx, dy, dz), (fx, fy, fz)), dtype=float)


def look_at_homography(center_xyz, target_xy, fov_deg, width, height, up=(0.0, 0.0, 1.0), roll_deg: float = 0.0) -> np.ndarray:
    """Homography mapping world XY (inches, z=0) to image pixels.

    For a z=0 plane, ``P_image ~ K [r1 r2 (-R C)] [X, Y, 1]^T``.
    """
    r = look_at_rotation(center_xyz, target_xy, up, roll_deg=roll_deg)
    cx, cy, cz = float(center_xyz[0]), float(center_xyz[1]), float(center_xyz[2])
    f = 0.5 * float(height) / math.tan(math.radians(float(fov_deg)) * 0.5)
    ox = 0.5 * float(width)
    oy = 0.5 * float(height)
    t0 = -(r[0, 0] * cx + r[0, 1] * cy + r[0, 2] * cz)
    t1 = -(r[1, 0] * cx + r[1, 1] * cy + r[1, 2] * cz)
    t2 = -(r[2, 0] * cx + r[2, 1] * cy + r[2, 2] * cz)
    h20, h21, h22 = r[2, 0], r[2, 1], t2
    h = np.array(
        (
            (f * r[0, 0] + ox * h20, f * r[0, 1] + ox * h21, f * t0 + ox * h22),
            (f * r[1, 0] + oy * h20, f * r[1, 1] + oy * h21, f * t1 + oy * h22),
            (h20, h21, h22),
        ),
        dtype=float,
    )
    return h / h[2, 2]


def aim_point_on_ice(h_image_to_rink: np.ndarray, width: int, height: int) -> tuple[float, float]:
    """Rink XY (inches) hit by the principal-point ray - an initial aim point."""
    return image_to_rink(h_image_to_rink, width / 2.0, height / 2.0)


def ground_px_per_inch(h_rink_to_image: np.ndarray, x_in: float, y_in: float) -> float:
    """Isotropic local ground scale sqrt(|det J|) of rink->image at a point."""
    p0 = np.asarray(apply_homography(h_rink_to_image, x_in, y_in))
    px = np.asarray(apply_homography(h_rink_to_image, x_in + 1.0, y_in))
    py = np.asarray(apply_homography(h_rink_to_image, x_in, y_in + 1.0))
    jac = np.column_stack([px - p0, py - p0])
    return float(np.sqrt(abs(np.linalg.det(jac))))
