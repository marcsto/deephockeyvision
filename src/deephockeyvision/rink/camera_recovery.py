"""Recover per-arena camera geometry by decomposing a plane homography.

Given a homography ``H`` mapping rink-plane points (inches, z=0) to image pixels
and the vertical field of view, recover the camera pose ``[R | t]`` and the
camera center ``C = -R^T t`` in rink inches. Because the center is fixed per
arena, decomposed centers from many frames/clips are averaged for stability.

This is the self-contained "primary method" from the plan; the Unity
``camInit``/``rink-params`` centers are a cross-check.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from deephockeyvision.rink.projection import intrinsics_from_fov


@dataclass(frozen=True)
class RecoveredPose:
    center_inches: tuple[float, float, float]
    rotation: np.ndarray  # world->camera 3x3
    translation: np.ndarray  # world->camera 3-vector
    fov_deg: float


def _orthonormalize(matrix: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(matrix)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    return rotation


def decompose_plane_homography(
    h: np.ndarray,
    fov_deg: float,
    width: int,
    height: int,
    *,
    require_height_positive: bool = True,
) -> RecoveredPose:
    """Decompose a rink-plane->image homography into a camera pose.

    The camera center is returned in the same units as the homography's world
    side (inches). ``require_height_positive`` resolves the two-fold sign
    ambiguity by assuming the camera sits above the ice (``z > 0``).
    """
    h = np.asarray(h, dtype=float)
    k = intrinsics_from_fov(fov_deg, width, height)
    b = np.linalg.inv(k) @ h

    # Scale so the first two columns are unit-norm rotation columns.
    scale = 1.0 / ((np.linalg.norm(b[:, 0]) + np.linalg.norm(b[:, 1])) / 2.0)
    # Sign: world origin must be in front of the camera (positive depth).
    if b[2, 2] < 0:
        scale = -scale

    r1 = scale * b[:, 0]
    r2 = scale * b[:, 1]
    r3 = np.cross(r1, r2)
    rotation = _orthonormalize(np.stack([r1, r2, r3], axis=1))
    translation = scale * b[:, 2]
    center = -rotation.T @ translation

    if require_height_positive and center[2] < 0:
        # Flip the sign branch and re-decompose.
        scale = -scale
        r1 = scale * b[:, 0]
        r2 = scale * b[:, 1]
        r3 = np.cross(r1, r2)
        rotation = _orthonormalize(np.stack([r1, r2, r3], axis=1))
        translation = scale * b[:, 2]
        center = -rotation.T @ translation

    return RecoveredPose(
        center_inches=(float(center[0]), float(center[1]), float(center[2])),
        rotation=rotation,
        translation=translation,
        fov_deg=float(fov_deg),
    )


def robust_mean_center(centers: list[tuple[float, float, float]], *, max_iter: int = 5) -> tuple[float, float, float]:
    """Outlier-resistant mean of per-frame camera centers (iterative trimming)."""
    pts = np.asarray(centers, dtype=float)
    if len(pts) == 0:
        raise ValueError("No centers to average")
    keep = np.ones(len(pts), dtype=bool)
    mean = pts.mean(axis=0)
    for _ in range(max_iter):
        dist = np.linalg.norm(pts - mean, axis=1)
        median = np.median(dist[keep]) if keep.any() else 0.0
        threshold = max(median * 2.5, 1.0)
        new_keep = dist <= threshold
        if new_keep.sum() == 0:
            break
        mean = pts[new_keep].mean(axis=0)
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    return (float(mean[0]), float(mean[1]), float(mean[2]))
