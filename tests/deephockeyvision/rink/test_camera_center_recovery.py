from __future__ import annotations

import numpy as np

from deephockeyvision.rink.camera_recovery import decompose_plane_homography, robust_mean_center
from deephockeyvision.rink.projection import look_at_homography

WIDTH, HEIGHT = 1280, 720


def test_decomposition_recovers_known_center() -> None:
    center = (1100.0, -1400.0, 620.0)
    target = (1250.0, 540.0)
    fov = 18.0
    h = look_at_homography(center, target, fov, WIDTH, HEIGHT)

    pose = decompose_plane_homography(h, fov, WIDTH, HEIGHT)

    assert pose.center_inches[2] > 0  # camera above the ice
    assert np.allclose(pose.center_inches, center, rtol=1e-3, atol=1.0)


def test_robust_mean_center_ignores_outlier() -> None:
    centers = [(1200.0, -1500.0, 600.0)] * 5 + [(9000.0, 9000.0, 9000.0)]
    mean = robust_mean_center(centers)
    assert np.allclose(mean, (1200.0, -1500.0, 600.0), atol=1.0)
