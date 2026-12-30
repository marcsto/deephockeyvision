from __future__ import annotations

import numpy as np

from deephockeyvision.rink.projection import (
    image_to_rink,
    invert_homography,
    look_at_homography,
    project_world_points,
)

WIDTH, HEIGHT = 1280, 720
CENTER = (1200.0, -1500.0, 600.0)  # behind the top board, ~50 ft up (inches)
TARGET = (1200.0, 510.0)  # center ice
FOV = 20.0


def test_world_image_world_roundtrip() -> None:
    h = look_at_homography(CENTER, TARGET, FOV, WIDTH, HEIGHT)
    h_inv = invert_homography(h)
    world = np.asarray([[1200.0, 510.0], [372.0, 246.0], [2028.0, 774.0], [900.0, 510.0]])
    image = project_world_points(h, world)
    for (wx, wy), (u, v) in zip(world, image, strict=True):
        back = image_to_rink(h_inv, u, v)
        assert back[0] == np.float64(back[0])
        assert np.allclose(back, (wx, wy), atol=1e-4)


def test_bbox_bottom_center_maps_back_to_rink() -> None:
    h = look_at_homography(CENTER, TARGET, FOV, WIDTH, HEIGHT)
    h_inv = invert_homography(h)
    # An image anchor maps to some rink point, which re-projects to the same pixel.
    u, v = 700.0, 400.0
    rink_xy = image_to_rink(h_inv, u, v)
    reprojected = project_world_points(h, [rink_xy])[0]
    assert np.allclose(reprojected, (u, v), atol=1e-4)
