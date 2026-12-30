"""Public coordinates: feet from centre ice on NHL play-by-play axes."""

import numpy as np

from deephockeyvision.bundle import coords
from deephockeyvision.tracking.camera_geometry import CameraParams, apply_homography_points


def test_rink_landmarks_map_to_nhl_feet():
    assert coords.x_ft(1200) == 0 and coords.y_ft(510) == 0          # centre ice
    assert coords.x_ft(0) == -100 and coords.x_ft(2400) == 100        # end boards
    assert coords.y_ft(0) == 42.5 and coords.y_ft(1020) == -42.5      # far / near boards
    assert coords.x_ft(1200 + 89 * 12) == 89                           # goal line


def test_matches_the_measured_play_by_play_mapping():
    # possession.pbp (pbp_map_v001): x_in = 1200 + 12 x_ft, y_in = 510 - 12 y_ft
    for x, y in ((69.0, 22.0), (-31.0, -40.5), (0.0, 0.0)):
        x_in, y_in = 1200 + 12 * x, 510 - 12 * y
        assert np.isclose(coords.x_ft(x_in), x) and np.isclose(coords.y_ft(y_in), y)


def test_velocities_and_heights_follow_the_axes():
    assert coords.vx_ft(120) == 10 and coords.vy_ft(120) == -10
    assert coords.height_ft(-480) == 40          # internal z points into the ice
    assert coords.length_ft(24) == 2


def test_homography_in_feet_lands_on_the_same_pixel():
    camera = CameraParams((1199.3, 1930.1, -466.6), (1527.7, 529.6), 0.1, 32.0)
    h_in = camera.rink_to_image(1280, 720)
    h_ft = coords.image_from_rink_feet(h_in)
    assert h_ft[2, 2] == 1.0
    pts_in = np.array([[1300.0, 400.0], [900.0, 700.0], [1700.0, 120.0]])
    pts_ft = np.column_stack([coords.x_ft(pts_in[:, 0]), coords.y_ft(pts_in[:, 1])])
    assert np.allclose(apply_homography_points(h_in, pts_in), apply_homography_points(h_ft, pts_ft), atol=1e-6)


def test_the_way_back_to_inches_inverts_every_conversion():
    for v in (733.0, -12.5, 2400.0):
        assert np.isclose(coords.x_in(coords.x_ft(v)), v) and np.isclose(coords.y_in(coords.y_ft(v)), v)
        assert np.isclose(coords.vx_in(coords.vx_ft(v)), v) and np.isclose(coords.vy_in(coords.vy_ft(v)), v)
        assert np.isclose(coords.length_in(coords.length_ft(v)), v) and np.isclose(coords.height_in(coords.height_ft(v)), v)
    h = np.array([[1.1, 0.2, 300.0], [0.05, -0.9, 400.0], [1e-4, 2e-4, 1.0]])
    assert np.allclose(coords.image_from_rink_inches(coords.image_from_rink_feet(h)), h)
