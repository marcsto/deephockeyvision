from __future__ import annotations

import numpy as np

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.rink.projection import look_at_homography, project_world_points
from deephockeyvision.rink.sam_camera import rink_primitives as rp

WIDTH, HEIGHT = 1280, 720
GEOM = t_config.rink_geometry()


def test_focus_primitives_has_all_features_with_expected_shapes() -> None:
    h = look_at_homography((1200.0, 1900.0, -500.0), (1300.0, 520.0), 17.0, WIDTH, HEIGHT)
    prims = rp.focus_primitives(h, geometry=GEOM)
    assert set(prims) == set(rp.FOCUS_FEATURES)
    assert rp.FEATURE_ICE_SURFACE not in prims  # ice_surface dropped from the solve
    assert prims[rp.FEATURE_FACEOFF_DOT].shape == (8, 2)
    assert prims[rp.FEATURE_KICKPLATE].ndim == 2 and prims[rp.FEATURE_KICKPLATE].shape[1] == 3
    assert prims[rp.FEATURE_BLUE_LINE].ndim == 2 and prims[rp.FEATURE_BLUE_LINE].shape[1] == 2


def test_rink_perimeter_is_closed_loop_spanning_rink() -> None:
    # Retained for the near-ice experiment though ice_surface is not a focus feature.
    perim = rp.rink_perimeter(GEOM)
    assert perim[:, 0].min() < 1.0 and perim[:, 0].max() > GEOM["length"] - 1.0


def test_faceoff_circle_rings_lie_on_the_end_circle_radius() -> None:
    circles = rp.faceoff_circle_rings(GEOM)
    assert circles.shape == (4 * 120, 2)
    centers = np.asarray([[s["x"], s["y"]] for s in GEOM["faceoff"]["end_circles"]], float)
    nearest = np.linalg.norm(circles[:, None, :] - centers[None, :, :], axis=2).min(axis=1)
    assert np.allclose(nearest, GEOM["faceoff"]["circle_radius"], atol=1e-6)


def test_center_circle_ring_lies_on_the_centre_circle_radius() -> None:
    ring = rp.center_circle_ring(GEOM)
    c = GEOM["faceoff"]["center"]
    d = np.linalg.norm(ring - np.asarray([c["x"], c["y"]], float), axis=1)
    assert np.allclose(d, c["circle_radius"], atol=1e-6)


def test_crease_outlines_have_straight_sides_and_front_arc() -> None:
    out = rp.crease_outlines(GEOM)
    assert out.shape == (2 * (16 + 64 + 16), 2)
    goal_centers = np.asarray([[g["line_x"], g["center_y"]] for g in GEOM["goals"]], float)
    d = np.linalg.norm(out[:, None, :] - goal_centers[None, :, :], axis=2).min(axis=1)
    # the front arc sits at the crease radius; the straight sides run in nearer.
    assert np.isclose(d.max(), GEOM["crease"]["radius"], atol=1.0)
    assert d.min() < GEOM["crease"]["radius"] - 5.0
    # the sides span the full crease width at the goal line.
    half = GEOM["crease"]["width"] / 2.0
    cy = GEOM["goals"][0]["center_y"]
    assert np.isclose(out[:, 1].max(), cy + half, atol=1.0)
    assert np.isclose(out[:, 1].min(), cy - half, atol=1.0)


def test_far_board_line_is_the_one_projecting_higher() -> None:
    # Camera at large +y sees the y=0 board as far (smaller image v).
    h = look_at_homography((1200.0, 1900.0, -500.0), (1200.0, 510.0), 17.0, WIDTH, HEIGHT)
    far = rp.far_board_line(GEOM, h)
    lo, hi = rp.long_board_lines(GEOM)
    far_v = project_world_points(h, far)[:, 1].mean()
    other = hi if np.allclose(far, lo) else lo
    other_v = project_world_points(h, other)[:, 1].mean()
    assert far_v < other_v
    assert np.isclose(far[:, 1].mean(), 0.0)  # the y=0 long board


def test_bounded_vertical_line_runs_board_to_board() -> None:
    line = rp.bounded_vertical_line(GEOM["center_line_x"], GEOM, n=50)
    assert np.isclose(line[0, 1], 0.0, atol=1e-6)
    assert np.isclose(line[-1, 1], GEOM["width"], atol=1e-6)
    assert np.allclose(line[:, 0], GEOM["center_line_x"])


def test_board_perimeter_uses_nhl_corner_radius() -> None:
    perim = rp.board_perimeter_xy(GEOM)
    length, width, radius = GEOM["length"], GEOM["width"], GEOM["corner_radius"]
    assert np.isclose(perim[:, 0].min(), 0.0, atol=1e-6)
    assert np.isclose(perim[:, 0].max(), length, atol=1e-6)
    assert np.isclose(perim[:, 1].min(), 0.0, atol=1e-6)
    assert np.isclose(perim[:, 1].max(), width, atol=1e-6)

    top_right = perim[(perim[:, 0] >= length - radius) & (perim[:, 1] <= radius)]
    assert len(top_right) > 20
    dist = np.linalg.norm(top_right - np.asarray([length - radius, radius]), axis=1)
    assert np.allclose(dist, radius, atol=1e-6)


def test_far_kickplate_is_vertical_and_includes_corner_curve() -> None:
    h = look_at_homography((1200.0, 1900.0, -500.0), (1200.0, 510.0), 17.0, WIDTH, HEIGHT)
    kick = rp.far_kickplate_surface(GEOM, h)
    assert kick.ndim == 2 and kick.shape[1] == 3

    expected_z = np.asarray(rp.kickplate_z_values(GEOM))
    assert np.allclose(np.unique(np.round(kick[:, 2], 6)), np.sort(expected_z))
    assert (expected_z < 0.0).all()

    xy = kick[:, :2]
    radius = GEOM["corner_radius"]
    length = GEOM["length"]
    top_corner = xy[((xy[:, 0] < radius) | (xy[:, 0] > length - radius)) & (xy[:, 1] > 0.0) & (xy[:, 1] < radius)]
    assert len(top_corner) > 0
