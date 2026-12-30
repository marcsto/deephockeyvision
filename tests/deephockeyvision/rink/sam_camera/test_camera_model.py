from __future__ import annotations

import math

import numpy as np
import torch

from deephockeyvision.rink.projection import look_at_homography, project_world_points
from deephockeyvision.rink.sam_camera import camera_model as cm

WIDTH, HEIGHT = 1280, 720
CENTER = (1200.0, 1900.0, -500.0)  # negative-z branch (project/Unity convention)
TARGET = (1300.0, 520.0)
FOV_DEG = 17.0
WORLD = np.asarray([[1300.0, 520.0], [372.0, 246.0], [2028.0, 774.0], [960.0, 510.0], [600.0, 100.0]])


def _t(value, dtype=torch.float64):
    return torch.tensor(value, dtype=dtype)


def test_homography_matches_numpy_lookat_when_roll_zero() -> None:
    h_np = look_at_homography(CENTER, TARGET, FOV_DEG, WIDTH, HEIGHT)
    h_t = cm.homography_rink_to_image(
        _t(CENTER), _t(TARGET), _t(0.0), _t(math.radians(FOV_DEG)), WIDTH, HEIGHT
    ).numpy()
    assert np.abs(h_np - h_t).max() < 1e-9


def test_project_points_matches_homography_apply() -> None:
    h_np = look_at_homography(CENTER, TARGET, FOV_DEG, WIDTH, HEIGHT)
    px_np = project_world_points(h_np, WORLD)
    px_t, depth = cm.project_points(
        _t(CENTER), _t(TARGET), _t(0.0), _t(math.radians(FOV_DEG)), _t(WORLD), WIDTH, HEIGHT
    )
    assert np.abs(px_np - px_t.numpy()).max() < 1e-6
    # All rink points are in front of the camera.
    assert (depth.numpy() > 0).all()


def test_project_points_accepts_true_world_xyz() -> None:
    world_xyz = np.asarray([[1200.0, 0.0, 0.0], [1200.0, 0.0, -8.0], [1200.0, 0.0, -16.0]])
    px, depth = cm.project_points(
        _t(CENTER), _t(TARGET), _t(0.0), _t(math.radians(FOV_DEG)), _t(world_xyz), WIDTH, HEIGHT
    )
    assert (depth.numpy() > 0).all()
    # Vertical kickplate samples must not collapse to the ice-plane projection.
    assert np.linalg.norm(px.numpy()[0] - px.numpy()[-1]) > 0.1


def test_rotation_is_orthonormal_and_roll_preserves_optical_axis() -> None:
    r0 = cm.look_at_rotation(_t(CENTER), _t(TARGET), _t(0.0)).numpy()
    rr = cm.look_at_rotation(_t(CENTER), _t(TARGET), _t(0.4)).numpy()
    assert np.allclose(r0 @ r0.T, np.eye(3), atol=1e-9)
    assert np.isclose(np.linalg.det(rr), 1.0, atol=1e-9)
    # Roll rotates the image plane but not the viewing direction.
    assert np.allclose(r0[2], rr[2], atol=1e-9)
    assert not np.allclose(r0[0], rr[0], atol=1e-3)


def test_gradients_flow_to_all_parameters() -> None:
    center = _t(CENTER).requires_grad_(True)
    target = _t(TARGET).requires_grad_(True)
    roll = _t(0.1).requires_grad_(True)
    fov = _t(math.radians(FOV_DEG)).requires_grad_(True)
    px, _ = cm.project_points(center, target, roll, fov, _t(WORLD), WIDTH, HEIGHT)
    px.sum().backward()
    for grad in (center.grad, target.grad, roll.grad, fov.grad):
        assert grad is not None and torch.isfinite(grad).all()
        assert grad.abs().sum() > 0
