import numpy as np
import pytest
import torch

from deephockeyvision.rink.sam_camera.camera_model import homography_rink_to_image
from deephockeyvision.tracking.camera_geometry import (
    CameraParams,
    apply_homography_points,
    reproject_uv_to_rink,
)

WIDTH, HEIGHT = 1280, 720


def _random_params(rng) -> CameraParams:
    center = (rng.uniform(600, 1800), rng.uniform(1500, 2600), rng.uniform(-900, -400))
    target = (rng.uniform(400, 2000), rng.uniform(200, 800))
    return CameraParams(center, target, rng.uniform(-2, 2), rng.uniform(15, 40))


def test_matches_torch_reference_with_roll():
    rng = np.random.default_rng(7)
    for _ in range(10):
        p = _random_params(rng)
        h_np = p.rink_to_image(WIDTH, HEIGHT)
        h_torch = homography_rink_to_image(
            torch.tensor(p.center, dtype=torch.float64),
            torch.tensor(p.target, dtype=torch.float64),
            torch.tensor(np.radians(p.roll_deg), dtype=torch.float64),
            torch.tensor(np.radians(p.fov_deg), dtype=torch.float64),
            WIDTH,
            HEIGHT,
        ).numpy()
        assert np.allclose(h_np, h_torch, atol=1e-9)


def test_uv_rink_roundtrip():
    rng = np.random.default_rng(3)
    p = _random_params(rng)
    rink_pts = rng.uniform((200, 100), (2200, 900), size=(50, 2))
    uv = apply_homography_points(p.rink_to_image(WIDTH, HEIGHT), rink_pts)
    back = reproject_uv_to_rink(p, WIDTH, HEIGHT, uv)
    assert np.allclose(back, rink_pts, atol=1e-6)


def test_from_record_parses_batch_json_camera():
    record = {
        "fov_deg": 24.5,
        "roll_deg": 0.7,
        "center_inches": [1200.0, 2200.0, -700.0],
        "target_xy_inches": [1150.0, 500.0],
        "chamfer_median_px": 2.1,
        "prior_deviation_px": 1.0,
    }
    p = CameraParams.from_record(record)
    assert p.center == (1200.0, 2200.0, -700.0)
    assert p.target == (1150.0, 500.0)
    assert p.roll_deg == pytest.approx(0.7)
    assert p.fov_deg == pytest.approx(24.5)
