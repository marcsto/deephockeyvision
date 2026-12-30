from __future__ import annotations

import math

import numpy as np
import torch

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.rink.sam_camera import camera_model as cm
from deephockeyvision.rink.sam_camera.batched import (
    _project_points_batched,
    build_chunk_pack,
    solve_frames_warm_batched,
)
from deephockeyvision.rink.sam_camera.dataset import build_frame_input
from deephockeyvision.rink.sam_camera.solver import SamCameraSolverConfig, solve_frame

from .test_solver import (
    HEIGHT,
    WIDTH,
    TRUE_CENTER,
    TRUE_FOV,
    TRUE_TARGET,
    _grid_reproj,
    _render_masks,
    _true_homography,
)

GEOM = t_config.rink_geometry()


def _perturbed_prior() -> np.ndarray:
    h = cm.homography_rink_to_image(
        torch.tensor([TRUE_CENTER[0] + 14.0, TRUE_CENTER[1] - 10.0, TRUE_CENTER[2] + 6.0], dtype=torch.float64),
        torch.tensor([TRUE_TARGET[0] + 25.0, TRUE_TARGET[1] - 12.0], dtype=torch.float64),
        torch.tensor(0.0, dtype=torch.float64),
        torch.tensor(math.radians(TRUE_FOV + 0.4), dtype=torch.float64),
        WIDTH,
        HEIGHT,
    ).numpy()
    return h


def _frame_input():
    masks = _render_masks(_true_homography())
    return build_frame_input(
        feature_masks=masks,
        occluder_mask=None,
        prior_homography=_perturbed_prior(),
        width=WIDTH,
        height=HEIGHT,
        init_fov_deg=TRUE_FOV + 0.4,
        geometry=GEOM,
    )


def test_project_points_batched_matches_reference():
    torch.manual_seed(0)
    k, n = 3, 40
    center = torch.tensor([[1180.0, 1930.0, -510.0], [1200.0, 1900.0, -490.0], [1150.0, 1950.0, -520.0]])
    target = torch.tensor([[1300.0, 520.0], [900.0, 400.0], [1700.0, 600.0]])
    roll = torch.tensor([0.01, -0.02, 0.0])
    fov = torch.tensor([math.radians(17.0), math.radians(12.0), math.radians(25.0)])
    world = torch.rand(k, n, 3) * torch.tensor([2400.0, 1020.0, 0.0]) - torch.tensor([0.0, 0.0, 0.0])
    px_b, depth_b = _project_points_batched(center, target, roll, fov, world, WIDTH, HEIGHT)
    for i in range(k):
        px_r, depth_r = cm.project_points(center[i], target[i], roll[i], fov[i], world[i], WIDTH, HEIGHT)
        assert torch.allclose(px_b[i], px_r, atol=1e-3), f"frame {i} pixel mismatch"
        assert torch.allclose(depth_b[i], depth_r, atol=1e-4)


def test_chunk_pack_covers_all_evidence():
    finput = _frame_input()
    pack = build_chunk_pack([finput, finput], SamCameraSolverConfig().feature_weights, fine=True)
    assert pack is not None
    total_rows = sum(b.row_valid.shape[0] for b in pack.buckets)
    assert total_rows == 2 * len([f for f in finput.primitives if f in finput.has_evidence])
    total_points = int(sum(b.row_valid.sum() for b in pack.buckets))
    per_frame_points = sum(int(finput.primitives[f].shape[0]) for f in finput.primitives if f in finput.has_evidence)
    assert total_points == 2 * per_frame_points


def test_batched_warm_matches_sequential_solve():
    finput = _frame_input()
    cfg = SamCameraSolverConfig.warm_start()
    init_center = finput.init_center
    per_init = (finput.init_target_xy, 0.0, math.radians(finput.init_fov_deg))

    seq = solve_frame(finput, center_init=init_center, cfg=cfg)
    k = 3
    batched = solve_frames_warm_batched([finput] * k, [init_center] * k, [per_init] * k, cfg)
    assert len(batched) == k
    for sol in batched:
        # Same input + same init in every slot: each must land where the
        # sequential solve landed (small optimizer-order differences allowed).
        assert _grid_reproj(sol.homography_rink_to_image, seq.homography_rink_to_image) < 1.0
        assert abs(sol.median_residual_px - seq.median_residual_px) < 0.5
        assert sol.num_primitive_points > 0
    # And the solve must actually be good: near the true camera.
    for sol in batched:
        assert _grid_reproj(sol.homography_rink_to_image, _true_homography()) < 4.0


def test_batched_stats_match_sequential_fields():
    finput = _frame_input()
    cfg = SamCameraSolverConfig.warm_start()
    per_init = (finput.init_target_xy, 0.0, math.radians(finput.init_fov_deg))
    sol = solve_frames_warm_batched([finput], [finput.init_center], [per_init], cfg)[0]
    assert set(sol.per_feature_median_px) == set(f for f in finput.primitives if f in finput.has_evidence)
    assert math.isfinite(sol.prior_deviation_px)
