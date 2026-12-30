from __future__ import annotations

import math

import cv2
import numpy as np

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.rink.projection import look_at_homography, project_world_points
from deephockeyvision.rink.sam_camera import camera_model as cm
from deephockeyvision.rink.sam_camera.dataset import build_frame_input
from deephockeyvision.rink.sam_camera.rink_primitives import FEATURE_FACEOFF_DOT, FEATURE_ICE_SURFACE, focus_primitives
from deephockeyvision.rink.sam_camera.solver import (
    FrameSolution,
    QualityGate,
    SamCameraSolverConfig,
    frame_passes_gate,
    solve_frame,
)
import torch

WIDTH, HEIGHT = 1280, 720
GEOM = t_config.rink_geometry()
TRUE_CENTER = (1180.0, 1930.0, -510.0)
TRUE_TARGET = (1300.0, 520.0)
TRUE_FOV = 17.0
TRUE_ROLL = 1.5


def _true_homography() -> np.ndarray:
    return cm.homography_rink_to_image(
        torch.tensor(TRUE_CENTER, dtype=torch.float64),
        torch.tensor(TRUE_TARGET, dtype=torch.float64),
        torch.tensor(math.radians(TRUE_ROLL), dtype=torch.float64),
        torch.tensor(math.radians(TRUE_FOV), dtype=torch.float64),
        WIDTH, HEIGHT,
    ).numpy()


def _project_true_camera(world: np.ndarray) -> np.ndarray:
    px, _depth = cm.project_points(
        torch.tensor(TRUE_CENTER, dtype=torch.float64),
        torch.tensor(TRUE_TARGET, dtype=torch.float64),
        torch.tensor(math.radians(TRUE_ROLL), dtype=torch.float64),
        torch.tensor(math.radians(TRUE_FOV), dtype=torch.float64),
        torch.tensor(world, dtype=torch.float64),
        WIDTH,
        HEIGHT,
    )
    return px.numpy()


def _render_masks(h: np.ndarray) -> dict[str, np.ndarray]:
    masks = {}
    for feature, world in focus_primitives(h, geometry=GEOM).items():
        m = np.zeros((HEIGHT, WIDTH), np.uint8)
        proj = _project_true_camera(world)
        pts = np.round(proj).astype(np.int32)
        if feature == FEATURE_ICE_SURFACE:
            cv2.fillPoly(m, [pts], 1)
        elif feature == FEATURE_FACEOFF_DOT:
            for u, v in proj:
                if -50 < u < WIDTH + 50 and -50 < v < HEIGHT + 50:
                    cv2.circle(m, (int(round(u)), int(round(v))), 7, 1, -1)
        elif world.shape[1] == 3:
            for z in np.unique(np.round(world[:, 2], 6)):
                lane = world[np.isclose(world[:, 2], z)]
                lane_proj = np.round(_project_true_camera(lane)).astype(np.int32)
                cv2.polylines(m, [lane_proj], False, 1, thickness=9)
        else:
            cv2.polylines(m, [pts], False, 1, thickness=9)
        masks[feature] = m.astype(bool)
    return masks


def _grid_reproj(h_a: np.ndarray, h_b: np.ndarray) -> float:
    grid = np.array([[x, y] for x in np.linspace(200, 2200, 9) for y in np.linspace(120, 900, 6)])
    pa, pb = project_world_points(h_a, grid), project_world_points(h_b, grid)
    inb = (pa[:, 0] > -200) & (pa[:, 0] < WIDTH + 200) & (pa[:, 1] > -200) & (pa[:, 1] < HEIGHT + 200)
    return float(np.median(np.linalg.norm(pa[inb] - pb[inb], axis=1)))


def test_solver_recovers_camera_from_rendered_masks() -> None:
    h_true = _true_homography()
    masks = _render_masks(h_true)
    # A roll-free, displaced prior (what the template matcher would supply).
    h_prior = look_at_homography((1230.0, 1860.0, -540.0), (1410.0, 450.0), 19.5, WIDTH, HEIGHT)
    assert _grid_reproj(h_true, h_prior) > 40.0  # the prior is meaningfully off

    finput = build_frame_input(
        feature_masks=masks, occluder_mask=None, prior_homography=h_prior,
        width=WIDTH, height=HEIGHT, init_fov_deg=19.5, device="cpu",
    )
    cfg = SamCameraSolverConfig(tau_schedule=(24.0, 10.0, 5.0), iters_per_stage=130)
    solution = solve_frame(finput, cfg=cfg)

    # From a 40px+ prior down to a few px (the ~9px-thick rendered masks set the
    # achievable floor); a deeper schedule reaches ~2px but is slower for a test.
    assert _grid_reproj(h_true, solution.homography_rink_to_image) < 6.0
    assert abs(solution.roll_deg - TRUE_ROLL) < 1.5
    assert abs(solution.fov_deg - TRUE_FOV) < 1.0
    assert solution.center_inches[2] < 0


def test_quality_gate() -> None:
    good = FrameSolution(
        center_inches=TRUE_CENTER, target_xy_inches=TRUE_TARGET, roll_deg=1.5, fov_deg=17.0,
        homography_rink_to_image=np.eye(3), homography_image_to_rink=np.eye(3),
        median_residual_px=1.2, p90_residual_px=3.0,
        per_feature_median_px={"a": 1.0}, num_primitive_points=120, camera_confidence=0.8,
    )
    assert frame_passes_gate(good, num_features=5)
    assert not frame_passes_gate(good, num_features=2)  # too few features

    bad = FrameSolution(**{**vars(good), "median_residual_px": 9.0})
    assert not frame_passes_gate(bad, num_features=5)  # chamfer too high

    # Flyaway: low chamfer but the solve moved far from the trusted prior.
    near = FrameSolution(**{**vars(good), "prior_deviation_px": 12.0})
    flyaway = FrameSolution(**{**vars(good), "prior_deviation_px": 80.0})
    assert frame_passes_gate(near, num_features=5)
    assert not frame_passes_gate(flyaway, num_features=5)
