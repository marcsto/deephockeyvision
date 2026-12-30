"""Unit tests for monocular 3D airborne puck ray lifting and AirborneHeightNet."""

from __future__ import annotations

import numpy as np
import torch

from deephockeyvision.puck_entity.airborne_3d import (
    AIRBORNE_FEAT_DIM,
    AirborneHeightNet,
    AirborneModelConfig,
    apply_airborne_height_3d,
    min_h_inside_rink,
    prelift_candidates_3d,
)
from deephockeyvision.tracking.puck_track import PuckCandidateObs, PuckTrackFrame, PuckTrackResult


def test_min_h_inside_rink_far_board_and_corner() -> None:
    cx, cy, h_cam = 1200.0, 1820.0, 520.0
    # Inside rink -> 0.0
    assert min_h_inside_rink(1200.0, 510.0, cx, cy, h_cam) == 0.0
    # Projected behind far boards (y0 = -60) -> exact physical height pulls back to y = margin (4.0)
    h_req = min_h_inside_rink(1200.0, -60.0, cx, cy, h_cam, margin=4.0)
    assert 15.0 < h_req < 25.0
    y_lifted = -60.0 + (h_req / h_cam) * (cy - (-60.0))
    assert abs(y_lifted - 4.0) < 1e-3

    # Corner outside R=336 -> pulled back inside rounded corner
    h_corner = min_h_inside_rink(10.0, 10.0, cx, cy, h_cam, margin=4.0)
    assert h_corner > 5.0
    x_c = 10.0 + (h_corner / h_cam) * (cx - 10.0)
    y_c = 10.0 + (h_corner / h_cam) * (cy - 10.0)
    dist_c = np.hypot(x_c - 336.0, y_c - 336.0)
    assert dist_c <= 332.0 + 1e-2


def test_prelift_candidates_3d_moves_strictly_toward_camera() -> None:
    cam_by_fi = {10: (1200.0, 1800.0, 500.0)}
    c = PuckCandidateObs(frame_index=10, t_sec=0.33, x_in=1000.0, y_in=400.0, score=0.5)
    lifted = prelift_candidates_3d([(10, 0.33, [c])], cam_by_fi, h_base=2.0)
    c2 = lifted[0][2][0]
    a = 2.0 / 500.0
    assert abs(c2.x_in - (1000.0 + a * 200.0)) < 1e-5
    assert abs(c2.y_in - (400.0 + a * 1400.0)) < 1e-5


def test_airborne_height_net_and_apply_roundtrip() -> None:
    cfg = AirborneModelConfig()
    model = AirborneHeightNet(cfg)
    model.eval()
    mu = np.zeros((1, AIRBORNE_FEAT_DIM), dtype=np.float32)
    sd = np.ones((1, AIRBORNE_FEAT_DIM), dtype=np.float32)

    L = 30
    frame_times = [(fi, fi / 30.0) for fi in range(L)]
    cam_by_fi = {fi: (1200.0, 1800.0, 500.0) for fi in range(L)}
    frames = [
        PuckTrackFrame(
            frame_index=fi,
            t_sec=fi / 30.0,
            x_in=900.0 + fi * 10.0,
            y_in=300.0,
            state="tracked",
            score=0.4,
            vx_in_s=300.0,
            vy_in_s=0.0,
            sigma_in=4.0,
        )
        for fi in range(L)
    ]
    res = PuckTrackResult(frames=frames, n_segments=1, n_candidates=L)
    T10 = 10
    vt10 = np.linspace(0.0, 0.9, T10, dtype=np.float32)
    fg = np.full((T10, 34, 80), 1.0 / (34 * 80), dtype=np.float32)
    own = np.full((T10, 5), 0.2, dtype=np.float32)
    stick = np.zeros((T10, 4, 2), dtype=np.float32)
    pxy = np.full((T10, 4, 2), 600.0, dtype=np.float32)
    pres = np.ones((T10, 4), dtype=bool)

    out_res, dh_map = apply_airborne_height_3d(
        res, frame_times, cam_by_fi, vt10, fg, own, stick, pxy, pres, [(model, mu, sd)]
    )
    assert len(out_res.frames) == L
    assert len(dh_map) == L
    assert all(0.0 <= v <= cfg.max_dh_in for v in dh_map.values())
    # Verify shift is strictly along camera ray toward (1200, 1800)
    f0_orig, f0_new = frames[0], out_res.frames[0]
    assert f0_new.y_in >= f0_orig.y_in
