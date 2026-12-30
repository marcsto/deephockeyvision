"""Camera sources for dense mining: batch payloads + (rejected) anchor lerp."""

from __future__ import annotations

import numpy as np
import pytest

from deephockeyvision.puck.camera_interp import (
    AnchorCameraInterpolator,
    BatchCameraSource,
    calibrate_clip,
)
from deephockeyvision.puck.candidates import CameraParams, PuckAnchor
from deephockeyvision.rink.projection import invert_homography, look_at_homography, project_world_points


def _anchor(t: float, camera: CameraParams, source: str = "sam_camera") -> PuckAnchor:
    h = look_at_homography(camera.center_xyz, camera.target_xy, camera.fov_deg, 1280, 720, roll_deg=camera.roll_deg)
    return PuckAnchor(
        frame_index=int(t * 60),
        video_time_sec=t,
        image_width=1280,
        image_height=720,
        image_path=None,
        h_image_to_rink=invert_homography(h),
        h_rink_to_image=h,
        camera_source=source,
        camera=camera if source == "sam_camera" else None,
        candidates=(),
    )


CAM_A = CameraParams(center_xyz=(1000.0, 2400.0, -400.0), target_xy=(1000.0, 500.0), roll_deg=0.0, fov_deg=24.0)
CAM_B = CameraParams(center_xyz=(1200.0, 2400.0, -400.0), target_xy=(1400.0, 500.0), roll_deg=1.0, fov_deg=26.0)


def test_interpolator_midpoint_and_snap():
    interp = AnchorCameraInterpolator([_anchor(1.0, CAM_A), _anchor(2.0, CAM_B)])
    mid = interp.camera_at(1.5, 1280, 720)
    assert mid is not None and mid.camera_source == "interp"
    assert mid.camera.center_xyz[0] == pytest.approx(1100.0)
    assert mid.camera.target_xy[0] == pytest.approx(1200.0)
    assert mid.camera.fov_deg == pytest.approx(25.0)
    snap = interp.camera_at(1.0, 1280, 720)
    assert snap is not None and snap.camera_source == "sam_camera"
    assert snap.bracket_gap_sec == 0.0


def test_interpolator_never_extrapolates_or_bridges_big_gaps():
    interp = AnchorCameraInterpolator([_anchor(1.0, CAM_A), _anchor(2.0, CAM_B)])
    assert interp.camera_at(0.5, 1280, 720) is None
    assert interp.camera_at(2.5, 1280, 720) is None
    wide = AnchorCameraInterpolator([_anchor(1.0, CAM_A), _anchor(9.0, CAM_B)], max_gap_sec=2.0)
    assert wide.camera_at(5.0, 1280, 720) is None
    # template anchors never participate
    assert AnchorCameraInterpolator([_anchor(1.0, CAM_A, source="template")]).n_gated == 0


def test_calibrate_clip_reports_small_error_for_smooth_pan():
    # camera params move linearly -> leave-one-out interp error ~ 0
    cams = [
        CameraParams((1000.0 + 100 * i, 2400.0, -400.0), (1000.0 + 150 * i, 500.0), 0.0, 24.0 + i)
        for i in range(3)
    ]
    rows = calibrate_clip([_anchor(1.0 + 0.5 * i, c) for i, c in enumerate(cams)])
    assert len(rows) == 1
    assert rows[0]["err_in_p50"] < 1.0


def _batch_payload(frames: list[dict]) -> dict:
    return {"clip_id": "test", "stride": 4, "frame_size": [1280, 720], "frames": frames}


def _batch_frame(index: int, camera: CameraParams, passed: bool = True) -> dict:
    return {
        "frame_index": index,
        "video_time_sec": index / 60.0,
        "passed_gate": passed,
        "camera": {
            "center_inches": list(camera.center_xyz),
            "target_xy_inches": list(camera.target_xy),
            "roll_deg": camera.roll_deg,
            "fov_deg": camera.fov_deg,
        },
    }


def test_batch_source_serves_nearest_within_stride():
    src = BatchCameraSource(_batch_payload([_batch_frame(0, CAM_A), _batch_frame(4, CAM_B)]))
    ctx = src.camera_at_frame(1, 1280, 720)
    assert ctx is not None and ctx.camera_source == "batch"
    assert ctx.camera.center_xyz[0] == pytest.approx(CAM_A.center_xyz[0])  # nearest, not interpolated
    expected = look_at_homography(CAM_A.center_xyz, CAM_A.target_xy, CAM_A.fov_deg, 1280, 720)
    assert np.allclose(ctx.h_rink_to_image, expected)
    assert src.camera_at_frame(40, 1280, 720) is None  # beyond stride distance


def test_nonbroadcast_boundary_cannot_borrow_adjacent_trusted_camera():
    payload = _batch_payload([
        {**_batch_frame(4, CAM_A, passed=False), "camera_trust": "non_broadcast"},
        {**_batch_frame(8, CAM_B), "camera_trust": "broadcast"},
    ])
    src = BatchCameraSource(payload)
    assert src.camera_at_frame(4, 1280, 720) is None
    assert src.camera_at_frame(6, 1280, 720) is None
    assert src.camera_at_frame(8, 1280, 720) is not None
    # Explicit diagnostics can still inspect the rejected camera itself.
    assert BatchCameraSource(payload, require_gate=False).camera_at_frame(4, 1280, 720)


def test_batch_source_respects_gate_and_scales_resolution():
    # the failed-gate frame is the only one near index 0: excluded, not served
    src = BatchCameraSource(_batch_payload([_batch_frame(0, CAM_A, passed=False), _batch_frame(40, CAM_B)]))
    assert src.camera_at_frame(0, 1280, 720) is None
    ctx_full = src.camera_at_frame(40, 1280, 720)
    ctx_half = src.camera_at_frame(40, 640, 360)
    pt = project_world_points(ctx_full.h_rink_to_image, np.asarray([[1200.0, 500.0]]))[0]
    pt_half = project_world_points(ctx_half.h_rink_to_image, np.asarray([[1200.0, 500.0]]))[0]
    assert pt_half[0] == pytest.approx(pt[0] / 2.0, abs=0.01)
    assert pt_half[1] == pytest.approx(pt[1] / 2.0, abs=0.01)
