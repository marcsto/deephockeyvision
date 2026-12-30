"""Tests for active broadcast viewport detection and viewport-scoped camera agreement."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.rink.sam_camera import rink_primitives as prim
from deephockeyvision.rink.sam_camera.camera_model import project_points
from deephockeyvision.tracking import camera_trust
from deephockeyvision.tracking.camera_geometry import CameraParams
from deephockeyvision.tracking.smooth_clips import (
    DEFAULT_VIEWPORT_AWARE_TRUST,
    _make_trust_scorer,
    _viewport_aware_trust_enabled,
)
from deephockeyvision.tracking.viewport_crop import (
    detect_active_viewport,
    detect_viewport_from_frames,
    frame_agreement_in_viewport,
)


def _synthetic_frames(
    n: int,
    *,
    w: int = 960,
    h: int = 540,
    box: tuple[int, int, int, int] = (0, 0, 960, 540),
    bg_bgr: tuple[int, int, int] = (20, 20, 22),
    seed: int = 42,
    static_inside: bool = False,
    scorebug: bool = False,
    tab_spinner: bool = False,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = box
    base_inside = rng.integers(30, 240, size=(y1 - y0, x1 - x0, 3), dtype=np.uint8)
    frames: list[np.ndarray] = []
    for k in range(n):
        img = np.empty((h, w, 3), dtype=np.uint8)
        img[:] = bg_bgr
        # Paint static horizontal chrome stripes and a right-edge scrollbar when bordered
        if y0 >= 20:
            img[: y0 // 2, :] = (235, 235, 238) if bg_bgr[0] > 128 else (42, 42, 46)
            img[y0 // 2 : y0, :] = (210, 210, 214) if bg_bgr[0] > 128 else (32, 32, 36)
        if x1 <= w - 16:
            img[y0:y1, w - 12 : w - 2] = (140, 140, 145)
        if tab_spinner and y0 >= 20:
            # Tiny blinking indicator (2% of width) in top chrome bar
            img[6:14, 18:36] = (20, 20, 240) if (k % 2 == 0) else (240, 240, 240)
        if static_inside:
            img[y0:y1, x0:x1] = base_inside
        else:
            img[y0:y1, x0:x1] = rng.integers(10, 245, size=(y1 - y0, x1 - x0, 3), dtype=np.uint8)
        if scorebug:
            # Typical corner broadcast scorebug (~22% width x 9% height)
            img[16:64, 30:240] = (30, 30, 30)
        frames.append(img)
    return frames


def test_detect_viewport_four_sided_dark_chrome():
    box = (109, 67, 843, 480)
    frames = _synthetic_frames(10, box=box, bg_bgr=(18, 18, 20), tab_spinner=True)
    detected = detect_viewport_from_frames(frames)
    assert detected == box


def test_detect_viewport_two_sided_top_left_chrome():
    box = (109, 67, 960, 540)
    frames = _synthetic_frames(10, box=box, bg_bgr=(24, 24, 28))
    detected = detect_viewport_from_frames(frames)
    assert detected == box


def test_detect_viewport_light_mode_browser_chrome():
    box = (96, 72, 864, 492)
    frames = _synthetic_frames(10, box=box, bg_bgr=(244, 245, 247), tab_spinner=True)
    detected = detect_viewport_from_frames(frames)
    assert detected == box


def test_detect_viewport_fullscreen_with_scorebug_and_tiny_margin_returns_none():
    # Fullscreen video with a corner scorebug and a 2px bottom encoding margin
    frames = _synthetic_frames(10, box=(0, 0, 960, 538), scorebug=True)
    assert detect_viewport_from_frames(frames) is None


def test_detect_viewport_static_pause_screen_returns_none():
    frames = _synthetic_frames(10, box=(109, 67, 843, 480), static_inside=True)
    assert detect_viewport_from_frames(frames) is None


def test_detect_viewport_too_small_area_returns_none():
    # 300x200 / (960*540) = 11.6% < 45% floor
    frames = _synthetic_frames(10, box=(330, 170, 630, 370))
    assert detect_viewport_from_frames(frames) is None


def test_detect_active_viewport_uses_video_capture():
    box = (109, 67, 843, 480)
    synth = _synthetic_frames(12, box=box)

    class FakeCap:
        def __init__(self):
            self._pos = 0

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return float(len(synth) * 100)
            return 0.0

        def set(self, _prop, val):
            self._pos = int(val)
            return True

        def grab(self):
            self._pos += 1
            return True

        def read(self):
            idx = (self._pos // 100) % len(synth)
            self._pos += 1
            return True, synth[idx]

    cap = FakeCap()
    assert detect_active_viewport(cap, [i * 100 for i in range(len(synth))]) == box
    # Fallback to CAP_PROP_FRAME_COUNT when frame_indices is omitted
    assert detect_active_viewport(cap, None) == box


def test_frame_agreement_in_viewport_none_delegates_exactly(monkeypatch):
    sentinel = {"seg_px": 123, "seg_explained": 0.91, "model_covered": 0.77}
    called = {}

    def fake_agree(masks, camera, *, width=960, height=540, tol_px=12.0):
        called["args"] = (width, height, tol_px)
        return sentinel

    monkeypatch.setattr(
        "deephockeyvision.tracking.viewport_crop.frame_agreement", fake_agree
    )
    res = frame_agreement_in_viewport({}, {}, None, width=960, height=540, tol_px=12.0)
    assert res is sentinel
    assert called["args"] == (960, 540, 12.0)


def test_frame_agreement_in_viewport_rescues_bordered_broadcast_and_rejects_wrong_camera():
    cam = {
        "center_inches": [1218.0, 1896.0, -474.0],
        "target_xy_inches": [1200.0, 500.0],
        "roll_deg": 0.0,
        "fov_deg": 16.0,
    }
    vp = (109, 67, 843, 480)
    x0, y0, x1, y1 = vp

    geometry = t_config.rink_geometry()
    params = CameraParams.from_record(cam)
    hom = params.rink_to_image(960, 540)
    curves = dict(prim.focus_primitives(hom, geometry=geometry))

    # Paint feature masks strictly inside the bordered viewport (zero outside),
    # plus add a stray false-positive blob inside the top browser chrome bar.
    masks = {}
    for name in ("blue_line", "center_red_line", "boards_bottom", "boards_top"):
        if name not in curves:
            continue
        world = curves[name]
        t = lambda v: torch.tensor(v, dtype=torch.float64)  # noqa: E731
        px, depth = project_points(
            t(params.center),
            t([1200.0, 500.0, 0.0]),
            t(0.0),
            t(np.deg2rad(16.0)),
            t(np.asarray(world, dtype=float)),
            960,
            540,
        )
        canvas = np.zeros((540, 960), np.uint8)
        pts = px.numpy()[depth.numpy() > 0]
        pts = pts[(pts[:, 0] >= x0) & (pts[:, 0] < x1) & (pts[:, 1] >= y0) & (pts[:, 1] < y1)]
        if len(pts):
            canvas[pts[:, 1].astype(int), pts[:, 0].astype(int)] = 1
        m = cv2.dilate(canvas, np.ones((5, 5), np.uint8)).astype(bool)
        # Keep strictly inside viewport, then inject browser-bar noise outside viewport
        clean_m = np.zeros_like(m)
        clean_m[y0:y1, x0:x1] = m[y0:y1, x0:x1]
        clean_m[5:25, 20:90] = True
        masks[name] = clean_m

    full_right = camera_trust.frame_agreement(masks, cam)
    vp_right = frame_agreement_in_viewport(masks, cam, vp)
    vp_wrong = frame_agreement_in_viewport(masks, {**cam, "target_xy_inches": [300.0, 500.0]}, vp)

    # Full-frame coverage is artificially depressed by the missing border region,
    # whereas viewport-scoped coverage cleanly recovers (>0.90) and strips chrome noise.
    assert full_right["model_covered"] < 0.85
    assert vp_right["model_covered"] > full_right["model_covered"] + 0.15
    assert vp_right["model_covered"] > 0.90
    assert vp_right["seg_explained"] > 0.95
    # Wrong camera still fails cleanly inside the viewport.
    assert vp_wrong["model_covered"] is None or vp_wrong["model_covered"] < 0.35


def test_viewport_aware_trust_flag_and_scorer_routing(tmp_path, monkeypatch):
    monkeypatch.delenv("HOCKEYVISION_VIEWPORT_AWARE_TRUST", raising=False)
    assert DEFAULT_VIEWPORT_AWARE_TRUST is True
    assert _viewport_aware_trust_enabled(None) is True
    assert _viewport_aware_trust_enabled(True) is True
    assert _viewport_aware_trust_enabled(False) is False

    monkeypatch.setenv("HOCKEYVISION_VIEWPORT_AWARE_TRUST", "1")
    assert _viewport_aware_trust_enabled(None) is True
    assert _viewport_aware_trust_enabled(False) is False

    monkeypatch.setenv("HOCKEYVISION_VIEWPORT_AWARE_TRUST", "0")
    assert _viewport_aware_trust_enabled(None) is False
    assert _viewport_aware_trust_enabled(True) is True

    # Verify _make_trust_scorer routes viewport=None -> camera_trust.frame_agreement
    # and viewport=(...) -> viewport_crop.frame_agreement_in_viewport.
    from deephockeyvision.rink.feature_seg import infer as fs_infer
    from deephockeyvision.tracking import viewport_crop

    class FakeCap:
        def __init__(self, _path):
            pass

        def isOpened(self):
            return True

        def set(self, _prop, _val):
            return True

        def read(self):
            return True, np.zeros((540, 960, 3), dtype=np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", FakeCap)
    monkeypatch.setattr(fs_infer, "predict_frames", lambda model, imgs, **kw: [{"masks": {}}])
    monkeypatch.setattr(fs_infer, "clean_masks", lambda m: m)
    monkeypatch.setattr(camera_trust, "frame_agreement", lambda masks, cam: {"model_covered": 0.41})
    monkeypatch.setattr(
        viewport_crop,
        "frame_agreement_in_viewport",
        lambda masks, cam, vp: {"model_covered": 0.88 if vp == (109, 67, 843, 480) else 0.0},
    )

    payload = {
        "video_path": str(tmp_path / "x.mp4"),
        "frames": [{"frame_index": 12, "camera": {"fov_deg": 16.0}}],
    }
    s_none = _make_trust_scorer(payload, object(), "cpu", viewport=None)
    s_vp = _make_trust_scorer(payload, object(), "cpu", viewport=(109, 67, 843, 480))
    try:
        assert s_none(0) == 0.41
        assert s_vp(0) == 0.88
    finally:
        s_none.close()
        s_vp.close()


def test_viewport_normalize_flag_and_cli_parsing(monkeypatch):
    from deephockeyvision.tracking.viewport_crop import (
        DEFAULT_VIEWPORT_NORMALIZE,
        format_viewport_arg,
        parse_viewport_arg,
        viewport_normalize_enabled,
    )

    monkeypatch.delenv("HOCKEYVISION_VIEWPORT_NORMALIZE", raising=False)
    assert DEFAULT_VIEWPORT_NORMALIZE is True
    assert viewport_normalize_enabled(None) is True
    assert viewport_normalize_enabled(True) is True
    assert viewport_normalize_enabled(False) is False

    monkeypatch.setenv("HOCKEYVISION_VIEWPORT_NORMALIZE", "1")
    assert viewport_normalize_enabled(None) is True
    assert viewport_normalize_enabled(False) is False

    monkeypatch.setenv("HOCKEYVISION_VIEWPORT_NORMALIZE", "0")
    assert viewport_normalize_enabled(None) is False
    assert viewport_normalize_enabled(True) is True

    assert parse_viewport_arg(None) == (False, None)
    assert parse_viewport_arg("fullscreen") == (True, None)
    assert parse_viewport_arg("109,67,843,480") == (True, (109, 67, 843, 480))
    assert format_viewport_arg(None) == "fullscreen"
    assert format_viewport_arg((109, 67, 843, 480)) == "109,67,843,480"


def test_viewport_geometry_and_mask_uv_roundtrip():
    import math
    from deephockeyvision.rink.projection import image_to_rink, invert_homography, look_at_homography
    from deephockeyvision.tracking.viewport_crop import (
        crop_and_resize_to_frame,
        map_viewport_pose_to_full_frame,
        scale_fov_for_viewport,
        scale_viewport,
        unmap_masks_to_full_frame,
        unmap_uv_array_from_viewport,
        unmap_uv_from_viewport,
        viewport_affine_matrix,
    )

    vp960_4 = (109, 67, 843, 480)
    vp720_4 = scale_viewport(vp960_4, 960, 540, 1280, 720)
    vp1080_4 = scale_viewport(vp960_4, 960, 540, 1920, 1080)
    assert vp720_4 == (145, 89, 1124, 640)
    assert vp1080_4 == (218, 134, 1686, 960)

    # Crop + resize preserves active content and drops static borders
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    x0, y0, x1, y1 = vp720_4
    img[y0:y1, x0:x1] = (10, 120, 220)
    cropped = crop_and_resize_to_frame(img, vp720_4, 1280, 720)
    assert cropped.shape == (720, 1280, 3)
    assert np.all(cropped == np.array([10, 120, 220], dtype=np.uint8))

    # Mask unmap places content strictly inside [y0:y1, x0:x1] and zero outside
    vp_mask = np.ones((720, 1280), dtype=bool)
    unmapped = unmap_masks_to_full_frame({"blue_line": vp_mask}, vp720_4, 1280, 720)
    m = unmapped["blue_line"]
    assert m.shape == (720, 1280)
    assert m[y0:y1, x0:x1].all()
    assert not m[:y0, :].any()
    assert not m[y1:, :].any()
    assert not m[:, :x0].any()
    assert not m[:, x1:].any()

    # UV unmap & affine matrix agree to machine precision
    A = viewport_affine_matrix(vp720_4, 1280, 720)
    for u_vp, v_vp in [(0.0, 0.0), (640.0, 360.0), (1280.0, 720.0), (321.5, 488.25)]:
        u_f, v_f = unmap_uv_from_viewport(u_vp, v_vp, vp720_4, 1280, 720)
        q = A @ np.array([u_vp, v_vp, 1.0])
        assert abs(u_f - q[0]) < 1e-9
        assert abs(v_f - q[1]) < 1e-9
    arr = unmap_uv_array_from_viewport(np.array([[0.0, 0.0], [1280.0, 720.0]]), vp720_4, 1280, 720)
    assert np.allclose(arr, [[x0, y0], [x1, y1]])

    # FOV scaling + 2-sided pose shift mapping
    center = (1178.0, 1917.0, -537.0)
    pose_vp = (1200.0, 510.0, 18.0)
    vp720_2 = scale_viewport((109, 67, 960, 540), 960, 540, 1280, 720)
    fov_full = scale_fov_for_viewport(18.0, vp720_2, 720)
    assert fov_full > 18.0
    assert abs(
        math.tan(math.radians(fov_full) / 2.0)
        - math.tan(math.radians(18.0) / 2.0) * (720.0 / (vp720_2[3] - vp720_2[1]))
    ) < 1e-9
    tx_f, ty_f, fov_f = map_viewport_pose_to_full_frame(pose_vp, center, vp720_2, 1280, 720)
    assert abs(fov_f - fov_full) < 1e-9
    # Full-frame center (640, 360) must project through A @ H_vp to (tx_f, ty_f)
    H_vp = look_at_homography(center, (1200.0, 510.0), 18.0, 1280, 720)
    H_full = viewport_affine_matrix(vp720_2, 1280, 720) @ H_vp
    rx, ry = image_to_rink(invert_homography(H_full), 640.0, 360.0)
    assert math.hypot(tx_f - rx, ty_f - ry) < 1e-4


def test_rink_pipeline_occluder_and_evidence_provider_viewport(monkeypatch):
    from deephockeyvision.rink.evidence_provider import EvidenceProviderConfig, LocalEvidenceProvider
    from deephockeyvision.rink.feature_seg import infer as fs_infer
    from deephockeyvision.rink.rink_pipeline import RinkCameraPipeline

    vp = (145, 89, 1124, 640)
    occ_none = RinkCameraPipeline._occluder_mask([], (720, 1280), viewport=None)
    assert not occ_none.any()
    occ_vp = RinkCameraPipeline._occluder_mask([], (720, 1280), viewport=vp)
    assert not occ_vp[89:640, 145:1124].any()
    assert occ_vp[:89, :].all()
    assert occ_vp[640:, :].all()
    assert occ_vp[:, :145].all()
    assert occ_vp[:, 1124:].all()

    seen_shapes = []
    seen_means = []

    def fake_predict_frames(_model, frames, **_kw):
        for f in frames:
            seen_shapes.append(f.shape)
            seen_means.append(float(f.mean()))
        return [
            {
                "masks": {"blue_line": np.ones((720, 1280), dtype=bool)},
                "feature_names": ["blue_line"],
                "pose": (1200.0, 510.0, 18.0),
                "width": 1280,
                "height": 720,
            }
            for _ in frames
        ]

    monkeypatch.setattr(fs_infer, "predict_frames", fake_predict_frames)
    prov = LocalEvidenceProvider(EvidenceProviderConfig(model_path="dummy.pt", device="cpu"))
    prov._model = object()

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[89:640, 145:1124] = 200
    batch_vp = prov.infer([frame], detections_per_frame=[[]], classify_teams=False, viewport=vp)
    assert seen_shapes == [(720, 1280, 3)]
    assert seen_means[0] > 199.0  # border stripped before HRNet
    m = batch_vp.predictions[0]["masks"]["blue_line"]
    assert m.shape == (720, 1280)
    assert m[89:640, 145:1124].all()
    assert not m[:89, :].any()


def test_game_puck_viewport_crop_and_peak_unmap():
    from deephockeyvision.tracking.game_puck import (
        SegmentStats,
        _process_peaks,
        _to_solve_size,
    )

    vp960 = (109, 67, 843, 480)
    # Native 1080p frame with zero borders and bright active viewport (218, 134, 1686, 960)
    frame_1080 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame_1080[134:960, 218:1686] = 180
    out_vp = _to_solve_size(frame_1080, (1280, 720), viewport_960=vp960)
    assert out_vp.shape == (720, 1280, 3)
    assert float(out_vp.mean()) > 179.0

    # Fullscreen None leaves exact legacy resize behavior untouched
    out_legacy = _to_solve_size(frame_1080, (1280, 720), viewport_960=None)
    assert float(out_legacy.mean()) < 120.0

    # Peak UV unmapping before camera projection
    class _FakeCam:
        h_image_to_rink = np.eye(3, dtype=float)

    class _FakeCameras:
        def camera_at_frame(self, _fi, _w, _h):
            return _FakeCam()

    cands, det_frames = [], []
    stats = SegmentStats()
    _process_peaks(
        [10],
        [[{"u": 640.0, "v": 360.0, "score": 0.85}]],
        source_fps=60.0,
        width=1280,
        height=720,
        cameras=_FakeCameras(),
        nearest_player=lambda _fi, _x, _y: 12.0,
        candidates_per_frame=cands,
        detector_frames=det_frames,
        stats=stats,
        viewport_960=vp960,
    )
    # Viewport center (640, 360) maps to full-frame center of (145, 89, 1124, 640) = (634.5, 364.5)
    pk = det_frames[0]["peaks"][0]
    assert abs(pk["u"] - 634.5) < 0.05
    assert abs(pk["v"] - 364.5) < 0.05
    assert abs(cands[0][2][0].x_in - 634.5) < 0.05
    assert abs(cands[0][2][0].y_in - 364.5) < 0.05
