import numpy as np

from deephockeyvision.tracking.camera_trust import (
    COVERED_VETO_MAX,
    RAW_DISTRUST_MAX,
    SUSTAINED_MIN_SAMPLES,
    Run,
    frame_agreement,
    mine_state_runs,
    refine_smoothed,
    sample_indices,
    split_on_change_points,
)


def _frames(spec):
    """spec: list of (segment_id, raw_gate, n)."""
    out = []
    fi = 1000
    for sid, raw, n in spec:
        for _ in range(n):
            out.append({"frame_index": fi, "segment_id": sid,
                        "passed_gate_raw": raw, "passed_gate": True,
                        "video_time_sec": fi / 60.0})
            fi += 4
    return out


def test_mine_state_runs_splits_on_sid_and_state_with_blip_hysteresis():
    frames = _frames([(0, True, 20), (0, False, 2), (0, True, 20),   # blip absorbed
                      (0, False, 30), (1, False, 10), (1, True, 5)])
    runs = mine_state_runs(frames)
    spans = [(r.sid, r.n, round(r.raw_pass, 2)) for r in runs]
    # blip of 2 merges into the surrounding raw-True run; sid split at 1
    assert spans == [(0, 42, round(40 / 42, 2)), (0, 30, 0.0),
                     (1, 10, 0.0), (1, 5, 1.0)]


def test_change_point_split_separates_a_fused_mixed_run():
    # the on-glass specimen shape: first half ~0.35, second half ~0.85 —
    # fused median 0.605 dodged the veto; the split must separate them
    run = Run(lo=0, hi=93, sid=3, raw_pass=0.0)
    covs = [(i, 0.35) for i in range(0, 47, 3)] + [(i, 0.85) for i in range(48, 94, 3)]
    parts = split_on_change_points(run, covs)
    assert len(parts) == 2
    assert parts[0].cov < COVERED_VETO_MAX < parts[1].cov
    assert all(p.split_from == 0 for p in parts)


def test_refine_smoothed_flags_absorbs_and_untrusts(monkeypatch):
    # smoothed payload: broadcast(20) | wrong-camera(30, raw-fail) |
    # stub(6, raw-fail) | broadcast(20) — same sid throughout, so only
    # the agreement veto can separate them
    frames = _frames([(0, True, 20), (0, False, 30), (0, False, 6), (0, True, 20)])
    # give the stub a distinct state boundary by marking a one-frame gap
    # (mine_state_runs merges equal-state neighbours; the absorption path
    # is exercised via a sid change instead)
    frames = _frames([(0, True, 20), (0, False, 30), (1, False, 6), (1, True, 20)])
    smoothed = {"frames": frames}

    covs = {}
    for i in range(20, 50):
        covs[i] = 0.1          # wrong camera
    for i in range(50, 56):
        covs[i] = 0.05         # stub, agreement-consistent
    def score(i):
        return covs.get(i, 0.85)

    calls = {}

    def fake_smooth(raw_payload, exclude_observations=None, **kw):
        calls["excluded"] = exclude_observations.copy()

        class R:
            def reproject_payload(self, payload):
                return {"frames": [dict(f) for f in frames]}
        return R()

    import deephockeyvision.tracking.camera_smooth as cs
    monkeypatch.setattr(cs, "smooth_cameras_p1", fake_smooth)

    refined, table = refine_smoothed({"frames": frames}, smoothed, score_frame=score)
    flagged = [r for r in table if r["flagged"]]
    assert len(flagged) == 2                       # main run + absorbed stub
    assert any(r["absorbed"] for r in flagged)
    excl = calls["excluded"]
    assert excl[20:56].all() and not excl[:20].any() and not excl[56:].any()
    trusts = [f["camera_trust"] for f in refined["frames"]]
    assert trusts[20:56] == ["non_broadcast"] * 36
    assert all(not f["passed_gate"] for f in refined["frames"][20:56])
    assert refined["camera_trust_stage"]["n_flagged_frames"] == 36


def test_split_fragments_inherit_the_parent_verdict(monkeypatch):
    # a cov-0.0 run with one noisy high sample near its start: the split
    # may carve sub-gate fragments, but they must inherit the parent flag
    # (seg01 f7340 specimen: n=3 fragment with a lone 0.63 sample escaped)
    frames = _frames([(0, False, 40)])
    covs = {i: 0.0 for i in range(40)}
    covs[2] = 0.65
    covs[3] = 0.62

    captured = {}

    def fake_smooth(raw_payload, exclude_observations=None, **kw):
        captured["excluded"] = exclude_observations.copy()

        class R:
            def reproject_payload(self, payload):
                return {"frames": [dict(f) for f in frames]}
        return R()

    import deephockeyvision.tracking.camera_smooth as cs
    monkeypatch.setattr(cs, "smooth_cameras_p1", fake_smooth)
    refined, table = refine_smoothed({"frames": frames}, {"frames": frames},
                                     score_frame=lambda i: covs.get(i, 0.0))
    # every frame of the parent run stays flagged, fragments included
    assert captured["excluded"].all()
    assert all(r["flagged"] for r in table)


def test_veto_needs_all_three_conjuncts():
    frames = _frames([(0, False, 30)])

    def run_with(cov, monkey_frames=frames):
        out = {}

        def fake_smooth(raw_payload, exclude_observations=None, **kw):
            out["excluded"] = exclude_observations.copy()

            class R:
                def reproject_payload(self, payload):
                    return {"frames": [dict(f) for f in monkey_frames]}
            return R()

        import unittest.mock as um
        with um.patch("deephockeyvision.tracking.camera_smooth.smooth_cameras_p1", fake_smooth):
            refine_smoothed({"frames": monkey_frames}, {"frames": monkey_frames},
                            score_frame=lambda i: cov)
        return out["excluded"].any()

    assert run_with(0.2)                # distrusted + low coverage -> flagged
    assert not run_with(0.7)            # coverage above the veto -> kept
    # raw-passing runs are never vetoed (smoother-contamination class is
    # broadcast; the remedy there is the re-smooth, not the flag)
    good = _frames([(0, True, 30)])
    assert not run_with(0.1, monkey_frames=good)


def test_frame_agreement_geometry_separates_right_from_wrong_camera():
    from deephockeyvision.tracking.camera_geometry import CameraParams

    cam = {"center_inches": [1218.0, 1896.0, -474.0],
           "target_xy_inches": [1200.0, 500.0], "roll_deg": 0.0, "fov_deg": 16.0}
    # build masks by projecting the model through the SAME camera: paint
    # the center red line + blue lines thickly
    import cv2
    import torch
    from deephockeyvision.rink.sam_camera.camera_model import project_points
    from deephockeyvision.rink.sam_camera import rink_primitives as prim
    from deephockeyvision.alignment.temporal import config as t_config

    geometry = t_config.rink_geometry()
    params = CameraParams.from_record(cam)
    hom = params.rink_to_image(960, 540)
    curves = prim.focus_primitives(hom, geometry=geometry)
    masks = {}
    for name in ("blue_line", "center_red_line"):
        world = curves[name]
        t = lambda v: torch.tensor(v, dtype=torch.float64)  # noqa: E731
        px, depth = project_points(t(params.center), t([1200.0, 500.0, 0.0]),
                                   t(0.0), t(np.deg2rad(16.0)),
                                   t(np.asarray(world, dtype=float)), 960, 540)
        canvas = np.zeros((540, 960), np.uint8)
        pts = px.numpy()[(depth.numpy() > 0)]
        pts = pts[(pts[:, 0] >= 0) & (pts[:, 0] < 960) & (pts[:, 1] >= 0) & (pts[:, 1] < 540)]
        canvas[pts[:, 1].astype(int), pts[:, 0].astype(int)] = 1
        masks[name] = cv2.dilate(canvas, np.ones((5, 5), np.uint8)).astype(bool)

    right = frame_agreement(masks, cam)
    wrong = frame_agreement(masks, {**cam, "target_xy_inches": [300.0, 500.0]})
    assert right["seg_explained"] > 0.9
    assert wrong["model_covered"] is None or wrong["model_covered"] < right["model_covered"]
    assert (wrong["seg_explained"] or 0.0) < 0.5


def test_smoother_exclusion_drops_observations_and_splits_segments():
    from deephockeyvision.tracking.camera_smooth import smooth_cameras_p1

    frames = []
    for i in range(60):
        frames.append({
            "frame_index": i * 4, "video_time_sec": i / 15.0,
            "passed_gate": True, "solve_mode": "chunk", "num_features": 5,
            "camera": {"center_inches": [1218.0, 1896.0, -474.0],
                       "target_xy_inches": [1000.0 + 5.0 * i, 500.0],
                       "roll_deg": 0.0, "fov_deg": 16.0,
                       "chamfer_median_px": 1.0, "prior_deviation_px": 5.0},
        })
    payload = {"frames": frames, "frame_size": [1280, 720]}
    excl = np.zeros(60, dtype=bool)
    excl[20:40] = True
    result = smooth_cameras_p1(payload, exclude_observations=excl,
                               center_override=(1218.0, 1896.0, -474.0))
    assert not result.observation_kept[20:40].any()
    # the exclusion gap splits segmentation: frames after re-anchor separately
    assert result.segment_id[10] != result.segment_id[50]
    # untouched frames keep their observations
    assert result.observation_kept[:20].sum() > 10
    assert result.observation_kept[40:].sum() > 10


def test_smooth_clips_cross_machine_segmenter_fallback_and_mismatch(tmp_path, monkeypatch):
    import hashlib
    import pytest
    from deephockeyvision.rink import feature_seg
    from deephockeyvision.tracking.smooth_clips import _resolve_trust_segmenter

    local_ckpt = tmp_path / "local_best.pt"
    local_ckpt.write_bytes(b"same-weights")
    sha = hashlib.sha256(b"same-weights").hexdigest()
    monkeypatch.setattr(feature_seg, "production_checkpoint", lambda *args: local_ckpt)

    # Missing cross-host path falls back to local production checkpoint when SHA matches
    path, orig = _resolve_trust_segmenter(
        {"path": "/other/host/missing.pt", "sha256": sha},
        "2026020075_seg0000",
        2026,
        str(tmp_path),
    )
    assert path == str(local_ckpt)
    assert orig == sha

    # Mismatched SHA fails closed
    with pytest.raises(RuntimeError, match="SHA mismatch"):
        _resolve_trust_segmenter(
            {"path": "/other/host/missing.pt", "sha256": "0" * 64},
            "2026020075_seg0000",
            2026,
            str(tmp_path),
        )


def test_smooth_clips_shared_video_capture_and_video_override(tmp_path, monkeypatch):
    import cv2
    from deephockeyvision.rink.feature_seg import infer as fs_infer
    from deephockeyvision.tracking import camera_trust
    from deephockeyvision.tracking.smooth_clips import _make_trust_scorer

    opened: list[str] = []

    class FakeCap:
        def __init__(self, path):
            opened.append(path)
            self._open = True
            self.seeks = []

        def isOpened(self):
            return self._open

        def set(self, prop, val):
            self.seeks.append(int(val))
            return True

        def read(self):
            return True, np.zeros((720, 1280, 3), dtype=np.uint8)

        def release(self):
            self._open = False

    monkeypatch.setattr(cv2, "VideoCapture", FakeCap)
    monkeypatch.setattr(fs_infer, "predict_frames", lambda model, imgs, **kw: [{"masks": {}}])
    monkeypatch.setattr(camera_trust, "frame_agreement", lambda masks, cam: {"model_covered": 0.42})

    override_path = str(tmp_path / "relocated.mp4")
    cap_cache: dict = {}
    for seg_i in range(3):
        payload = {
            "video_path": "/other/machine/old.mp4",
            "frames": [{"frame_index": seg_i * 100 + 4, "camera": {"fov_deg": 16.0}}],
        }
        scorer = _make_trust_scorer(
            payload,
            object(),
            "cpu",
            video_override=override_path,
            capture_cache=cap_cache,
        )
        assert scorer(0) == 0.42
        assert scorer(0) == 0.42  # cached
        scorer.close()  # must not close shared capture

    assert opened == [override_path]
    assert cap_cache[override_path].isOpened()
    cap_cache[override_path].release()


def test_make_trust_scorer_chained_stubs_match_refine_smoothed_exact_parity(tmp_path, monkeypatch):
    import cv2
    from deephockeyvision.rink.feature_seg import infer as fs_infer
    from deephockeyvision.tracking import camera_smooth as cs
    from deephockeyvision.tracking import camera_trust
    from deephockeyvision.tracking.smooth_clips import _make_trust_scorer

    # Chained sub-threshold raw-fail stubs across smoother segment boundaries:
    #   seg 0: broadcast(15) | sustained raw-fail(20)
    #   seg 1: stub1 raw-fail(6)   -- 1-hop neighbor of sustained run
    #   seg 2: stub2 raw-fail(5)   -- 2-hop chained neighbor of sustained run
    #   seg 3: broadcast(15)
    #   seg 4: isolated stubA(6)   -- no sustained run in component -> skipped
    #   seg 5: isolated stubB(5)   -- chained only to stubA -> still skipped
    frames = _frames([
        (0, True, 15),
        (0, False, 20),
        (1, False, 6),
        (2, False, 5),
        (3, True, 15),
        (4, False, 6),
        (5, False, 5),
    ])
    for i, f in enumerate(frames):
        f["camera"] = {"fov_deg": 16.0, "tag_idx": i}
    smoothed = {"video_path": str(tmp_path / "dummy.mp4"), "frames": frames}

    # All raw-fail frames have low agreement (0.10) so sustained + chained stubs should all flag.
    true_cov = {i: (0.10 if not f["passed_gate_raw"] else 0.85) for i, f in enumerate(frames)}
    decoded_fis: list[int] = []

    class FakeCap:
        def __init__(self, _path):
            self._pos = 0

        def isOpened(self):
            return True

        def set(self, _prop, val):
            self._pos = int(val)
            return True

        def grab(self):
            self._pos += 1
            return True

        def read(self):
            decoded_fis.append(self._pos)
            self._pos += 1
            return True, np.zeros((540, 960, 3), dtype=np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", FakeCap)
    monkeypatch.setattr(
        fs_infer,
        "predict_frames",
        lambda model, imgs, **kw: [{"masks": {}} for _ in imgs],
    )
    monkeypatch.setattr(fs_infer, "clean_masks", lambda masks: masks)
    monkeypatch.setattr(
        camera_trust,
        "frame_agreement",
        lambda masks, cam: {"model_covered": true_cov[cam["tag_idx"]]},
    )

    def fake_smooth(raw_payload, exclude_observations=None, **kw):
        class R:
            def reproject_payload(self, payload):
                return {"frames": [dict(f) for f in frames]}

        return R()

    monkeypatch.setattr(cs, "smooth_cameras_p1", fake_smooth)

    ref_refined, ref_table = refine_smoothed(
        {"frames": [dict(f) for f in frames]},
        smoothed,
        score_frame=lambda i: true_cov[i],
    )
    scorer = _make_trust_scorer(smoothed, object(), "cpu")
    try:
        fast_refined, fast_table = refine_smoothed(
            {"frames": [dict(f) for f in frames]},
            smoothed,
            score_frame=scorer,
        )
    finally:
        scorer.close()

    ref_flags = [r["flagged"] for r in ref_table]
    fast_flags = [r["flagged"] for r in fast_table]
    assert ref_flags == [False, True, True, True, False, False, False]
    assert fast_flags == ref_flags
    assert [f["camera_trust"] for f in fast_refined["frames"]] == [
        f["camera_trust"] for f in ref_refined["frames"]
    ]
    assert [f["passed_gate"] for f in fast_refined["frames"]] == [
        f["passed_gate"] for f in ref_refined["frames"]
    ]
    assert fast_refined["camera_trust_stage"] == ref_refined["camera_trust_stage"]
    # Isolated sub-threshold raw-fail runs (indices 61..71) must still be skipped
    isolated_fis = {frames[i]["frame_index"] for i in range(61, len(frames))}
    assert isolated_fis.isdisjoint(decoded_fis)
