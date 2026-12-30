"""Unit tests for hardened Stage-2 shared camera-center bundle recovery."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from deephockeyvision.rink import game_batch, rink_pipeline
from deephockeyvision.rink.sam_camera.solver import FrameSolution


def _make_solution(
    *,
    center=(1200.0, 1900.0, -480.0),
    target=(1200.0, 510.0),
    roll=0.2,
    fov=20.0,
    cham=0.5,
    p90=8.0,
    pdev=10.0,
    npts=120,
) -> FrameSolution:
    eye = np.eye(3, dtype=np.float64)
    return FrameSolution(
        center_inches=tuple(float(v) for v in center),
        target_xy_inches=(float(target[0]), float(target[1])),
        roll_deg=float(roll),
        fov_deg=float(fov),
        homography_rink_to_image=eye,
        homography_image_to_rink=eye,
        median_residual_px=float(cham),
        p90_residual_px=float(p90),
        per_feature_median_px={"blue_line": float(cham)},
        num_primitive_points=int(npts),
        camera_confidence=0.9,
        prior_deviation_px=float(pdev),
    )


def test_robust_game_center_switch_defaults_on_and_honors_env(monkeypatch):
    monkeypatch.delenv("HOCKEYVISION_ROBUST_GAME_CENTER", raising=False)
    assert rink_pipeline.DEFAULT_ROBUST_GAME_CENTER is True
    assert rink_pipeline.robust_game_center_enabled() is True
    monkeypatch.setenv("HOCKEYVISION_ROBUST_GAME_CENTER", "1")
    assert rink_pipeline.robust_game_center_enabled() is True
    monkeypatch.setenv("HOCKEYVISION_ROBUST_GAME_CENTER", "0")
    assert rink_pipeline.robust_game_center_enabled() is False
    assert rink_pipeline.robust_game_center_enabled(True) is True
    assert rink_pipeline.robust_game_center_enabled(False) is False


def test_sample_game_bundle_specs_spans_all_periods_and_avoids_start_boundaries():
    windows = [(i * 100.0, i * 100.0 + 40.0) for i in range(60)]
    seg_ids = [f"2026020515_seg{i:04d}" for i in range(60)]
    specs = game_batch._sample_game_bundle_specs(windows, seg_ids, fps=60.0, n_frames=24)
    assert len(specs) == 36
    # Spans from early P1 through late P3 (segment 59), never stopping at seg 23!
    sampled_segs = [int(sid.split("_seg")[-1]) for sid, _ in specs]
    assert sampled_segs[0] == 0
    assert sampled_segs[-1] == 59
    assert any(s >= 45 for s in sampled_segs)
    # Every sampled timestamp sits strictly in the interior [20%, 80%] of its window
    for sid, fi in specs:
        s = int(sid.split("_seg")[-1])
        w0, w1 = windows[s]
        t = fi / 60.0
        assert w0 + 0.19 * (w1 - w0) <= t <= w0 + 0.81 * (w1 - w0)


def test_lookup_cached_frame_detections_rescales_and_memoizes(tmp_path):
    # Real shared_cache.py schema uses top-level "width" and "height" (NOT "frame_size").
    seg_id = "2025021195_seg0010"
    det_path = tmp_path / f"{seg_id}.json"
    det_path.write_text(
        json.dumps({
            "width": 1920,
            "height": 1080,
            "frames": [
                {"frame_index": 500, "detections": [{"bbox": [200.0, 100.0, 400.0, 300.0]}]},
            ],
        }),
        encoding="utf-8",
    )
    memo: dict = {}
    # Exact frame + nearby frame (+2) snap & rescale 1920x1080 -> 960x540
    assert game_batch._snap_cached_frame_index(tmp_path, seg_id, 502, memo) == 500
    got = game_batch._lookup_cached_frame_detections(tmp_path, seg_id, 502, 960, 540, memo)
    assert got == [{"bbox": [100.0, 50.0, 200.0, 150.0]}]
    # Legacy "frame_size" fallback also works
    seg_legacy = "2025021195_seg0011"
    (tmp_path / f"{seg_legacy}.json").write_text(
        json.dumps({
            "frame_size": [1920, 1080],
            "frames": [{"frame_index": 600, "detections": [{"bbox": [200.0, 100.0, 400.0, 300.0]}]}],
        }),
        encoding="utf-8",
    )
    assert game_batch._lookup_cached_frame_detections(tmp_path, seg_legacy, 600, 960, 540, memo) == [
        {"bbox": [100.0, 50.0, 200.0, 150.0]}
    ]
    # Out of tolerance (>2 frames) returns empty
    assert game_batch._lookup_cached_frame_detections(tmp_path, seg_id, 510, 960, 540, memo) == []
    # Missing segment fails safe to empty
    assert game_batch._lookup_cached_frame_detections(tmp_path, "missing_seg", 500, 960, 540, memo) == []


def _make_stub_pipeline(n_frames: int):
    pipe = object.__new__(rink_pipeline.RinkCameraPipeline)
    pipe.center_inches = (1200.0, 1900.0, -480.0)
    pipe.viewport = None
    pipe.cfg = rink_pipeline.SamCameraSolverConfig()
    preds = [
        {"masks": {"blue_line": np.ones((4, 4), dtype=bool)}, "pose": (1200.0, 510.0, 20.0), "width": 960, "height": 540}
        for _ in range(n_frames)
    ]
    pipe.evidence_provider = SimpleNamespace(
        infer=lambda frames, **kw: SimpleNamespace(predictions=preds[: len(frames)], timings_ms={})
    )
    return pipe


def test_solve_shared_center_filters_cutaways_and_recovers_clean_mount(monkeypatch):
    n = 20
    pipe = _make_stub_pipeline(n)
    frames = [np.zeros((540, 960, 3), dtype=np.uint8) for _ in range(n)]
    # First 8 are noisy cutaways (low features or huge chamfer/prior_dev); last 12 are clean across rink X
    finputs = []
    for i in range(n):
        feats = frozenset({"a", "b"}) if i < 2 else frozenset({"a", "b", "c", "d"})
        finputs.append(SimpleNamespace(has_evidence=feats, idx=i))
    it = iter(finputs)
    monkeypatch.setattr(rink_pipeline.infer, "build_solver_input", lambda *a, **k: next(it))

    def fake_cold(inputs_list, cfg, center_inits=None):
        out = []
        for fr in inputs_list:
            if fr.idx < 8:
                out.append(_make_solution(cham=35.0, pdev=320.0, fov=40.0, target=(1200.0, 510.0)))
            else:
                tx = 300.0 + (fr.idx - 8) * 160.0
                out.append(_make_solution(cham=0.4, pdev=12.0, fov=18.0, target=(tx, 510.0)))
        return out

    seen_stage_b = []

    def fake_stage_b(inputs_list, center_init, warm, cfg):
        seen_stage_b.append([fr.idx for fr in inputs_list])
        sols = [_make_solution(center=(1195.0, 1908.0, -482.0), cham=0.3) for _ in inputs_list]
        return sols, (1195.0, 1908.0, -482.0)

    monkeypatch.setattr(rink_pipeline, "solve_frames_cold_batched", fake_cold)
    import deephockeyvision.rink.sam_camera.batched as batched_mod
    monkeypatch.setattr(batched_mod, "solve_bundle_stage_b_batched", fake_stage_b)

    solved = pipe.solve_shared_center(frames, center_init=(1200.0, 1900.0, -480.0), center_is_prior=True, robust=True)
    assert solved == (1195.0, 1908.0, -482.0)
    # Only the 12 clean broadcast frames (idx 8..19) reached Stage B!
    assert len(seen_stage_b) == 1
    assert sorted(seen_stage_b[0]) == list(range(8, 20))


def test_solve_shared_center_fails_closed_when_prior_drift_unverified_or_low_pan(monkeypatch):
    n = 16
    pipe = _make_stub_pipeline(n)
    frames = [np.zeros((540, 960, 3), dtype=np.uint8) for _ in range(n)]

    # Case 1: Large drift (>45 in) that does NOT beat prior on fixed-center verification -> None
    monkeypatch.setattr(
        rink_pipeline.infer,
        "build_solver_input",
        lambda *a, **k: SimpleNamespace(has_evidence=frozenset({"a", "b", "c"})),
    )

    def fake_cold_reject(inputs_list, cfg, center_inits=None):
        c0 = center_inits[0]
        if cfg.lr_center_inches == 0.0:
            # Candidate center is WORSE than prior on fixed-center verification
            if c0[1] > 2000.0:
                return [_make_solution(cham=2.1, p90=28.0) for _ in inputs_list]
            return [_make_solution(cham=0.4, p90=14.0) for _ in inputs_list]
        return [_make_solution(cham=0.5, target=(300.0 + i * 110.0, 510.0)) for i in range(len(inputs_list))]

    import deephockeyvision.rink.sam_camera.batched as batched_mod
    monkeypatch.setattr(rink_pipeline, "solve_frames_cold_batched", fake_cold_reject)
    monkeypatch.setattr(
        batched_mod,
        "solve_bundle_stage_b_batched",
        lambda inp, c, w, cfg: ([_make_solution(cham=0.5) for _ in inp], (1200.0, 2080.0, -520.0)),
    )
    assert (
        pipe.solve_shared_center(
            frames,
            center_init=(1200.0, 1900.0, -480.0),
            center_is_prior=True,
            require_pan_diversity=True,
            robust=True,
        )
        is None
    )

    # Case 2: Low pan diversity (all target_x clustered near 400 in) with 35 in drift -> None
    monkeypatch.setattr(
        rink_pipeline,
        "solve_frames_cold_batched",
        lambda inp, cfg, center_inits=None: [_make_solution(cham=0.4, target=(400.0 + i * 2.0, 510.0)) for i in range(len(inp))],
    )
    monkeypatch.setattr(
        batched_mod,
        "solve_bundle_stage_b_batched",
        lambda inp, c, w, cfg: ([_make_solution(cham=0.4) for _ in inp], (1200.0, 1935.0, -480.0)),
    )
    assert (
        pipe.solve_shared_center(
            frames,
            center_init=(1200.0, 1900.0, -480.0),
            center_is_prior=True,
            require_pan_diversity=True,
            robust=True,
        )
        is None
    )


def test_solve_shared_center_accepts_verified_outdoor_shifted_mount_with_second_pass(monkeypatch):
    n = 16
    pipe = _make_stub_pipeline(n)
    frames = [np.zeros((540, 960, 3), dtype=np.uint8) for _ in range(n)]
    monkeypatch.setattr(
        rink_pipeline.infer,
        "build_solver_input",
        lambda *a, **k: SimpleNamespace(has_evidence=frozenset({"a", "b", "c", "d"})),
    )

    def fake_cold_outdoor(inputs_list, cfg, center_inits=None):
        c0 = center_inits[0]
        if cfg.lr_center_inches == 0.0:
            # Outdoor mount clearly beats indoor prior on both p50 and p90!
            if c0[1] > 2600.0:
                return [_make_solution(cham=0.1, p90=28.0) for _ in inputs_list]
            return [_make_solution(cham=1.6, p90=52.0) for _ in inputs_list]
        return [_make_solution(cham=1.4, target=(300.0 + i * 110.0, 510.0)) for i in range(len(inputs_list))]

    stage_b_calls = []

    def fake_stage_b_outdoor(inputs_list, c_init, warm, cfg):
        stage_b_calls.append(c_init)
        if len(stage_b_calls) == 1:
            return [_make_solution(cham=0.4) for _ in inputs_list], (1210.0, 2780.0, -670.0)
        return [_make_solution(cham=0.1) for _ in inputs_list], (1202.0, 2860.0, -695.0)

    import deephockeyvision.rink.sam_camera.batched as batched_mod
    monkeypatch.setattr(rink_pipeline, "solve_frames_cold_batched", fake_cold_outdoor)
    monkeypatch.setattr(batched_mod, "solve_bundle_stage_b_batched", fake_stage_b_outdoor)

    solved = pipe.solve_shared_center(frames, center_init=(1252.9, 1829.9, -450.5), center_is_prior=True, robust=True)
    # Ran both Pass 1 and Pass 2 and passed fixed-center verification!
    assert len(stage_b_calls) == 2
    assert solved == (1202.0, 2860.0, -695.0)
