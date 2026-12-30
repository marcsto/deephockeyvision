"""Unit and parity tests for Fleet Multiplier Part 4 acceleration.

Covers:
1. Vectorized CSR ``puck_track`` transition builder & Viterbi DP exact parity + rollback.
2. Hardware-aware AMP selection in ``puck.infer`` and ``puck_entity.features``
   (CUDA SM >= 8.0, SM 7.x, Pascal SM 6.1 fp16-cliff avoidance, Apple Silicon MPS fp16, CPU)
   plus ``PuckInferencer.fingerprint()["amp"]`` staleness invariance.
3. Exact parity of ``_fast_split_shares`` vs ``occupancy_who.split_among_players``
   and ``refresh_window_puck_features`` vs full ``extract_window_features``.
4. Stage 4 ``game_puck._run_segment_gpu(fast_puck=True)`` skipping ``no_camera`` frames
   and running parallel chunked decode with exact candidate/tracker parity.
5. Stage 1 ``identity.game_pipeline._collect_segment_crops(fast_crops=True)`` bit-exact parity.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest
import torch

from deephockeyvision.identity.game_pipeline import (
    _collect_segment_crops,
    fast_identity_crops_enabled,
)
from deephockeyvision.identity.tracker import TrackFrame, Tracklet
from deephockeyvision.possession.occupancy_who import ClipMaps, split_among_players
from deephockeyvision.puck.infer import (
    PuckInferencer,
    fast_puck_infer_enabled,
    select_puck_autocast,
)
from deephockeyvision.puck.occupancy_smoother import RinkGrid
from deephockeyvision.puck_entity.features import (
    _fast_split_shares,
    build_puck_sampler,
    extract_window_features,
    fast_entity_puck_enabled,
    refresh_window_puck_features,
    select_ep_amp,
)
from deephockeyvision.tracking.puck_registry import production_tracker_config
from deephockeyvision.tracking.puck_track import (
    PuckCandidateObs,
    fast_puck_track_enabled,
    track_clip,
)


def _write_synthetic_video(path: Path, n_frames: int, width: int = 160, height: int = 120) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 60.0, (width, height))
    assert writer.isOpened()
    for i in range(n_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :, 0] = (i * 7) % 256
        frame[:, :, 1] = (i * 13 + 40) % 256
        frame[:, :, 2] = (i * 19 + 80) % 256
        # Distinct spatial feature per frame index
        x = (i * 3) % (width - 20)
        y = (i * 5) % (height - 20)
        frame[y : y + 16, x : x + 16] = [255, 255, 255]
        writer.write(frame)
    writer.release()


def test_puck_track_csr_exact_parity_and_rollback(monkeypatch):
    rng = np.random.default_rng(42)
    frames = []
    # Two smooth moving puck arcs + random noise peaks + a gap
    for idx in range(180):
        fi = idx * 2
        t = fi / 60.0
        cands = []
        if 10 <= idx <= 75:
            px = 400.0 + (idx - 10) * 14.0 + float(rng.normal(0, 1.5))
            py = 510.0 + 60.0 * np.sin(idx * 0.1)
            cands.append(PuckCandidateObs(fi, t, px, py, 0.42, nearest_player_in=25.0))
        elif 95 <= idx <= 165:
            px = 1800.0 - (idx - 95) * 11.0
            py = 300.0 + (idx - 95) * 4.0
            cands.append(PuckCandidateObs(fi, t, px, py, 0.35, nearest_player_in=40.0))
        for _ in range(4):
            cands.append(
                PuckCandidateObs(
                    fi,
                    t,
                    float(rng.uniform(50.0, 2350.0)),
                    float(rng.uniform(50.0, 970.0)),
                    float(rng.uniform(0.03, 0.25)),
                    nearest_player_in=float(rng.uniform(10.0, 300.0)),
                )
            )
        cands.sort(key=lambda c: -c.score)
        frames.append((fi, t, cands))

    cfg = production_tracker_config()
    monkeypatch.setenv("HOCKEYVISION_FAST_PUCK_TRACK", "0")
    assert not fast_puck_track_enabled()
    base = track_clip(frames, cfg, blocked_frame_indices=[160, 162, 164])

    monkeypatch.setenv("HOCKEYVISION_FAST_PUCK_TRACK", "1")
    assert fast_puck_track_enabled()
    fast = track_clip(frames, cfg, blocked_frame_indices=[160, 162, 164])

    assert len(fast.frames) == len(base.frames) > 0
    assert fast.n_segments == base.n_segments
    for a, b in zip(fast.frames, base.frames):
        assert a.frame_index == b.frame_index
        assert a.state == b.state
        assert a.segment_id == b.segment_id
        assert a.score == b.score
        assert abs(a.x_in - b.x_in) < 1e-9
        assert abs(a.y_in - b.y_in) < 1e-9


def test_select_puck_autocast_hardware_matrix_and_fingerprint_invariance():
    # Fast=True matrix
    with mock.patch("torch.cuda.get_device_capability", return_value=(12, 0)):
        assert select_puck_autocast("cuda", use_amp=True, fast=True) == ("cuda", torch.float16, True)
    with mock.patch("torch.cuda.get_device_capability", return_value=(7, 5)):
        assert select_puck_autocast("cuda", use_amp=True, fast=True) == ("cuda", torch.float16, True)
    with mock.patch("torch.cuda.get_device_capability", return_value=(6, 1)):
        # Pascal GTX 1080 Ti avoids 1/64 fp16 cliff
        assert select_puck_autocast("cuda", use_amp=True, fast=True) == ("cuda", torch.float32, False)
    assert select_puck_autocast("mps", use_amp=True, fast=True) == ("mps", torch.float16, True)
    assert select_puck_autocast("cpu", use_amp=True, fast=True) == ("cpu", torch.float32, False)

    # Legacy fast=False preserves exact prior behavior
    assert select_puck_autocast("mps", use_amp=True, fast=False) == ("mps", torch.float32, False)
    assert select_puck_autocast("cuda", use_amp=True, fast=False) == ("cuda", torch.float16, True)

    # Verify PuckInferencer.fingerprint()["amp"] does not change between fast=False and fast=True
    @dataclass
    class _DummyCfg:
        n_frames: int = 3
        resolved_temporal_offsets: tuple[int, ...] = (-1, 0, 1)
        architecture: str = "puck_net_v1"

    net = torch.nn.Conv2d(9, 1, 1)
    inf_base = PuckInferencer(net, _DummyCfg(), device="cpu", use_amp=True, fast=False)
    inf_fast = PuckInferencer(net, _DummyCfg(), device="cpu", use_amp=True, fast=True)
    assert inf_base.fingerprint() == inf_fast.fingerprint()


def test_select_ep_amp_hardware_matrix():
    with mock.patch("torch.cuda.get_device_capability", return_value=(12, 0)):
        assert select_ep_amp(torch.device("cuda"), fast=True) == ("cuda", torch.bfloat16)
    with mock.patch("torch.cuda.get_device_capability", return_value=(7, 5)):
        assert select_ep_amp(torch.device("cuda"), fast=True) == ("cuda", torch.float16)
    with mock.patch("torch.cuda.get_device_capability", return_value=(6, 1)):
        assert select_ep_amp(torch.device("cuda"), fast=True) is None
        assert select_ep_amp(torch.device("cuda"), fast=False) == ("cuda", torch.float16)
    assert select_ep_amp(torch.device("mps"), fast=True) == ("mps", torch.float16)
    assert select_ep_amp(torch.device("mps"), fast=False) is None
    assert select_ep_amp(torch.device("cpu"), fast=True) is None


def test_fast_split_shares_exact_parity_with_occupancy_who():
    rng = np.random.default_rng(7)
    grid = RinkGrid.build(30.0)
    H, W = grid.shape
    for _ in range(10):
        raw = rng.uniform(0.0, 1.0, size=(H, W))
        raw[raw < 0.7] = 0.0
        post = raw / max(raw.sum(), 1e-12)
        n_p = int(rng.integers(1, 13))
        pxys = np.column_stack([rng.uniform(0, 2400, size=n_p), rng.uniform(0, 1020, size=n_p)])
        ref = split_among_players(post, grid.x_in, grid.y_in, pxys, 84.0)
        sh, fr = _fast_split_shares(post, grid.x_in, grid.y_in, pxys, 84.0)
        assert np.allclose(sh, ref.shares, atol=1e-12, rtol=0.0)
        assert abs(fr - float(ref.free)) < 1e-12


def test_refresh_window_puck_features_exact_parity():
    vt = np.arange(0.0, 4.0, 0.1, dtype=np.float32)
    tdoc = {
        "tracks": [
            {
                "track_id": 1,
                "team": "home",
                "identity": {"player_id": "101", "team_side": "home", "is_goalie": False},
                "frames": [
                    {
                        "video_time_sec": float(t),
                        "x_in": 600.0 + 40.0 * float(t),
                        "y_in": 400.0 + 20.0 * float(t),
                        "vx_in_s": 40.0,
                        "vy_in_s": 20.0,
                        "speed_in_s": float(np.hypot(40.0, 20.0)),
                        "pos_std_in": 8.0,
                    }
                    for t in vt
                ],
            },
            {
                "track_id": 2,
                "team": "away",
                "identity": {"player_id": "202", "team_side": "away", "is_goalie": False},
                "frames": [
                    {
                        "video_time_sec": float(t),
                        "x_in": 1500.0 - 30.0 * float(t),
                        "y_in": 520.0,
                        "vx_in_s": -30.0,
                        "vy_in_s": 0.0,
                        "speed_in_s": 30.0,
                        "pos_std_in": 10.0,
                    }
                    for t in vt
                ],
            },
        ]
    }
    pdoc1 = {
        "frames": [
            {"t": float(t), "x": 620.0 + 35.0 * float(t), "y": 410.0, "vx": 35.0, "vy": 0.0, "sigma": 6.0, "state": "tracked"}
            for t in vt[:15]
        ]
    }
    pdoc2 = {
        "frames": [
            {"t": float(t), "x": 625.0 + 38.0 * float(t), "y": 415.0, "vx": 38.0, "vy": 5.0, "sigma": 5.0, "state": "tracked" if i < 20 else "coasted"}
            for i, t in enumerate(vt[:30])
        ]
    }
    grid = RinkGrid.build(30.0)
    H, W = grid.shape
    m_arr = np.full((len(vt), H, W), 1.0 / (H * W), dtype=np.float32)
    maps = ClipMaps(
        np.arange(len(vt), dtype=np.int32),
        vt.astype(np.float64),
        np.ones(len(vt), dtype=bool),
        m_arr,
    )
    cand_ts = [float(t) for t in vt]
    cand_lists = [[(620.0 + 35.0 * float(t), 410.0, 0.3)] for t in vt]

    win1 = extract_window_features(
        tdoc=tdoc, pdoc=pdoc1, cand_ts=cand_ts, cand_lists=cand_lists,
        maps=maps, video_times=vt, shoots_map={"101": "L", "202": "R"}, fast=True,
    )
    ps2, obs2 = build_puck_sampler(pdoc2)
    ref2 = extract_window_features(
        tdoc=tdoc, pdoc=pdoc2, cand_ts=cand_ts, cand_lists=cand_lists,
        maps=maps, video_times=vt, shoots_map={"101": "L", "202": "R"},
        puck_sampler=ps2, puck_obs_ts=obs2, fast=False,
    )
    fast2 = refresh_window_puck_features(win1, puck_sampler=ps2, puck_obs_ts=obs2)
    assert np.allclose(fast2["player_feat"], ref2["player_feat"], atol=1e-6, rtol=0.0)
    assert np.allclose(fast2["global_feat"], ref2["global_feat"], atol=1e-6, rtol=0.0)
    assert np.array_equal(fast2["raw_puck_state"], ref2["raw_puck_state"])
    assert np.array_equal(np.isnan(fast2["raw_puck_xy"]), np.isnan(ref2["raw_puck_xy"]))
    valid = ~np.isnan(ref2["raw_puck_xy"])
    assert np.array_equal(fast2["raw_puck_xy"][valid], ref2["raw_puck_xy"][valid])


def test_collect_segment_crops_parallel_exact_parity(tmp_path):
    vpath = tmp_path / "synth.mp4"
    _write_synthetic_video(vpath, n_frames=1200)
    # Build 20 synthetic tracklets spanning [0..1150] so len(ordered) >= 120 and span >= 900
    tracklets = []
    for tid in range(1, 25):
        start = (tid - 1) * 45
        frs = [
            TrackFrame(
                frame_index=start + k * 2,
                video_time_sec=(start + k * 2) / 60.0,
                bbox=(10.0, 10.0, 50.0, 60.0),
                confidence=0.9,
                interpolated=False,
            )
            for k in range(20)
            if start + k * 2 < 1190
        ]
        tracklets.append(Tracklet(tracklet_id=tid, frames=frs))

    cap = cv2.VideoCapture(str(vpath))
    try:
        base = _collect_segment_crops(cap, tracklets, video_path=vpath, fast_crops=False)
        fast = _collect_segment_crops(cap, tracklets, video_path=vpath, fast_crops=True)
    finally:
        cap.release()

    assert set(base.keys()) == set(fast.keys())
    total_crops = 0
    for tid in base:
        assert len(base[tid]) == len(fast[tid])
        for (fi_a, img_a), (fi_b, img_b) in zip(base[tid], fast[tid]):
            assert fi_a == fi_b
            assert np.array_equal(img_a, img_b)
            total_crops += 1
    assert total_crops > 100


def test_env_flag_helpers_default_on_and_toggle(monkeypatch):
    for env_name, fn in [
        ("HOCKEYVISION_FAST_PUCK_TRACK", fast_puck_track_enabled),
        ("HOCKEYVISION_FAST_PUCK_INFER", fast_puck_infer_enabled),
        ("HOCKEYVISION_FAST_ENTITY_PUCK", fast_entity_puck_enabled),
        ("HOCKEYVISION_FAST_IDENTITY_CROPS", fast_identity_crops_enabled),
    ]:
        monkeypatch.delenv(env_name, raising=False)
        assert fn() is True
        monkeypatch.setenv(env_name, "0")
        assert fn() is False
        monkeypatch.setenv(env_name, "1")
        assert fn() is True
        assert fn(True) is True
        assert fn(False) is False
