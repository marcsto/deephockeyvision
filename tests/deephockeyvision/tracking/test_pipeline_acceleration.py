"""Unit tests for Stage 2 camera and Stage 4 puck pipeline acceleration."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import torch

from deephockeyvision.puck import (
    fused_inferred_pass as fip,
    occupancy_inferred_pass as oip,
    prior_inferred_pass as pip,
)
from deephockeyvision.puck.occupancy_smoother import OccupancyConfig, RinkGrid
from deephockeyvision.rink import batch_worker as bw
from deephockeyvision.rink.feature_seg import infer as fseg_infer
from deephockeyvision.rink.provenance import stamp
from deephockeyvision.tracking import game_puck as gp


def _write_synthetic_video(path: Path, n_frames: int = 24, width: int = 160, height: int = 96) -> None:
    """Write a lossless-ish synthetic video where each frame encodes its own index."""
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, (width, height))
    assert writer.isOpened(), f"failed to create synthetic video at {path}"
    try:
        for idx in range(n_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = (idx * 9) % 251
            frame[:, :, 1] = (idx * 17 + 40) % 251
            frame[:, :, 2] = (idx * 29 + 80) % 251
            cv2.rectangle(frame, (10 + idx * 2, 10), (30 + idx * 2, 40), (240, 220, 200), -1)
            writer.write(frame)
    finally:
        writer.release()


def test_read_selected_frames_grab_parity_and_shared_pool(tmp_path: Path) -> None:
    vid1 = tmp_path / "game_a.avi"
    vid2 = tmp_path / "game_b.avi"
    _write_synthetic_video(vid1, n_frames=20, width=160, height=96)
    _write_synthetic_video(vid2, n_frames=12, width=160, height=96)

    want = [2, 5, 6, 11, 17]
    cap_a = cv2.VideoCapture(str(vid1))
    cap_b = cv2.VideoCapture(str(vid1))
    try:
        ref = fip.read_selected_frames(cap_a, want, width=80, height=48, fast_read=False)
        fast = fip.read_selected_frames(cap_b, want, width=80, height=48, fast_read=True)
    finally:
        cap_a.release()
        cap_b.release()

    assert sorted(ref.keys()) == want
    assert sorted(fast.keys()) == want
    for fi in want:
        assert np.array_equal(ref[fi], fast[fi]), f"frame {fi} mismatch under cap.grab()"

    # SharedVideoCapturePool reuses handle for same path and rotates on path change.
    with fip.SharedVideoCapturePool(fast_read=True) as pool:
        h1 = pool.get(vid1)
        h2 = pool.get(vid1)
        assert h1 is h2
        h3 = pool.get(vid2)
        assert h3 is not h1
        assert h3.isOpened()


def test_feature_seg_select_autocast_dtype_matrix(monkeypatch) -> None:
    # CPU always disables autocast.
    assert fseg_infer.select_autocast_dtype("cpu", fast=True) == (torch.float32, False)
    assert fseg_infer.select_autocast_dtype("cpu", fast=False) == (torch.float32, False)

    # Legacy mode keeps bfloat16 on accelerators.
    assert fseg_infer.select_autocast_dtype("cuda", fast=False) == (torch.bfloat16, True)
    assert fseg_infer.select_autocast_dtype("mps", fast=False) == (torch.bfloat16, True)

    # Apple Silicon MPS uses native float16 when fast=True.
    assert fseg_infer.select_autocast_dtype("mps", fast=True) == (torch.float16, True)

    # CUDA capability dispatch: SM < 7.0 (Pascal) uses native FP32 (bf16 rollback via env); SM >= 7.0 uses fp16.
    with patch.object(torch.cuda, "get_device_capability", return_value=(6, 1)):
        assert fseg_infer.select_autocast_dtype("cuda:0", fast=True) == (torch.float32, False)
        with monkeypatch.context() as env:
            env.setenv("HOCKEYVISION_PASCAL_NATIVE_FP32", "0")
            assert fseg_infer.select_autocast_dtype("cuda:0", fast=True) == (torch.bfloat16, True)
    for cap_tuple in ((7, 0), (7, 5), (8, 6), (12, 0)):
        with patch.object(torch.cuda, "get_device_capability", return_value=cap_tuple):
            assert fseg_infer.select_autocast_dtype("cuda:0", fast=True) == (torch.float16, True)


def test_clean_masks_fast_bit_exact_parity() -> None:
    rng = np.random.default_rng(42)
    h, w = 180, 320
    masks = {}

    # Empty mask
    masks["empty"] = np.zeros((h, w), dtype=bool)

    # Single component
    single = np.zeros((h, w), dtype=bool)
    single[40:90, 50:120] = True
    masks["single"] = single

    # Large component + tiny spurious blobs + medium kept component
    multi = np.zeros((h, w), dtype=bool)
    multi[10:70, 20:80] = True        # 3600 px
    multi[100:130, 150:190] = True    # 1200 px (>= 0.15 * 3600 = 540 -> kept)
    multi[150:155, 250:260] = True    # 50 px (< 540 -> dropped)
    multi[0:4, 0:4] = True            # 16 px touching border -> dropped
    masks["multi"] = multi

    # All components equal (keep_mask.all())
    all_kept = np.zeros((h, w), dtype=bool)
    all_kept[20:40, 20:40] = True
    all_kept[80:100, 200:220] = True
    masks["all_kept"] = all_kept

    # Random scattered blobs
    noisy = np.zeros((h, w), dtype=bool)
    for _ in range(12):
        y0 = int(rng.integers(0, h - 25))
        x0 = int(rng.integers(0, w - 25))
        sz = int(rng.integers(2, 24))
        noisy[y0 : y0 + sz, x0 : x0 + sz] = True
    masks["noisy"] = noisy

    ref = fseg_infer.clean_masks(masks, fast=False)
    fast = fseg_infer.clean_masks(masks, fast=True)
    assert set(ref) == set(fast)
    for k in ref:
        assert np.array_equal(ref[k], fast[k]), f"mask {k!r} differed"


class _DummyV2BModel(torch.nn.Module):
    """Deterministic lightweight stand-in for occlusion_prior_v2b."""

    def forward(self, x: torch.Tensor):
        b, _c, h, w = x.shape
        gh, gw = h // 8, w // 8
        # Deterministic spatial score derived from the input tensor itself.
        pooled = torch.nn.functional.avg_pool2d(x[:, :3].mean(dim=1, keepdim=True), kernel_size=8, stride=8)
        grid_logits = pooled.flatten(1) * 2.0
        off_frame = torch.zeros((b, 1), dtype=x.dtype, device=x.device)
        cat_logits = torch.cat([grid_logits, off_frame], dim=1)
        offsets = torch.zeros((b, 2, gh, gw), dtype=x.dtype, device=x.device)
        return cat_logits, offsets


class _DummySelector:
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = np.clip(0.2 + 0.05 * np.abs(X[:, 0]), 0.01, 0.99)
        return np.stack([1.0 - scores, scores], axis=1)


def test_fused_inferred_parity_against_standalone(tmp_path: Path) -> None:
    vid = tmp_path / "clip.avi"
    _write_synthetic_video(vid, n_frames=20, width=160, height=96)
    clip_id = "2026020001_seg0000"

    batch_dir = tmp_path / "camera_smoothed"
    tracks_dir = tmp_path / "puck"
    cand_dir = tmp_path / "puck_candidates"
    batch_dir.mkdir()
    tracks_dir.mkdir()
    cand_dir.mkdir()

    cam_frames = [
        {
            "frame_index": fi,
            "passed_gate": True,
            "camera": {
                "fov_deg": 40.0,
                "roll_deg": 0.0,
                "center_inches": [1200.0, 1900.0, -520.0],
                "target_xy_inches": [1200.0, 510.0],
            },
        }
        for fi in range(0, 20, 2)
    ]
    (batch_dir / f"{clip_id}.json").write_text(
        json.dumps({"clip_id": clip_id, "frame_size": [160, 96], "source_fps": 30.0, "frames": cam_frames}),
        encoding="utf-8",
    )
    # Tracker emits frames 0 and 12; silent on 2, 4, 6, 8, 10, 14, 16, 18.
    track_frames = [
        {"fi": 0, "t": 0.0, "x": 1200.0, "y": 510.0, "state": "tracked"},
        {"fi": 12, "t": 0.4, "x": 1240.0, "y": 520.0, "state": "tracked"},
    ]
    (tracks_dir / f"{clip_id}.puck.json").write_text(
        json.dumps({
            "clip_id": clip_id,
            "camera_fingerprint": "cam_fp_test",
            "checkpoint_sha256": "puck_sha_test",
            "frames": track_frames,
        }),
        encoding="utf-8",
    )
    cand_frames = [
        {
            "fi": fi,
            "t": round(fi / 30.0, 4),
            "candidates": [{"x_in": 1210.0 + fi, "y_in": 505.0, "score": 0.4}],
        }
        for fi in range(0, 20, 2)
    ]
    (cand_dir / f"{clip_id}.json").write_text(
        json.dumps({"clip_id": clip_id, "k": 50, "frames": cand_frames}),
        encoding="utf-8",
    )

    dummy_model = _DummyV2BModel().eval()
    selector = _DummySelector()
    occ_cfg = OccupancyConfig()
    occ_grid = RinkGrid.build(occ_cfg.cell_in)

    mc = object.__new__(pip.ModeComputer)
    mc.torch = torch
    mc.device = "cpu"
    mc.model = dummy_model

    se = object.__new__(oip.SceneEvidence)
    se.torch = torch
    se.device = "cpu"
    se.model = dummy_model

    runner = object.__new__(fip.FusedSceneRunner)
    runner.torch = torch
    runner.device = "cpu"
    runner.model = dummy_model
    runner._mean = torch.as_tensor(fip.IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    runner._std = torch.as_tensor(fip.IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)

    rp_ref = pip.process_clip(
        clip_id, season_start=2026, base_directory=str(tmp_path),
        batch_dir=batch_dir, tracks_dir=tracks_dir, candidates_dir=cand_dir,
        selector=selector, tau=0.20, mode_computer=mc, video_path=vid,
        tracks_suffix=".puck.json", fast_read=False,
    )
    maps_ref: dict[str, np.ndarray] = {}
    ro_ref = oip.process_clip(
        clip_id, season_start=2026, base_directory=str(tmp_path),
        batch_dir=batch_dir, tracks_dir=tracks_dir, candidates_dir=cand_dir,
        scene=se, grid=occ_grid, config=occ_cfg, video_path=vid,
        tracks_suffix=".puck.json", maps_out=maps_ref, fast_read=False,
    )

    with fip.SharedVideoCapturePool(fast_read=True) as pool:
        rp_fused, ro_fused, maps_fused = fip.process_clip_fused(
            clip_id, season_start=2026, base_directory=str(tmp_path),
            batch_dir=batch_dir, tracks_dir=tracks_dir, candidates_dir=cand_dir,
            runner=runner, selector=selector, tau=0.20,
            occ_grid=occ_grid, occ_config=occ_cfg,
            video_path=vid, tracks_suffix=".puck.json",
            shared_pool=pool, fast_read=True,
        )

    assert rp_ref == rp_fused
    assert ro_ref == ro_fused
    assert maps_fused is not None
    assert np.array_equal(maps_ref["fi"], maps_fused["fi"])
    assert np.array_equal(maps_ref["valid"], maps_fused["valid"])
    assert int(np.abs(maps_ref["q"].astype(int) - maps_fused["q"].astype(int)).max()) == 0


def test_decode_producer_fast_decode_bit_exact_parity(tmp_path: Path) -> None:
    vid = tmp_path / "puck_src.avi"
    _write_synthetic_video(vid, n_frames=20, width=160, height=96)
    job = gp.SegmentJob(
        clip_id="2026020001_seg0000",
        camera_path=tmp_path / "cam.json",
        video_path=vid,
        payload={"frame_size": [80, 48]},
        window_sec=(0.0, 0.6),
        first_center=2,
        last_center=16,
    )

    def _collect(fast: bool):
        import queue
        import threading

        q: queue.Queue = queue.Queue()
        stop = threading.Event()
        gp._decode_producer(
            job,
            temporal_offsets=(-1, 0, 1),
            stride=2,
            batch=3,
            out=q,
            stop=stop,
            solve_size=(80, 48),
            fast_decode=fast,
        )
        batches = []
        while True:
            kind, *parts = q.get()
            if kind == "error":
                raise RuntimeError(parts[0])
            if kind == "done":
                break
            batches.append((parts[0], parts[1]))
        return batches

    b_ref = _collect(False)
    b_fast = _collect(True)
    assert len(b_ref) == len(b_fast) > 0
    for (c_ref, a_ref), (c_fast, a_fast) in zip(b_ref, b_fast):
        assert c_ref == c_fast
        assert np.array_equal(a_ref, a_fast)


def test_enrich_xy_only_shared_capture_and_pipelined_parity(tmp_path: Path) -> None:
    vid = tmp_path / "enrich.avi"
    _write_synthetic_video(vid, n_frames=16, width=160, height=96)
    fake_xy_ckpt = tmp_path / "xy_dummy.pt"
    fake_xy_ckpt.write_bytes(b"dummy-xy-weights")

    def _make_payload(clip_id: str, start_fi: int, end_fi: int) -> dict:
        old_stamp = stamp({"contract": "test_cam_v1", "settings": {"stride": 2}})
        frames = []
        for fi in range(start_fi, end_fi, 2):
            frames.append({
                "frame_index": fi,
                "camera": {
                    "fov_deg": 40.0,
                    "roll_deg": 0.0,
                    "center_inches": [1200.0, 1900.0, -520.0],
                    "target_xy_inches": [1200.0, 510.0],
                },
                "players": [
                    {"bbox": [20.0, 10.0, 50.0, 60.0], "u": 35.0, "v": 60.0, "x_in": 0.0, "y_in": 0.0, "on_rink": False},
                    {"bbox": [70.0, 12.0, 100.0, 64.0], "u": 85.0, "v": 64.0, "x_in": 0.0, "y_in": 0.0, "on_rink": False},
                ],
                "_xy_input": {
                    "players": [
                        {"bbox": [20.2, 10.1, 50.2, 60.1], "u": 35.2, "v": 60.1},
                        {"bbox": [70.3, 12.2, 100.3, 64.2], "u": 85.3, "v": 64.2},
                    ],
                },
            })
        return {
            "clip_id": clip_id,
            "video_path": str(vid),
            "frame_size": [120, 72],
            "camera_provenance": old_stamp,
            "frames": frames,
        }

    class _MockXyRefiner:
        def __init__(self, checkpoint_path, *, device=None):
            self.device = device

        def prepare(self, frame_bgr, dets, h_r2i, h_i2r):
            imgs = [np.full((4, 8, 4), float(frame_bgr[0, 0, 0]) / 255.0, dtype=np.float32) for _ in dets]
            scals = [np.array([1.0, 0.5, 0.5, 0.5], dtype=np.float32) for _ in dets]
            return imgs, scals, list(dets)

        def infer_prepared(self, images, scalars, dets, *, chunk_size=512, pad_batch_size=None):
            for img, det in zip(images, dets):
                offset = float(img[0, 0, 0]) * 2.0
                det["u_model"] = float(det["u"]) + offset
                det["v_model"] = float(det["v"]) - offset * 0.5
                det["sigma_px"] = [1.5, 2.5]

    dir_ref = tmp_path / "ref"
    dir_fast = tmp_path / "fast"
    dir_ref.mkdir()
    dir_fast.mkdir()
    clips = ["clip_0", "clip_1"]
    for cid, (lo, hi) in zip(clips, ((0, 8), (8, 16))):
        p = _make_payload(cid, lo, hi)
        (dir_ref / f"{cid}.json").write_text(json.dumps(p), encoding="utf-8")
        (dir_fast / f"{cid}.json").write_text(json.dumps(p), encoding="utf-8")

    args = SimpleNamespace(xy_model=str(fake_xy_ckpt), device="cpu", chunk_frames=2)

    open_counts = {"ref": 0, "fast": 0}
    real_vc = cv2.VideoCapture

    def _counting_vc(mode_key: str):
        def _factory(*a, **kw):
            open_counts[mode_key] += 1
            return real_vc(*a, **kw)
        return _factory

    with patch("deephockeyvision.playerxy.infer.XyPointRefiner", _MockXyRefiner):
        with patch.object(bw.cv2, "VideoCapture", side_effect=_counting_vc("ref")):
            assert bw._enrich_xy_only(args, clips, dir_ref, fast=False) == 0
        with patch.object(bw.cv2, "VideoCapture", side_effect=_counting_vc("fast")):
            assert bw._enrich_xy_only(args, clips, dir_fast, fast=True) == 0

    assert open_counts["ref"] == 2
    assert open_counts["fast"] == 1
    for cid in clips:
        da = json.loads((dir_ref / f"{cid}.json").read_text(encoding="utf-8"))
        db = json.loads((dir_fast / f"{cid}.json").read_text(encoding="utf-8"))
        assert da == db


def test_xy_point_refiner_fixed_pad_batch_shape() -> None:
    from deephockeyvision.playerxy.infer import XyPointRefiner

    seen_shapes: list[tuple[int, ...]] = []

    class _ShapeRecordingModel(torch.nn.Module):
        def forward(self, image: torch.Tensor, scalars: torch.Tensor):
            seen_shapes.append(tuple(image.shape))
            b = image.shape[0]
            return {
                "delta": torch.full((b, 2), 0.1, dtype=torch.float32, device=image.device),
                "log_sigma": torch.zeros((b, 2), dtype=torch.float32, device=image.device),
            }

    refiner = object.__new__(XyPointRefiner)
    refiner.model = _ShapeRecordingModel()
    refiner.device = "cuda" if torch.cuda.is_available() else "cpu"
    refiner._pad_img = None
    refiner._pad_scal = None
    refiner._pad_size = 0

    imgs = [np.zeros((4, 16, 8), dtype=np.float32) for _ in range(5)]
    scals = [np.zeros((4,), dtype=np.float32) for _ in range(5)]
    dets = [{"bbox": [0.0, 0.0, 10.0, 20.0], "u": 5.0, "v": 20.0} for _ in range(5)]

    if torch.cuda.is_available():
        refiner.model.to("cuda")
        refiner.infer_prepared(imgs, scals, dets, pad_batch_size=16)
        assert seen_shapes == [(16, 4, 16, 8)]
        assert all(pytest.approx(d["u_model"], abs=1e-5) == 7.0 for d in dets)
    else:
        refiner.infer_prepared(imgs, scals, dets, pad_batch_size=16)
        assert seen_shapes == [(5, 4, 16, 8)]
