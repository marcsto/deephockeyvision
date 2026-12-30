"""Unit tests for Stage-1 viewport-normalized person detection & low-conf shared cache."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from deephockeyvision.detection import shared_cache
from deephockeyvision.detection.person_detector import unmap_person_boxes


def _make_synthetic_video(path: Path, n_frames: int = 20, w: int = 320, h: int = 180) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, (w, h))
    try:
        for i in range(n_frames):
            img = np.zeros((h, w, 3), dtype=np.uint8)
            cv2.rectangle(img, (40 + i * 2, 30), (280, 150), (80 + i * 5, 120, 160), -1)
            writer.write(img)
    finally:
        writer.release()


class _FakeDualDetector:
    def __init__(self) -> None:
        self.seen_shapes: list[tuple[int, int]] = []

    def predict_people(self, frames):
        self.seen_shapes.extend((f.shape[0], f.shape[1]) for f in frames)
        return [[{"bbox": [10.0, 20.0, 50.0, 80.0], "conf": 0.85}] for _ in frames]

    def predict_people_with_low_conf(self, frames, *, low_conf_threshold: float = 0.25):
        self.seen_shapes.extend((f.shape[0], f.shape[1]) for f in frames)
        primary = [[{"bbox": [10.0, 20.0, 50.0, 80.0], "conf": 0.85}] for _ in frames]
        low = [
            [
                {"bbox": [60.0, 30.0, 90.0, 90.0], "conf": 0.37},
                # Upper-stand tiny spectator box (y2=18 < 0.22*140=30.8, h=6 < 0.055*140=7.7): must be pruned!
                {"bbox": [100.0, 12.0, 108.0, 18.0], "conf": 0.33},
                # Duplicate of primary box (IoU=1.0 >= 0.65): must be pruned!
                {"bbox": [10.0, 20.0, 50.0, 80.0], "conf": 0.41},
            ]
            for _ in frames
        ]
        return primary, low


def test_unmap_person_boxes_offsets_and_clips():
    boxes = [{"bbox": [10.0, 5.0, 120.0, 95.0], "conf": 0.8}]
    unmapped = unmap_person_boxes(boxes, (200, 100, 300, 180), full_w=310, full_h=190)
    assert len(unmapped) == 1
    assert unmapped[0]["bbox"] == [210.0, 105.0, 310.0, 190.0]
    assert unmapped[0]["conf"] == 0.8


def test_ensure_cache_viewport_crop_and_low_conf_emission(tmp_path: Path):
    video = tmp_path / "bordered.mp4"
    _make_synthetic_video(video, n_frames=12, w=320, h=180)
    det = _FakeDualDetector()
    cache_path = tmp_path / "bordered.json"

    vp_nat = (40, 20, 280, 160)
    payload = shared_cache.ensure_cache(
        cache_path,
        video,
        "rtdetr_v2_r50_gpupre",
        [0, 2, 4, 6],
        device="cpu",
        detector=det,
        viewport_normalize=True,
        viewport_native=vp_nat,
        viewport_resolved=True,
        low_conf_cache=True,
    )
    assert det.seen_shapes == [(140, 240)] * 4
    assert payload["viewport_native"] == [40, 20, 280, 160]
    row0 = payload["frames"][0]
    assert row0["detections"] == [{"bbox": [50.0, 40.0, 90.0, 100.0], "conf": 0.85}]
    # Primary JSON stays completely clean (zero low_conf bloat in shared_person_boxes_v1)
    assert "low_conf_detections" not in row0
    sidecar_path = shared_cache.low_conf_sidecar_path(cache_path)
    assert sidecar_path.is_file()

    # read_cache stays backward-compatible without knowing viewport
    reloaded = shared_cache.read_cache(cache_path, video, "rtdetr_v2_r50_gpupre")
    assert reloaded["fingerprint"] == payload["fingerprint"]

    # Binary sidecar loads & scales cleanly to 720p-like target (upper-stand & primary-dup pruned)
    lc = shared_cache.load_low_conf_sidecar(
        cache_path, [0, 2], width=160, height=90, compact=False,
        expected_fingerprint=reloaded["fingerprint"],
    )
    assert set(lc.keys()) == {0, 2}
    assert len(lc[0]) == 1
    assert lc[0][0]["bbox"] == [50.0, 25.0, 65.0, 55.0]
    assert abs(lc[0][0]["conf"] - 0.37) < 0.01
    lc_compact = shared_cache.load_low_conf_sidecar(cache_path, [0, 2], width=160, height=90, compact=True)
    assert len(lc_compact[0]) == 1
    assert lc_compact[0][0][:4] == [50.0, 25.0, 65.0, 55.0]
    assert abs(lc_compact[0][0][4] - 0.37) < 0.01
    # Fingerprint mismatch fails closed (returns empty)
    assert shared_cache.load_low_conf_sidecar(cache_path, [0], expected_fingerprint="wrong-fp") == {}

    # Legacy dict-format low_conf_detections remains readable via low_conf_rows_for
    legacy_pl = {
        "width": 320,
        "height": 180,
        "frames": [{"frame_index": 0, "low_conf_detections": [{"bbox": [100.0, 50.0, 130.0, 110.0], "conf": 0.37}]}],
    }
    assert shared_cache.low_conf_rows_for(legacy_pl, [0], width=160, height=90, compact=True)[0] == [[50.0, 25.0, 65.0, 55.0, 0.37]]


def test_fullscreen_cache_bit_exact_and_backward_compatible_missing_low_conf(tmp_path: Path):
    video = tmp_path / "full.mp4"
    _make_synthetic_video(video, n_frames=10, w=320, h=180)
    det_base = _FakeDualDetector()
    det_vp = _FakeDualDetector()
    p_base = tmp_path / "base.json"
    p_vp = tmp_path / "vp.json"

    base_pl = shared_cache.ensure_cache(
        p_base, video, "rtdetr_v2_r50_gpupre", [0, 2, 4],
        device="cpu", detector=det_base, viewport_normalize=False, low_conf_cache=False,
    )
    vp_pl = shared_cache.ensure_cache(
        p_vp, video, "rtdetr_v2_r50_gpupre", [0, 2, 4],
        device="cpu", detector=det_vp, viewport_normalize=True,
        viewport_native=None, viewport_resolved=True, low_conf_cache=False,
    )
    assert "viewport_native" not in base_pl
    assert "viewport_native" not in vp_pl
    assert base_pl["frames"] == vp_pl["frames"]
    # Legacy cache without low_conf_detections returns empty dict cleanly
    assert shared_cache.low_conf_rows_for(base_pl, [0, 2, 4]) == {}
