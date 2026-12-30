"""Tests for the XY crop dataset: geometry, normalization, aug, filtering."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from deephockeyvision.playerxy.dataset import (
    CROP_HEIGHT,
    CROP_WIDTH,
    XyCropDataset,
    XyDatasetConfig,
    in_val_split,
    is_hard_stratum,
    sample_weights,
    usable_record,
)


@pytest.fixture()
def record(tmp_path):
    image_path = tmp_path / "frame.jpg"
    frame = np.random.default_rng(3).integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)
    cv2.imwrite(str(image_path), frame)
    return {
        "clip_id": "2024099996_1",
        "bbox": [600.0, 300.0, 660.0, 420.0],  # h = 120
        "foot_uv": [630.0, 420.0],
        "target_uv": [640.0, 440.0],  # Δ_norm = (10/120, 20/120)
        "px_per_ft": 8.0,
        "implied_height_ft": 9.5,
        "near_board_dist_ft": 30.0,
        "image_path": str(image_path),
    }


def test_item_shapes_and_target(record):
    dataset = XyCropDataset([record], train=False)
    assert len(dataset) == 1
    item = dataset[0]
    assert tuple(item["image"].shape) == (4, CROP_HEIGHT, CROP_WIDTH)
    assert item["image"].dtype.is_floating_point
    assert item["target"][0].item() == pytest.approx(10.0 / 120.0, abs=1e-6)
    assert item["target"][1].item() == pytest.approx(20.0 / 120.0, abs=1e-6)
    assert item["bbox_height_px"].item() == pytest.approx(120.0)
    mask = item["image"][3]
    assert 0.05 < mask.mean().item() < 0.95  # subject box covers part of the crop
    assert not bool(item["is_hard"])


def test_flip_negates_du(record):
    cfg = XyDatasetConfig(jitter_frac=0.0, flip_prob=1.0, color_jitter=0.0)
    dataset = XyCropDataset([record], cfg, train=True)
    item = dataset[0]
    assert item["target"][0].item() == pytest.approx(-10.0 / 120.0, abs=1e-6)
    assert item["target"][1].item() == pytest.approx(20.0 / 120.0, abs=1e-6)


def test_usable_record_filters(record):
    cfg = XyDatasetConfig()
    assert usable_record(record, cfg)
    assert not usable_record({**record, "bbox": [600, 300, 660, 310]}, cfg)  # tiny box
    assert not usable_record({**record, "image_path": None}, cfg)
    assert not usable_record({**record, "target_uv": [630.0 + 120 * 10, 420.0]}, cfg)  # junk offset


def test_hard_stratum_weighting(record):
    cfg = XyDatasetConfig()
    hard = {**record, "implied_height_ft": 4.0}
    near = {**record, "near_board_dist_ft": 2.0}
    assert not is_hard_stratum(record, cfg)
    assert is_hard_stratum(hard, cfg) and is_hard_stratum(near, cfg)
    weights = sample_weights([record, hard, near], cfg)
    assert weights.tolist() == [1.0, cfg.hard_stratum_weight, cfg.hard_stratum_weight]


def test_val_split_is_deterministic_by_game():
    games = [f"20240200{i:02d}" for i in range(50)]
    flags = [in_val_split(g, 0.2) for g in games]
    assert flags == [in_val_split(g, 0.2) for g in games]
    assert 2 <= sum(flags) <= 20  # roughly 20% of 50
