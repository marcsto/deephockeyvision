"""Runtime-refiner tests: zero-init model leaves points at the footpoint.

The refiner is the production path (rink_pipeline P3); it must build inputs
through the same `dataset` code as training, and with a zero-init net the
model point must equal the raw footpoint so enabling the flag with an
untrained checkpoint cannot change production output.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from deephockeyvision.playerxy.dataset import XyDatasetConfig
from deephockeyvision.playerxy.infer import XyPointRefiner
from deephockeyvision.playerxy.model import XyPointNet, save_checkpoint

H_R2I = np.asarray([[0.5, 0.0, 10.0], [0.0, 0.5, 20.0], [0.0, 0.0, 1.0]])
H_I2R = np.linalg.inv(H_R2I)


@pytest.fixture()
def refiner(tmp_path):
    torch.manual_seed(0)
    model = XyPointNet(pretrained=False)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model)
    return XyPointRefiner(path, device="cpu")


def _det(x1: float, y1: float, x2: float, y2: float) -> dict:
    return {"bbox": [x1, y1, x2, y2], "u": (x1 + x2) / 2.0, "v": y2, "conf": 0.9}


def test_zero_init_refiner_is_identity_on_points(refiner):
    frame = np.full((720, 1280, 3), 70, dtype=np.uint8)
    dets = [_det(600, 300, 660, 420), _det(100, 100, 150, 260)]
    refiner.refine(frame, dets, H_R2I, H_I2R)
    for det in dets:
        assert det["u_model"] == pytest.approx(det["u"], abs=1e-4)
        assert det["v_model"] == pytest.approx(det["v"], abs=1e-4)
        assert len(det["sigma_px"]) == 2 and det["sigma_px"][0] > 0


def test_tiny_boxes_are_skipped(refiner):
    frame = np.full((720, 1280, 3), 70, dtype=np.uint8)
    tiny = _det(600, 300, 640, 310)  # 10 px tall < min_bbox_height_px
    dets = [tiny]
    refiner.refine(frame, dets, H_R2I, H_I2R)
    assert "u_model" not in tiny


def test_empty_detections_no_op(refiner):
    frame = np.full((64, 64, 3), 70, dtype=np.uint8)
    refiner.refine(frame, [], H_R2I, H_I2R)  # must not raise


def test_batched_infer_prepared_matches_per_frame_refine(tmp_path):
    """prepare+infer_prepared concatenated across frames == per-frame refine.

    eval_e2e batches a whole clip's samples into one forward; that must be a
    pure regrouping. A zero-init head would pass trivially (delta always 0),
    so perturb every parameter first.
    """
    torch.manual_seed(3)
    model = XyPointNet(pretrained=False)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model)
    refiner = XyPointRefiner(path, device="cpu")

    rng = np.random.default_rng(11)
    frames = [rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8).astype(np.uint8) for _ in range(2)]
    per_frame_dets = [
        [_det(600, 300, 660, 420), _det(100, 100, 150, 260), _det(900, 380, 970, 520)],
        [_det(300, 200, 360, 330), _det(700, 150, 760, 290)],
    ]

    reference = [[dict(d) for d in dets] for dets in per_frame_dets]
    for frame, dets in zip(frames, reference):
        refiner.refine(frame, dets, H_R2I, H_I2R)

    batched = [[dict(d) for d in dets] for dets in per_frame_dets]
    all_images, all_scalars, all_dets = [], [], []
    for frame, dets in zip(frames, batched):
        images, scalars, eligible = refiner.prepare(frame, dets, H_R2I, H_I2R)
        all_images.extend(images)
        all_scalars.extend(scalars)
        all_dets.extend(eligible)
    refiner.infer_prepared(all_images, all_scalars, all_dets, chunk_size=3)  # forces a chunk boundary

    for ref_dets, got_dets in zip(reference, batched):
        for ref, got in zip(ref_dets, got_dets):
            assert got["u_model"] == pytest.approx(ref["u_model"], abs=1e-4)
            assert got["v_model"] == pytest.approx(ref["v_model"], abs=1e-4)
            assert got["sigma_px"] == pytest.approx(ref["sigma_px"], abs=1e-4)


def test_refiner_respects_config(tmp_path):
    torch.manual_seed(0)
    model = XyPointNet(pretrained=False)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model)
    refiner = XyPointRefiner(path, device="cpu", cfg=XyDatasetConfig(min_bbox_height_px=200.0))
    frame = np.full((720, 1280, 3), 70, dtype=np.uint8)
    det = _det(600, 300, 660, 420)  # 120 px tall < 200 threshold
    refiner.refine(frame, [det], H_R2I, H_I2R)
    assert "u_model" not in det
