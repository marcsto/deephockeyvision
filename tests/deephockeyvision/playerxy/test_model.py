"""Tests for the XY point net: zero-init baseline property, loss math, checkpoint IO."""

from __future__ import annotations

import pytest
import torch

from deephockeyvision.playerxy.model import XyPointNet, load_checkpoint, save_checkpoint, xy_loss


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return XyPointNet(pretrained=False)


def _batch(batch_size: int = 2):
    torch.manual_seed(1)
    return torch.rand(batch_size, 4, 256, 128), torch.rand(batch_size, 4)


def test_zero_init_predicts_the_baseline(model):
    image, scalars = _batch()
    out = model(image, scalars)
    assert out["delta"].shape == (2, 2) and out["log_sigma"].shape == (2, 2)
    assert torch.allclose(out["delta"], torch.zeros(2, 2), atol=1e-7)  # == bottom-center footpoint
    assert torch.allclose(out["log_sigma"], torch.zeros(2, 2), atol=1e-7)


def test_loss_values_are_analytic():
    prediction = {"delta": torch.zeros(1, 2), "log_sigma": torch.zeros(1, 2)}
    assert xy_loss(prediction, torch.zeros(1, 2)).item() == pytest.approx(0.0)
    target = torch.tensor([[0.6, -0.8]])
    assert xy_loss(prediction, target).item() == pytest.approx(0.5 * (0.36 + 0.64) / 2, abs=1e-6)
    assert xy_loss(prediction, target, huber_warmup=True).item() > 0.0


def test_gradients_flow_and_loss_can_decrease(model):
    image, scalars = _batch(4)
    target = torch.tensor([[0.1, 0.3]]).repeat(4, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    first = None
    for _ in range(4):
        loss = xy_loss(model(image, scalars), target, huber_warmup=True)
        if first is None:
            first = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert xy_loss(model(image, scalars), target, huber_warmup=True).item() < first


def test_checkpoint_roundtrip(tmp_path, model):
    image, scalars = _batch()
    expected = model(image, scalars)["delta"]
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model, {"note": "test"})
    loaded, extra = load_checkpoint(path, device="cpu")
    assert extra["note"] == "test"
    assert torch.allclose(loaded(image, scalars)["delta"], expected, atol=1e-6)
