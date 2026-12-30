from dataclasses import asdict

import pytest
import torch

from deephockeyvision.puck.infer import PuckInferencer
from deephockeyvision.puck.model import PuckNet, PuckNetConfig
from deephockeyvision.puck.temporal_residual import (
    TEMPORAL_RESIDUAL_ARCHITECTURE,
    PuckTemporalResidualConfig,
    PuckTemporalResidualNet,
    nontarget_peak_guard,
)


def _model():
    torch.manual_seed(7)
    base_cfg = PuckNetConfig(temporal_offsets=(-1, 0, 1))
    base = PuckNet(base_cfg).eval()
    cfg = PuckTemporalResidualConfig(
        n_frames=5,
        temporal_offsets=(-30, -1, 0, 1, 30),
    )
    net = PuckTemporalResidualNet(cfg)
    net.load_base_state(base.state_dict())
    return base, net, cfg


def test_zero_residual_is_exact_base_and_ignores_outer_frames():
    base, net, _cfg = _model()
    net.eval()
    x = torch.rand(2, 15, 64, 64)
    expected = base(x[:, 3:12])
    actual = net(x)
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=1e-6)

    changed = x.clone()
    changed[:, :3] = torch.rand_like(changed[:, :3])
    changed[:, 12:] = torch.rand_like(changed[:, 12:])
    after = net(changed)
    for key in actual:
        torch.testing.assert_close(after[key], actual[key], rtol=0, atol=0)


def test_training_keeps_base_bn_frozen_and_gradients_in_adapters_only():
    _base, net, _cfg = _model()
    net.train()
    base_bn = [module for module in net.base.modules() if isinstance(module, torch.nn.BatchNorm2d)]
    assert base_bn and all(not module.training for module in base_bn)
    before_stats = [(module.running_mean.clone(), module.running_var.clone()) for module in base_bn]

    x = torch.rand(2, 15, 64, 64)
    output = net(x)
    loss = output["heatmap"].mean() + output["offset"].mean() + output["visibility"].mean()
    loss.backward()
    assert all(parameter.grad is None for parameter in net.base.parameters())
    final_gradient = net.film_projection.weight.grad
    assert final_gradient is not None and torch.isfinite(final_gradient).all()
    assert bool((final_gradient != 0).any())
    for module, (mean, variance) in zip(base_bn, before_stats):
        assert torch.equal(module.running_mean, mean)
        assert torch.equal(module.running_var, variance)


def test_repeat_center_control_ignores_historical_pixels_after_adapter_moves():
    base, _ordered, _cfg = _model()
    cfg = PuckTemporalResidualConfig(
        n_frames=5,
        temporal_offsets=(-30, -1, 0, 1, 30),
        context_mode="repeat_center",
    )
    net = PuckTemporalResidualNet(cfg)
    net.load_base_state(base.state_dict())
    torch.nn.init.normal_(net.film_projection.weight, std=0.01)
    net.eval()
    x = torch.rand(1, 15, 64, 64)
    changed = x.clone()
    changed[:, :3] = torch.rand_like(changed[:, :3])
    changed[:, 12:] = torch.rand_like(changed[:, 12:])
    with torch.no_grad():
        before = net(x)
        after = net(changed)
    for key in ("heatmap", "offset", "visibility"):
        torch.testing.assert_close(after[key], before[key], rtol=0, atol=0)


def test_nontarget_peak_guard_is_one_sided_and_masks_target_region():
    base = torch.full((1, 1, 16, 16), -4.0)
    base[0, 0, 2, 2] = -2.5
    base[0, 0, 12, 12] = -2.0
    target = torch.zeros((1, 16, 16))
    target[0, 12, 12] = 1.0
    weight = torch.ones_like(target)

    changed = base.clone()
    changed[0, 0, 2, 2] = -1.5  # unsafe score heating
    changed[0, 0, 12, 12] = 1.0  # supervised target: deliberately free
    guard, stats = nontarget_peak_guard(
        {"heatmap": changed, "_base_heatmap": base}, target, weight, k=2
    )
    assert guard > 0
    assert stats["temporal_new_peak_crossings"] == 1

    suppressed = base.clone()
    suppressed[0, 0, 2, 2] = -3.5
    suppressed[0, 0, 12, 12] = 1.0
    guard, stats = nontarget_peak_guard(
        {"heatmap": suppressed, "_base_heatmap": base}, target, weight, k=2
    )
    assert guard == 0
    assert stats["temporal_new_peak_crossings"] == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_nontarget_peak_guard_new_peak_has_finite_loss_and_gradient(dtype):
    base = torch.full((1, 1, 16, 16), -6.0, dtype=dtype)
    changed = base.clone()
    changed[0, 0, 3, 3] = -1.5
    changed.requires_grad_(True)
    target = torch.zeros((1, 16, 16), dtype=dtype)
    weight = torch.ones_like(target)
    guard, _stats = nontarget_peak_guard(
        {"heatmap": changed, "_base_heatmap": base}, target, weight, k=5
    )
    assert torch.isfinite(guard)
    guard.backward()
    assert changed.grad is not None
    assert torch.isfinite(changed.grad).all()


def test_nontarget_peak_guard_empty_safe_mask_is_zero_and_finite():
    base = torch.randn(2, 1, 16, 16)
    changed = torch.randn_like(base, requires_grad=True)
    target = torch.zeros((2, 16, 16))
    weight = torch.zeros_like(target)
    guard, stats = nontarget_peak_guard(
        {"heatmap": changed, "_base_heatmap": base}, target, weight, k=5
    )
    assert torch.isfinite(guard)
    assert guard == 0
    assert stats["temporal_new_peak_crossings"] == 0
    guard.backward()
    assert changed.grad is not None
    assert torch.isfinite(changed.grad).all()


def test_residual_checkpoint_round_trips_through_inferencer(tmp_path):
    _base, net, cfg = _model()
    path = tmp_path / "residual.pt"
    torch.save(
        {
            "architecture": TEMPORAL_RESIDUAL_ARCHITECTURE,
            "model": net.state_dict(),
            "config": asdict(cfg),
            "epoch": -1,
        },
        path,
    )
    loaded = PuckInferencer.load(path, device="cpu")
    assert loaded.n_frames == 5
    assert loaded.temporal_offsets == (-30, -1, 0, 1, 30)
    assert loaded.fingerprint()["architecture"] == TEMPORAL_RESIDUAL_ARCHITECTURE
    x = torch.rand(1, 15, 64, 64)
    net.eval()
    with torch.no_grad():
        expected = net(x)
        actual = loaded.net(x)
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_frames": 4, "temporal_offsets": (-30, -1, 0, 1)},
        {"n_frames": 5, "temporal_offsets": (-30, -2, 0, 1, 30)},
        {"n_frames": 5, "temporal_offsets": (-30, -1, 0, 0, 30)},
    ],
)
def test_residual_config_rejects_invalid_offset_contract(kwargs):
    with pytest.raises(ValueError):
        PuckTemporalResidualConfig(**kwargs)
