from dataclasses import asdict

import pytest
import torch

from deephockeyvision.puck.infer import PuckInferencer
from deephockeyvision.puck.temporal_heatmap import (
    TEMPORAL_HEATMAP_ARCHITECTURE,
    PuckTemporalHeatmapConfig,
    PuckTemporalHeatmapNet,
    temporal_heatmap_correction_loss,
)


OFFSETS = (-30, -15, -1, 0, 1, 15, 30)


def _config(mode: str = "ordered") -> PuckTemporalHeatmapConfig:
    return PuckTemporalHeatmapConfig(
        temporal_offsets=OFFSETS,
        base_channels=8,
        context_mode=mode,
        projection_channels=4,
        fusion_channels=8,
    )


def test_zero_init_is_tensor_exact_base() -> None:
    torch.manual_seed(3)
    net = PuckTemporalHeatmapNet(_config()).eval()
    x = torch.randn(2, 21, 32, 32)
    local = torch.cat([x[:, 6:9], x[:, 9:12], x[:, 12:15]], dim=1)
    with torch.no_grad():
        expected = net.base(local)
        actual = net(x)

    for key in ("heatmap", "offset", "visibility"):
        assert torch.equal(actual[key], expected[key])
    assert torch.count_nonzero(actual["_heatmap_delta"]) == 0

    changed = x.clone()
    changed[:, :6] += 100.0
    changed[:, 15:] -= 100.0
    with torch.no_grad():
        changed_output = net(changed)
    assert torch.equal(changed_output["heatmap"], actual["heatmap"])


def test_ordered_and_repeat_center_route_exact_content_with_same_capacity() -> None:
    x = torch.zeros(1, 21, 8, 8)
    for index in range(7):
        x[:, 3 * index : 3 * (index + 1)] = float(index + 1)

    ordered = PuckTemporalHeatmapNet(_config("ordered"))
    repeated = PuckTemporalHeatmapNet(_config("repeat_center"))
    ordered_routed = ordered._route_context_stacks(x).reshape(7, 9, 8, 8)
    repeated_routed = repeated._route_context_stacks(x).reshape(7, 9, 8, 8)

    assert [float(row[0, 0, 0]) for row in ordered_routed] == [1, 2, 3, 4, 5, 6, 7]
    # Only distant evidence is ablated; real -1/0/+1 stays intact.
    assert [float(row[0, 0, 0]) for row in repeated_routed] == [4, 4, 3, 4, 5, 4, 4]
    for row in ordered_routed:
        assert torch.equal(row[0:3], row[3:6])
        assert torch.equal(row[0:3], row[6:9])
    assert sum(p.numel() for p in ordered.parameters()) == sum(
        p.numel() for p in repeated.parameters()
    )


def test_base_is_frozen_in_eval_and_unchanged_by_optimizer_step() -> None:
    torch.manual_seed(4)
    net = PuckTemporalHeatmapNet(_config()).train()
    before = {name: value.clone() for name, value in net.base.state_dict().items()}
    assert not net.base.training
    assert all(not parameter.requires_grad for parameter in net.base.parameters())

    optimizer = torch.optim.AdamW(
        [parameter for parameter in net.parameters() if parameter.requires_grad],
        lr=1e-3,
    )
    output = net(torch.randn(2, 21, 32, 32))
    output["heatmap"].sum().backward()
    optimizer.step()

    for name, value in net.base.state_dict().items():
        assert torch.equal(value, before[name])
    assert net.residual.weight.grad is not None


def test_delta_is_clamped() -> None:
    net = PuckTemporalHeatmapNet(_config()).eval()
    with torch.no_grad():
        net.residual.bias.fill_(100.0)
        output = net(torch.randn(1, 21, 32, 32))
    assert output["_heatmap_delta"].max() <= net.cfg.max_delta_logit
    assert output["_heatmap_delta"].min() >= -net.cfg.max_delta_logit


def test_checkpoint_round_trip_through_inferencer(tmp_path) -> None:
    torch.manual_seed(5)
    net = PuckTemporalHeatmapNet(_config()).eval()
    checkpoint = tmp_path / "temporal_heatmap.pt"
    torch.save(
        {
            "architecture": TEMPORAL_HEATMAP_ARCHITECTURE,
            "config": asdict(net.cfg),
            "model": net.state_dict(),
        },
        checkpoint,
    )
    loaded = PuckInferencer.load(checkpoint, device="cpu", use_amp=False)
    assert loaded.n_frames == 7
    assert loaded.temporal_offsets == OFFSETS
    assert loaded.fingerprint()["architecture"] == TEMPORAL_HEATMAP_ARCHITECTURE

    x = torch.randn(1, 21, 32, 32)
    with torch.no_grad():
        expected = net(x)
        actual = loaded.net(x)
    for key in ("heatmap", "offset", "visibility"):
        assert torch.equal(actual[key], expected[key])


def _loss_batch() -> dict[str, torch.Tensor]:
    target = torch.zeros(1, 8, 8)
    target[:, 4, 4] = 1.0
    return {"heatmap": target, "weight": torch.ones_like(target)}


def test_correction_loss_leaves_base_hit_positive_without_dense_pressure() -> None:
    base = torch.full((1, 1, 8, 8), -4.6)
    base[:, :, 4, 4] = 0.0
    logits = base.clone().requires_grad_()
    losses = temporal_heatmap_correction_loss(
        {
            "heatmap": logits,
            "_base_heatmap": base,
            "_heatmap_delta": logits - base,
        },
        _loss_batch(),
        ["positive"],
    )
    assert losses["correction_base_hit_n"].item() == 1
    assert losses["correction_base_miss_n"].item() == 0
    assert losses["loss"].item() == pytest.approx(0.0)


def test_correction_loss_targets_base_misses_and_certified_negative_peaks() -> None:
    base = torch.full((1, 1, 8, 8), -4.6)
    logits = base.clone().requires_grad_()
    miss = temporal_heatmap_correction_loss(
        {
            "heatmap": logits,
            "_base_heatmap": base,
            "_heatmap_delta": logits - base,
        },
        _loss_batch(),
        ["positive"],
    )
    assert miss["correction_base_miss_n"].item() == 1
    assert miss["correction_recovery"].item() > 0
    miss["loss"].backward()
    assert logits.grad is not None
    assert logits.grad[0, 0, 4, 4] < 0

    negative_logits = base.clone()
    negative_logits[:, :, 2, 2] = 0.0
    negative_logits.requires_grad_()
    negative = temporal_heatmap_correction_loss(
        {
            "heatmap": negative_logits,
            "_base_heatmap": base,
            "_heatmap_delta": negative_logits - base,
        },
        {"heatmap": torch.zeros(1, 8, 8), "weight": torch.ones(1, 8, 8)},
        ["negative"],
    )
    assert negative["correction_negative"].item() > 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_frames": 6, "temporal_offsets": (-15, -1, 0, 1, 15, 30)},
        {"projection_channels": 6},
        {"context_mode": "bad"},
    ],
)
def test_config_rejects_invalid_contracts(kwargs) -> None:
    with pytest.raises(ValueError):
        PuckTemporalHeatmapConfig(**kwargs)
