import numpy as np
import pytest
import torch

from deephockeyvision.identity.model.dataset import letterbox, to_tensor
from deephockeyvision.identity.model.net import (
    IdentityNet,
    IdentityNetConfig,
    identity_losses,
    sweater_to_digit_classes,
)


def test_sweater_digit_factorization():
    sweaters = torch.tensor([5, 10, 71, 98, 9])
    tens, units = sweater_to_digit_classes(sweaters)
    assert tens.tolist() == [0, 1, 7, 9, 0]  # 0 = "no tens digit"
    assert units.tolist() == [5, 0, 1, 8, 9]


def test_letterbox_geometry():
    tall = np.zeros((300, 80, 3), dtype=np.uint8)
    out = letterbox(tall)
    assert out.shape == (256, 128, 3)
    wide = np.zeros((50, 400, 3), dtype=np.uint8)
    out = letterbox(wide)
    assert out.shape == (256, 128, 3)
    tensor = to_tensor(out)
    assert tensor.shape == (3, 256, 128)


@pytest.mark.parametrize("num_players", [0, 17])
def test_net_forward_and_losses(num_players):
    torch.manual_seed(0)
    net = IdentityNet(IdentityNetConfig(arch="resnet18", pretrained=False, num_players=num_players))
    images = torch.randn(4, 3, 256, 128)
    outputs = net(images)
    assert outputs["number"].shape == (4, 100)
    assert outputs["tens"].shape == (4, 10)
    assert outputs["units"].shape == (4, 10)
    assert outputs["team"].shape == (4, 5)  # home/away/ref/other/camera
    assert outputs["position"].shape == (4, 3)
    assert outputs["embedding"].shape == (4, 256)

    batch = {
        "sweater": torch.tensor([5, 71, 98, 12]),
        "team": torch.tensor([0, 1, 0, 1]),
        "position": torch.tensor([0, 1, 2, 255]),  # 255 ignored
        "player_index": torch.tensor([0, 1, 2, 3]) % max(num_players, 1),
    }
    loss, parts = identity_losses(outputs, batch, net)
    assert torch.isfinite(loss)
    assert ("arcface" in parts) == (num_players > 0)
    loss.backward()  # gradients flow to the backbone
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in net.backbone.parameters())


def test_losses_mask_nonplayer_crops():
    """Ref/other crops (sweater/player_index == -1) train only the team head."""
    torch.manual_seed(0)
    net = IdentityNet(IdentityNetConfig(arch="resnet18", pretrained=False, num_players=5))
    images = torch.randn(4, 3, 256, 128)
    outputs = net(images)
    batch = {
        "sweater": torch.tensor([12, -1, 98, -1]),
        "team": torch.tensor([0, 2, 1, 3]),  # ref=2, other=3
        "position": torch.tensor([1, 255, 2, 255]),
        "player_index": torch.tensor([0, -1, 3, -1]),
    }
    loss, parts = identity_losses(outputs, batch, net)
    assert torch.isfinite(loss)

    # Masked losses must equal the losses computed on only the player rows
    # (slice the same outputs — re-running the net would change BatchNorm).
    player_rows = [0, 2]
    outputs_players = {k: v[player_rows] for k, v in outputs.items()}
    batch_players = {k: v[player_rows] for k, v in batch.items()}
    _, parts_players = identity_losses(outputs_players, batch_players, net)
    for key in ("number", "digits", "arcface"):
        assert parts[key] == pytest.approx(parts_players[key], abs=1e-5)

    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in net.backbone.parameters())


def test_losses_all_nonplayer_batch():
    """A batch of only ref/other crops must still produce a finite, backprop-able loss."""
    torch.manual_seed(0)
    net = IdentityNet(IdentityNetConfig(arch="resnet18", pretrained=False, num_players=5))
    images = torch.randn(3, 3, 256, 128)
    outputs = net(images)
    batch = {
        "sweater": torch.tensor([-1, -1, -1]),
        "team": torch.tensor([2, 3, 2]),
        "position": torch.tensor([255, 255, 255]),
        "player_index": torch.tensor([-1, -1, -1]),
    }
    loss, parts = identity_losses(outputs, batch, net)
    assert torch.isfinite(loss)
    assert parts["number"] == 0.0
    assert parts["digits"] == 0.0
    assert parts["arcface"] == 0.0
    loss.backward()  # team loss still drives gradients
    grads = [p.grad for p in net.backbone.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
