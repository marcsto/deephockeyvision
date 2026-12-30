"""XY point net: player crop -> (Δu, Δv, σu, σv) in bbox-height units.

Small timm backbone (4 input channels: RGB + subject-bbox mask) with a scalar-
conditioned regression head. The final layer is zero-initialized, so an
untrained net predicts Δ = 0 — exactly today's bottom-center baseline — and
log σ = 0. Training can only improve on production behavior from step one.

Loss: Huber warmup on Δ (stabilizes the backbone before σ starts gating
gradients), then per-axis Gaussian NLL so σ becomes a calibrated confidence
downstream consumers (tracker, identity assignment) can weight by.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from deephockeyvision.playerxy.geometry import (
    N_SCALARS_V1,
    SCALAR_VERSION_V1,
    SCALAR_VERSION_V2,
    n_scalars_for_version,
)

DEFAULT_BACKBONE = "convnext_atto"
N_SCALARS = N_SCALARS_V1
LOG_SIGMA_BOUNDS = (-4.0, 3.0)


class XyPointNet(nn.Module):
    def __init__(
        self,
        backbone: str = DEFAULT_BACKBONE,
        *,
        pretrained: bool = True,
        n_scalars: int | None = None,
        scalar_version: str | None = None,
        head_width: int = 256,
    ):
        super().__init__()
        import timm  # heavy; keep module import cheap for consumers of the loss only

        if scalar_version is not None:
            resolved_version = str(scalar_version)
            resolved_scalars = n_scalars_for_version(resolved_version) if n_scalars is None else int(n_scalars)
        else:
            resolved_scalars = N_SCALARS if n_scalars is None else int(n_scalars)
            resolved_version = SCALAR_VERSION_V1 if resolved_scalars == N_SCALARS_V1 else SCALAR_VERSION_V2

        self.backbone_name = backbone
        self.n_scalars = resolved_scalars
        self.scalar_version = resolved_version
        self.head_width = int(head_width)
        self.backbone = timm.create_model(backbone, pretrained=pretrained, in_chans=4, num_classes=0)
        self.head = nn.Sequential(
            nn.Linear(self.backbone.num_features + resolved_scalars, head_width),
            nn.GELU(),
            nn.Linear(head_width, 4),
        )
        final: nn.Linear = self.head[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def forward(self, image: torch.Tensor, scalars: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(image)
        out = self.head(torch.cat([features, scalars], dim=1))
        return {
            "delta": out[:, :2],
            "log_sigma": out[:, 2:].clamp(*LOG_SIGMA_BOUNDS),
        }


def xy_loss(
    prediction: dict[str, torch.Tensor],
    target: torch.Tensor,
    *,
    huber_warmup: bool = False,
    huber_beta: float = 0.3,
) -> torch.Tensor:
    """Per-axis Gaussian NLL (or Huber during warmup), mean over batch and axes."""
    delta, log_sigma = prediction["delta"], prediction["log_sigma"]
    if huber_warmup:
        return F.smooth_l1_loss(delta, target, beta=huber_beta)
    error = target - delta
    return (0.5 * (error * torch.exp(-log_sigma)) ** 2 + log_sigma).mean()


def save_checkpoint(path, model: XyPointNet, extra: dict | None = None) -> None:
    torch.save(
        {
            "backbone": model.backbone_name,
            "n_scalars": int(getattr(model, "n_scalars", N_SCALARS)),
            "scalar_version": str(getattr(model, "scalar_version", SCALAR_VERSION_V1)),
            "head_width": int(getattr(model, "head_width", 256)),
            "state_dict": model.state_dict(),
            "extra": extra or {},
        },
        path,
    )


def load_checkpoint(path, *, device: str = "cpu") -> tuple[XyPointNet, dict]:
    from deephockeyvision.model_io import load_checkpoint
    payload = load_checkpoint(path, map_location=device)
    n_scalars = int(payload.get("n_scalars", N_SCALARS))
    scalar_version = payload.get("scalar_version")
    head_width = int(payload.get("head_width", 256))
    model = XyPointNet(
        payload["backbone"],
        pretrained=False,
        n_scalars=n_scalars,
        scalar_version=scalar_version,
        head_width=head_width,
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model, payload.get("extra", {})
