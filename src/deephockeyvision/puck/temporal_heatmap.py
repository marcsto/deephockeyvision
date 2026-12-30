"""Correction-only spatial temporal adapter around frozen puck_net v11d.

The immutable production branch still consumes the exact ``[-1, 0, +1]``
RGB stack and supplies every production output.  Each of seven scene frames
is also repeated into v11d's three input slots and encoded to its frozen /8
spatial feature map.  Shared projections, explicit time embeddings, and a
large-receptive-field spatial head may add only a bounded heatmap residual.
Offsets and visibility are never changed.

The residual projection is initialized to zero, making a freshly constructed
adapter tensor-exactly the embedded base.  ``repeat_center`` is the matched
causal control: it replaces only distant frames with the centre frame while
retaining the real local ``[-1, 0, +1]`` evidence and identical capacity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from deephockeyvision.puck.model import PuckNet, PuckNetConfig


TEMPORAL_HEATMAP_ARCHITECTURE = "puck_temporal_heatmap_v001"
LOCAL_OFFSETS = (-1, 0, 1)


@dataclass(frozen=True)
class PuckTemporalHeatmapConfig:
    n_frames: int = 7
    temporal_offsets: tuple[int, ...] = (-30, -15, -1, 0, 1, 15, 30)
    base_width_mult: float = 1.0
    base_channels: int = 32
    context_mode: str = "ordered"
    projection_channels: int = 16
    fusion_channels: int = 48
    max_delta_logit: float = 0.75
    architecture: str = TEMPORAL_HEATMAP_ARCHITECTURE

    def __post_init__(self) -> None:
        offsets = tuple(self.temporal_offsets)
        object.__setattr__(self, "temporal_offsets", offsets)
        if self.architecture != TEMPORAL_HEATMAP_ARCHITECTURE:
            raise ValueError(
                f"unsupported temporal heatmap architecture {self.architecture!r}"
            )
        if self.n_frames < 7 or self.n_frames % 2 == 0:
            raise ValueError("temporal heatmap n_frames must be an odd integer >= 7")
        if len(offsets) != self.n_frames:
            raise ValueError(
                f"temporal_offsets has {len(offsets)} entries for "
                f"n_frames={self.n_frames}"
            )
        if any(not isinstance(value, int) or isinstance(value, bool) for value in offsets):
            raise ValueError("temporal_offsets must contain integers")
        if tuple(sorted(set(offsets))) != offsets:
            raise ValueError("temporal_offsets must be unique and sorted")
        if any(offset not in offsets for offset in LOCAL_OFFSETS):
            raise ValueError(
                "temporal_offsets must contain the local production offsets "
                f"{LOCAL_OFFSETS}"
            )
        if self.context_mode not in ("ordered", "repeat_center"):
            raise ValueError("context_mode must be 'ordered' or 'repeat_center'")
        if self.projection_channels < 4 or self.projection_channels % 4:
            raise ValueError(
                "projection_channels must be at least 4 and divisible by 4"
            )
        if self.fusion_channels < 8 or self.fusion_channels % 4:
            raise ValueError("fusion_channels must be at least 8 and divisible by 4")
        if self.max_delta_logit <= 0:
            raise ValueError("max_delta_logit must be positive")

    @property
    def resolved_temporal_offsets(self) -> tuple[int, ...]:
        return self.temporal_offsets

    @property
    def base_config(self) -> PuckNetConfig:
        return PuckNetConfig(
            n_frames=3,
            width_mult=self.base_width_mult,
            base_channels=self.base_channels,
            temporal_offsets=LOCAL_OFFSETS,
        )


class _DilatedDepthwiseResidual(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                7,
                padding=3 * dilation,
                dilation=dilation,
                groups=channels,
                bias=False,
            ),
            nn.GroupNorm(4, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, 2 * channels, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(2 * channels, channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class PuckTemporalHeatmapNet(nn.Module):
    """Frozen v11d plus a wide-context spatial heatmap correction head."""

    def __init__(self, cfg: PuckTemporalHeatmapConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.base = PuckNet(cfg.base_config)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.base.eval()

        widths = [
            max(
                8,
                int(round(cfg.base_channels * cfg.base_width_mult * multiplier)),
            )
            for multiplier in (1, 2, 4, 8)
        ]
        self.context_projection = nn.Conv2d(
            widths[2], cfg.projection_channels, 1, bias=False
        )
        self.time_embedding = nn.Parameter(
            torch.empty(1, cfg.n_frames * cfg.projection_channels, 1, 1)
        )
        nn.init.normal_(self.time_embedding, std=0.02)
        self.fuse = nn.Sequential(
            nn.Conv2d(
                cfg.n_frames * cfg.projection_channels + 1,
                cfg.fusion_channels,
                1,
                bias=False,
            ),
            nn.GroupNorm(4, cfg.fusion_channels),
            nn.SiLU(inplace=True),
        )
        # At /8, these dilation-1/2/4 7x7 blocks see roughly 350 full-image
        # pixels: enough to follow a puck across the one-second context span.
        self.spatial_context = nn.Sequential(
            _DilatedDepthwiseResidual(cfg.fusion_channels, 1),
            _DilatedDepthwiseResidual(cfg.fusion_channels, 2),
            _DilatedDepthwiseResidual(cfg.fusion_channels, 4),
        )
        refine_channels = cfg.projection_channels
        self.refiner = nn.Sequential(
            nn.Conv2d(
                cfg.fusion_channels + widths[0] + 1,
                refine_channels,
                3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(4, refine_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(refine_channels, refine_channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, refine_channels),
            nn.SiLU(inplace=True),
        )
        self.residual = nn.Conv2d(refine_channels, 1, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

        self._local_groups = tuple(
            cfg.temporal_offsets.index(offset) for offset in LOCAL_OFFSETS
        )
        self._center_group = cfg.temporal_offsets.index(0)

    def train(self, mode: bool = True):
        super().train(mode)
        # Frozen includes state: production BatchNorm statistics cannot move.
        self.base.eval()
        return self

    @staticmethod
    def _select_groups(x: torch.Tensor, groups: tuple[int, ...]) -> torch.Tensor:
        return torch.cat(
            [x[:, 3 * index : 3 * (index + 1)] for index in groups],
            dim=1,
        )

    def load_base_state(self, state: dict[str, torch.Tensor]) -> None:
        self.base.load_state_dict(state, strict=True)
        self.base.eval()

    def trainable_parameters(self):
        return (parameter for parameter in self.parameters() if parameter.requires_grad)

    def _route_context_stacks(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``B*T,9,H,W`` stacks fed to the frozen context encoder."""

        batch_size, _channels, height, width = x.shape
        frames = x.reshape(batch_size, self.cfg.n_frames, 3, height, width)
        if self.cfg.context_mode == "repeat_center":
            # Keep the true adjacent triplet: only the four distant slots are
            # removed in the matched context-content control.
            routed = [
                frames[:, index]
                if offset in LOCAL_OFFSETS
                else frames[:, self._center_group]
                for index, offset in enumerate(self.cfg.temporal_offsets)
            ]
            frames = torch.stack(routed, dim=1)
        stacks = frames.repeat(1, 1, 3, 1, 1)
        return stacks.reshape(
            batch_size * self.cfg.n_frames, 9, height, width
        ).contiguous(memory_format=torch.channels_last)

    def _encode_context_s2(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.base.stem(x)
        s1 = self.base.enc1(s0)
        return self.base.enc2(s1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 4 or x.shape[1] != 3 * self.cfg.n_frames:
            raise ValueError(
                f"expected NCHW input with {3 * self.cfg.n_frames} channels, "
                f"got {tuple(x.shape)}"
            )
        # Preserve the caller's layout.  Forcing a layout conversion here can
        # change convolution accumulation order by a few ulps, violating the
        # tensor-exact embedded-base contract even with a zero residual.
        local = self._select_groups(x, self._local_groups)
        context_stacks = self._route_context_stacks(x)
        with torch.no_grad():
            base_output, base_features = self.base.forward_with_features(local)
            context_s2 = self._encode_context_s2(context_stacks)

        batch_size = x.shape[0]
        projected = self.context_projection(context_s2)
        projected = projected.reshape(
            batch_size,
            self.cfg.n_frames,
            self.cfg.projection_channels,
            projected.shape[-2],
            projected.shape[-1],
        )
        projected = projected.flatten(1, 2)
        projected = projected + self.time_embedding
        base_coarse = F.interpolate(
            torch.sigmoid(base_output["heatmap"]),
            size=projected.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        context = self.spatial_context(
            self.fuse(torch.cat([projected, base_coarse], dim=1))
        )
        context = F.interpolate(
            context,
            size=base_features["fine"].shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        fine = self.refiner(
            torch.cat(
                [
                    context,
                    base_features["fine"],
                    torch.sigmoid(base_output["heatmap"]),
                ],
                dim=1,
            )
        )
        raw_delta = self.residual(fine)
        delta = self.cfg.max_delta_logit * torch.tanh(
            raw_delta / self.cfg.max_delta_logit
        )
        return {
            "heatmap": base_output["heatmap"] + delta,
            "offset": base_output["offset"],
            "visibility": base_output["visibility"],
            "_base_heatmap": base_output["heatmap"],
            "_heatmap_delta": delta,
        }


def _kind_mask(
    kinds: Sequence[str], names: set[str], device: torch.device
) -> torch.Tensor:
    return torch.tensor([kind in names for kind in kinds], device=device, dtype=torch.bool)


def _local_topk(
    logits: torch.Tensor,
    safe: torch.Tensor,
    *,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    pooled = F.max_pool2d(logits.unsqueeze(1), 9, stride=1, padding=4).squeeze(1)
    floor = torch.full_like(logits, -20.0)
    candidates = torch.where(safe & (logits >= pooled), logits, floor)
    return candidates.flatten(1).topk(min(k, candidates[0].numel()), dim=1)


def temporal_heatmap_correction_loss(
    output: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    kinds: Sequence[str],
    *,
    k: int = 5,
    score_threshold: float = 0.1,
    hit_radius_cells: float = 4.0,
    localization_margin_logit: float = 0.5,
    recovery_weight: float = 1.0,
    negative_weight: float = 0.25,
    peak_preservation_weight: float = 0.05,
    delta_budget_weight: float = 0.01,
) -> dict[str, torch.Tensor]:
    """Train only corrections the frozen base demonstrably needs.

    Base-hit positives and uncertain/dont-care rows receive preservation only.
    Base-miss positives receive confidence and localization hinges at truth;
    certified negatives receive a top-five peak-threshold penalty.  A symmetric
    Huber penalty over the union of base/output peaks plus a top-64 residual
    budget limits collateral changes without imposing dense focal gradients.
    """

    if k < 1:
        raise ValueError("correction loss k must be positive")
    if not 0.0 < score_threshold < 1.0:
        raise ValueError("score_threshold must be in (0, 1)")
    logits = output["heatmap"].squeeze(1).float()
    base = output["_base_heatmap"].squeeze(1).detach().float()
    delta = output["_heatmap_delta"].squeeze(1).float()
    target = batch["heatmap"].float()
    weight = batch["weight"].float()
    if logits.shape != base.shape or logits.shape != target.shape or logits.shape != weight.shape:
        raise ValueError("heatmap, base heatmap, target, and weight shapes must match")
    if len(kinds) != logits.shape[0]:
        raise ValueError("kinds length must match batch size")

    device = logits.device
    positive = _kind_mask(kinds, {"positive"}, device)
    certified_negative = _kind_mask(kinds, {"negative", "background"}, device)
    dontcare = _kind_mask(kinds, {"dontcare"}, device)
    safe = weight > 0
    # Preservation intentionally covers uncertain disks too: these rows have
    # no authority to teach a change anywhere, including inside their mask.
    peak_safe = torch.where(dontcare[:, None, None], torch.ones_like(safe), safe)
    base_values, base_indices = _local_topk(base, peak_safe, k=k)
    output_values, output_indices = _local_topk(logits, peak_safe, k=k)

    height, width = logits.shape[-2:]
    target_indices = target.flatten(1).argmax(dim=1)
    target_y = target_indices // width
    target_x = target_indices % width
    peak_y = base_indices // width
    peak_x = base_indices % width
    threshold_logit = math.log(score_threshold / (1.0 - score_threshold))
    base_hit = (
        (base_values >= threshold_logit)
        & (
            (peak_x - target_x[:, None]).float().square()
            + (peak_y - target_y[:, None]).float().square()
            <= hit_radius_cells**2
        )
    ).any(dim=1) & positive
    base_miss = positive & ~base_hit

    ys = torch.arange(height, device=device).view(1, height, 1)
    xs = torch.arange(width, device=device).view(1, 1, width)
    target_disk = (
        (xs - target_x[:, None, None]).float().square()
        + (ys - target_y[:, None, None]).float().square()
        <= hit_radius_cells**2
    ) & base_miss[:, None, None]
    target_logits = torch.where(
        target_disk, logits, torch.full_like(logits, -20.0)
    ).amax(dim=(1, 2))
    wrong_logits = torch.where(
        safe & ~target_disk, logits, torch.full_like(logits, -20.0)
    ).amax(dim=(1, 2))
    confidence_hinge = F.relu(threshold_logit - target_logits)
    localization_hinge = F.relu(
        wrong_logits + localization_margin_logit - target_logits
    )
    miss_count = base_miss.float().sum().clamp_min(1.0)
    recovery = (
        (confidence_hinge + localization_hinge) * base_miss.float()
    ).sum() / miss_count

    negative_peaks = F.relu(output_values - threshold_logit).square().mean(dim=1)
    negative_count = certified_negative.float().sum().clamp_min(1.0)
    negative = (
        negative_peaks * certified_negative.float()
    ).sum() / negative_count

    # Symmetric preservation is evaluated at the union of the base and new
    # top-K positions.  Recovery disks are excluded, since changing those is
    # the only authority a missed positive supplies.
    preserve_safe = peak_safe & ~target_disk
    union_indices = torch.cat([base_indices, output_indices], dim=1)
    union_delta = delta.flatten(1).gather(1, union_indices)
    union_valid = preserve_safe.flatten(1).gather(1, union_indices).float()
    peak_huber = F.smooth_l1_loss(
        union_delta,
        torch.zeros_like(union_delta),
        beta=0.25,
        reduction="none",
    )
    preservation = (peak_huber * union_valid).sum() / union_valid.sum().clamp_min(1.0)

    budget_k = min(64, delta[0].numel())
    delta_budget = delta.abs().flatten(1).topk(budget_k, dim=1).values.mean()
    loss = (
        recovery_weight * recovery
        + negative_weight * negative
        + peak_preservation_weight * preservation
        + delta_budget_weight * delta_budget
    )
    return {
        "loss": loss,
        "correction_recovery": recovery.detach(),
        "correction_negative": negative.detach(),
        "correction_peak_preservation": preservation.detach(),
        "correction_delta_budget": delta_budget.detach(),
        "correction_base_hit_n": base_hit.float().sum().detach(),
        "correction_base_miss_n": base_miss.float().sum().detach(),
        "correction_negative_n": certified_negative.float().sum().detach(),
    }


def load_temporal_heatmap_checkpoint(
    payload: dict,
) -> tuple[PuckTemporalHeatmapNet, PuckTemporalHeatmapConfig]:
    if payload.get("architecture") != TEMPORAL_HEATMAP_ARCHITECTURE:
        raise ValueError("not a temporal heatmap checkpoint")
    cfg = PuckTemporalHeatmapConfig(**payload["config"])
    net = PuckTemporalHeatmapNet(cfg)
    net.load_state_dict(payload["model"], strict=True)
    return net, cfg
