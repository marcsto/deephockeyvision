"""Frozen-v11d local detector plus a zero-impact temporal residual branch.

The sparse raw-stack pilot showed that distant frames learn only a weak input
stem correction and that ordinary fine-tuning drifts the otherwise strong
production detector.  This model keeps the local ``[-1, 0, +1]`` PuckNet
fully frozen and in eval mode. Selected scene frames are repeated into a
three-frame stack and encoded by that same frozen, pretrained encoder. A
small transformer fuses pooled semantic tokens over time, then a
zero-initialized FiLM projection modulates the frozen production fine feature
map for the heatmap only. Production offsets and visibility stay untouched.

Every final residual projection is initialized to zero.  Therefore a newly
constructed model is exactly the embedded base PuckNet for every input, while
gradients can train the context branch without changing a production weight.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from deephockeyvision.puck.model import PuckNet, PuckNetConfig


TEMPORAL_RESIDUAL_ARCHITECTURE = "puck_temporal_residual_v001"
LOCAL_OFFSETS = (-1, 0, 1)


def nontarget_peak_guard(
    output: dict[str, torch.Tensor],
    target: torch.Tensor,
    weight: torch.Tensor,
    *,
    k: int = 5,
    score_threshold: float = 0.1,
    candidate_floor_score: float = 0.02,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Penalize only newly raised non-target detector peaks.

    Dense L2 preservation is a poor proxy for the detector contract: one
    local maximum crossing the inference threshold changes FP/candidate
    behavior, but is diluted by tens of thousands of quiet heatmap cells.
    Compare the sorted top-K non-target local maxima against the frozen base
    instead. Suppression remains free, as do changes inside supervised target
    or dont-care regions.
    """

    if k < 1:
        raise ValueError("nontarget peak guard k must be positive")
    if not 0.0 < score_threshold < 1.0:
        raise ValueError("nontarget peak guard score_threshold must be in (0, 1)")
    if not 0.0 < candidate_floor_score < score_threshold:
        raise ValueError(
            "nontarget peak guard candidate_floor_score must be in "
            "(0, score_threshold)"
        )
    logits = output["heatmap"].squeeze(1).float()
    base = output["_base_heatmap"].squeeze(1).detach().float()
    if target.shape != logits.shape or weight.shape != logits.shape:
        raise ValueError("target and weight must match the squeezed heatmap shape")
    safe = (weight > 0) & (target < 0.01)
    floor_logit = math.log(candidate_floor_score / (1.0 - candidate_floor_score))

    def peaks(value: torch.Tensor) -> torch.Tensor:
        pooled = F.max_pool2d(
            value.unsqueeze(1), kernel_size=9, stride=1, padding=4
        ).squeeze(1)
        local = safe & (value >= pooled)
        flat = torch.where(
            local,
            value.clamp_min(floor_logit),
            torch.full_like(value, floor_logit),
        ).flatten(1)
        return flat.topk(min(k, flat.shape[1]), dim=1).values

    output_top = peaks(logits)
    base_top = peaks(base)
    increase = torch.relu(output_top - base_top)
    guard = increase.square().mean()
    threshold_logit = float(torch.logit(torch.tensor(score_threshold)))
    new_crossings = (
        (output_top >= threshold_logit) & (base_top < threshold_logit)
    ).float().sum(dim=1).mean()
    stats = {
        "temporal_nontarget_peak_guard": guard.detach(),
        "temporal_new_peak_crossings": new_crossings.detach(),
        "temporal_nontarget_peak_increase": increase.mean().detach(),
    }
    return guard, stats


@dataclass(frozen=True)
class PuckTemporalResidualConfig:
    n_frames: int = 5
    temporal_offsets: tuple[int, ...] = (-30, -1, 0, 1, 30)
    base_width_mult: float = 1.0
    base_channels: int = 32
    context_mode: str = "ordered"
    token_dim: int = 96
    pool_size: int = 6
    transformer_layers: int = 2
    max_delta_logit: float = 1.0
    architecture: str = TEMPORAL_RESIDUAL_ARCHITECTURE

    def __post_init__(self) -> None:
        offsets = tuple(self.temporal_offsets)
        object.__setattr__(self, "temporal_offsets", offsets)
        if self.architecture != TEMPORAL_RESIDUAL_ARCHITECTURE:
            raise ValueError(f"unsupported temporal residual architecture {self.architecture!r}")
        if self.n_frames < 5 or self.n_frames % 2 == 0:
            raise ValueError("temporal residual n_frames must be an odd integer >= 5")
        if len(offsets) != self.n_frames:
            raise ValueError(
                f"temporal_offsets has {len(offsets)} entries for n_frames={self.n_frames}"
            )
        if any(not isinstance(value, int) or isinstance(value, bool) for value in offsets):
            raise ValueError("temporal_offsets must contain integers")
        if tuple(sorted(set(offsets))) != offsets:
            raise ValueError("temporal_offsets must be unique and sorted")
        if any(offset not in offsets for offset in LOCAL_OFFSETS):
            raise ValueError(f"temporal_offsets must contain the local production offsets {LOCAL_OFFSETS}")
        if self.context_mode not in ("ordered", "repeat_center"):
            raise ValueError("context_mode must be 'ordered' or 'repeat_center'")
        if self.token_dim < 8 or self.token_dim % 4:
            raise ValueError("token_dim must be at least 8 and divisible by 4")
        if self.pool_size < 2:
            raise ValueError("pool_size must be at least 2")
        if self.transformer_layers < 1:
            raise ValueError("transformer_layers must be positive")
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


class PuckTemporalResidualNet(nn.Module):
    """A production-preserving temporal residual around a frozen PuckNet."""

    def __init__(self, cfg: PuckTemporalResidualConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.base = PuckNet(cfg.base_config)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.base.eval()

        # Context includes the centre frame plus every distant frame, but not
        # the adjacent -1/+1 frames already represented by the local branch.
        self._context_groups = tuple(
            index
            for index, offset in enumerate(cfg.temporal_offsets)
            if offset not in (-1, 1)
        )
        n_context = len(self._context_groups)
        channels = [
            max(8, int(round(cfg.base_channels * cfg.base_width_mult * multiplier)))
            for multiplier in (1, 2, 4, 8)
        ]
        self.context_projection = nn.Conv2d(channels[-1], cfg.token_dim, 1)
        self.time_embedding = nn.Parameter(torch.empty(1, n_context, 1, cfg.token_dim))
        self.position_embedding = nn.Parameter(
            torch.empty(1, 1, cfg.pool_size * cfg.pool_size, cfg.token_dim)
        )
        nn.init.normal_(self.time_embedding, std=0.02)
        nn.init.normal_(self.position_embedding, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.token_dim,
            nhead=4,
            dim_feedforward=2 * cfg.token_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.context_transformer = nn.TransformerEncoder(
            layer,
            num_layers=cfg.transformer_layers,
            enable_nested_tensor=False,
        )
        self.film_projection = nn.Conv2d(
            cfg.token_dim,
            2 * channels[0],
            1,
            bias=False,
        )
        nn.init.zeros_(self.film_projection.weight)

        self._local_groups = tuple(cfg.temporal_offsets.index(offset) for offset in LOCAL_OFFSETS)
        self._context_offsets = tuple(cfg.temporal_offsets[index] for index in self._context_groups)
        self._center_context_index = self._context_offsets.index(0)

    def train(self, mode: bool = True):
        super().train(mode)
        # The embedded detector is an immutable production function: its BN
        # statistics must never update while the residual branch trains.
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

    def _encode(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        s0 = self.base.stem(x)
        s1 = self.base.enc1(s0)
        s2 = self.base.enc2(s1)
        s3 = self.base.enc3(s2)
        return s0, s1, s2, s3

    def _decode(self, pyramid: tuple[torch.Tensor, ...]) -> dict[str, torch.Tensor]:
        s0, s1, s2, s3 = pyramid
        u2 = self.base.up2(torch.cat([
            F.interpolate(s3, size=s2.shape[-2:], mode="bilinear", align_corners=False),
            s2,
        ], dim=1))
        u1 = self.base.up1(torch.cat([
            F.interpolate(u2, size=s1.shape[-2:], mode="bilinear", align_corners=False),
            s1,
        ], dim=1))
        u0 = self.base.up0(torch.cat([
            F.interpolate(u1, size=s0.shape[-2:], mode="bilinear", align_corners=False),
            s0,
        ], dim=1))
        return {"fine": u0, "mid": u1, "coarse": u2, "semantic": s3}

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 4 or x.shape[1] != 3 * self.cfg.n_frames:
            raise ValueError(
                f"expected NCHW input with {3 * self.cfg.n_frames} channels, "
                f"got {tuple(x.shape)}"
            )
        local = self._select_groups(x, self._local_groups)
        with torch.no_grad():
            local_pyramid = self._encode(local)
            if self.cfg.context_mode == "repeat_center":
                center = self.cfg.temporal_offsets.index(0)
                context_rgb = [
                    x[:, 3 * center : 3 * (center + 1)]
                    for _index in self._context_groups
                ]
            else:
                context_rgb = [
                    x[:, 3 * index : 3 * (index + 1)]
                    for index in self._context_groups
                ]
            # Repeating one RGB frame into each of v11d's three temporal slots
            # reuses its learned spatial/static features without inventing a
            # randomly initialized visual encoder.
            repeated = torch.cat(
                [torch.cat([frame, frame, frame], dim=1) for frame in context_rgb],
                dim=0,
            )
            context_semantic = self._encode(repeated)[-1]
            local_features = self._decode(local_pyramid)
            base_output = self.base.heads_from_features(local_features)

        batch_size = x.shape[0]
        n_context = len(self._context_groups)
        pooled = F.adaptive_avg_pool2d(
            context_semantic,
            (self.cfg.pool_size, self.cfg.pool_size),
        )
        projected = self.context_projection(pooled)
        projected = projected.reshape(
            n_context,
            batch_size,
            self.cfg.token_dim,
            self.cfg.pool_size * self.cfg.pool_size,
        ).permute(1, 0, 3, 2)
        tokens = projected + self.time_embedding + self.position_embedding
        tokens = self.context_transformer(
            tokens.reshape(
                batch_size,
                n_context * self.cfg.pool_size * self.cfg.pool_size,
                self.cfg.token_dim,
            )
        )
        tokens = tokens.reshape(
            batch_size,
            n_context,
            self.cfg.pool_size * self.cfg.pool_size,
            self.cfg.token_dim,
        )[:, self._center_context_index]
        center_map = tokens.permute(0, 2, 1).reshape(
            batch_size,
            self.cfg.token_dim,
            self.cfg.pool_size,
            self.cfg.pool_size,
        )
        film = self.film_projection(center_map)
        film = F.interpolate(
            film,
            size=local_features["fine"].shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        scale, bias = film.chunk(2, dim=1)
        fine = local_features["fine"]
        modulated_fine = fine * (1.0 + scale) + bias
        raw_heatmap = self.base.heatmap_head(modulated_fine)
        raw_delta = raw_heatmap - base_output["heatmap"]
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


def load_temporal_residual_checkpoint(payload: dict) -> tuple[PuckTemporalResidualNet, PuckTemporalResidualConfig]:
    if payload.get("architecture") != TEMPORAL_RESIDUAL_ARCHITECTURE:
        raise ValueError("not a temporal residual checkpoint")
    cfg = PuckTemporalResidualConfig(**payload["config"])
    net = PuckTemporalResidualNet(cfg)
    net.load_state_dict(payload["model"], strict=True)
    return net, cfg
