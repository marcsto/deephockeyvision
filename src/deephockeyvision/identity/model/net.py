"""IdentityNet: one crop -> number posterior, team, position, ReID embedding.

Design notes:

- **Number head is 100-way** (sweater 0..99; NHL uses 1..98) plus **factored
  digit heads** — tens ∈ {none, 1..9} and units ∈ {0..9} — sharing digit-shape
  evidence across numbers and per-team fonts. The heads are trained jointly;
  inference uses the 100-way posterior (the digit heads are auxiliary).
- **No "unreadable" class**: the net is trained on all identity-verified
  crops, most of which don't show the number. It learns to spread the
  posterior when illegible; downstream aggregation consumes *calibrated*
  posteriors, and eval measures accuracy on the self-declared-confident
  subset (see plan §5 hallucination note).
- **ReID embedding** (256-d, L2-normed) trained with an ArcFace classifier
  over playerIds. The margin head is training-only; runtime uses the
  embedding for tracklet stitching and the per-game gallery.
- Team head is 5-way: home / away / ref / other(not-on-ice) / camera. home/away
  come from the player matcher; ref/other/camera are human-labelled non-player crops
  that replace the legacy player-type classifier's vetoes. Non-player
  crops carry sweater = -1 and train only the team head.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_NUMBER_CLASSES = 100
NUM_TENS_CLASSES = 10  # 0 = "no tens digit" (single-digit sweater), 1..9
NUM_UNITS_CLASSES = 10
# v3: home / away / ref / other(not-on-ice) / camera. Earlier checkpoints were
# 2- or 4-class; infer.load() reads the count from the checkpoint config.
NUM_TEAM_CLASSES = 5
TEAM_CLASS_NAMES = ("home", "away", "ref", "other", "camera")
NUM_POSITION_CLASSES = 3  # G / D / F
POSITION_IGNORE_INDEX = 255
SWEATER_IGNORE_INDEX = -1  # ref/other crops carry no sweater


@dataclass
class IdentityNetConfig:
    arch: str = "convnext_tiny"
    embedding_dim: int = 256
    pretrained: bool = True
    num_players: int = 0  # ArcFace classes; 0 disables the ArcFace branch
    num_team_classes: int = NUM_TEAM_CLASSES


def sweater_to_digit_classes(sweater: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sweater number -> (tens class, units class). Tens class 0 = none."""
    tens = torch.where(sweater >= 10, sweater // 10, torch.zeros_like(sweater))
    units = sweater % 10
    return tens, units


class ArcMarginProduct(nn.Module):
    """ArcFace margin head (training only). cos(theta + m) scaled by s."""

    def __init__(self, in_features: int, out_features: int, s: float = 30.0, m: float = 0.3):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.s = s
        self.m = m

    def forward(self, embedding: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        cosine = F.linear(F.normalize(embedding), F.normalize(self.weight)).clamp(-1 + 1e-7, 1 - 1e-7)
        theta = torch.acos(cosine)
        target_mask = F.one_hot(target, num_classes=self.weight.shape[0]).bool()
        theta_margin = torch.where(target_mask, theta + self.m, theta)
        # Keep cos monotone past pi (standard easy-margin alternative).
        logits = torch.where(theta_margin <= math.pi, torch.cos(theta_margin), torch.cos(theta))
        return logits * self.s


class IdentityNet(nn.Module):
    def __init__(self, cfg: IdentityNetConfig | None = None):
        super().__init__()
        import timm

        self.cfg = cfg or IdentityNetConfig()
        self.backbone = timm.create_model(
            self.cfg.arch, pretrained=self.cfg.pretrained, num_classes=0, global_pool="avg"
        )
        feat_dim = self.backbone.num_features
        self.embedding = nn.Sequential(
            nn.Linear(feat_dim, self.cfg.embedding_dim),
            nn.BatchNorm1d(self.cfg.embedding_dim),
        )
        self.head_number = nn.Linear(feat_dim, NUM_NUMBER_CLASSES)
        self.head_tens = nn.Linear(feat_dim, NUM_TENS_CLASSES)
        self.head_units = nn.Linear(feat_dim, NUM_UNITS_CLASSES)
        self.head_team = nn.Linear(feat_dim, self.cfg.num_team_classes)
        self.head_position = nn.Linear(feat_dim, NUM_POSITION_CLASSES)
        self.arcface = (
            ArcMarginProduct(self.cfg.embedding_dim, self.cfg.num_players) if self.cfg.num_players else None
        )

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(images)
        return {
            "features": features,
            "embedding": self.embedding(features),
            "number": self.head_number(features),
            "tens": self.head_tens(features),
            "units": self.head_units(features),
            "team": self.head_team(features),
            "position": self.head_position(features),
        }


@dataclass
class LossWeights:
    number: float = 1.0
    digits: float = 0.3
    team: float = 0.5
    position: float = 0.25
    arcface: float = 0.5


def identity_losses(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    net: IdentityNet,
    weights: LossWeights = LossWeights(),
) -> tuple[torch.Tensor, dict[str, float]]:
    """Ref/other crops (sweater == -1, player_index == -1) train ONLY the
    team head; number/digit/ArcFace losses mask them out."""
    sweater = batch["sweater"]
    has_number = sweater >= 0
    zero = outputs["number"].sum() * 0.0  # keeps graph + dtype when masked empty
    if has_number.any():
        loss_number = F.cross_entropy(
            outputs["number"][has_number], sweater[has_number], label_smoothing=0.1
        )
        tens, units = sweater_to_digit_classes(sweater[has_number])
        loss_digits = F.cross_entropy(outputs["tens"][has_number], tens) + F.cross_entropy(
            outputs["units"][has_number], units
        )
    else:
        loss_number = zero
        loss_digits = zero
    loss_team = F.cross_entropy(outputs["team"], batch["team"])
    # Manual masking instead of ignore_index: an all-ignored batch (e.g. all
    # ref/other crops) makes ignore_index cross-entropy return NaN.
    has_position = batch["position"] != POSITION_IGNORE_INDEX
    if has_position.any():
        loss_position = F.cross_entropy(outputs["position"][has_position], batch["position"][has_position])
    else:
        loss_position = zero
    total = (
        weights.number * loss_number
        + weights.digits * loss_digits
        + weights.team * loss_team
        + weights.position * loss_position
    )
    parts = {
        "number": float(loss_number.detach()),
        "digits": float(loss_digits.detach()),
        "team": float(loss_team.detach()),
        "position": float(loss_position.detach()),
    }
    if net.arcface is not None and "player_index" in batch:
        player_index = batch["player_index"]
        has_player = player_index >= 0
        if has_player.any():
            logits = net.arcface(outputs["embedding"][has_player], player_index[has_player])
            loss_arc = F.cross_entropy(logits, player_index[has_player])
        else:
            loss_arc = zero
        total = total + weights.arcface * loss_arc
        parts["arcface"] = float(loss_arc.detach())
    return total, parts
