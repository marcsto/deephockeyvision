"""puck_net v1: shallow temporal-stack UNet.

Input: ``3 × n_frames`` channels (consecutive-frame stack — what separates a
moving 5 px puck from static tape and recovers blur streaks). Outputs at
half resolution: puck-centre heatmap logits, subpixel (du, dv) offsets, and
a frame-level visibility logit. Small on purpose — the §6 budget is
≥100 fps batched at 1280×736 on the 5090; capacity ablations go through
``width_mult``, not architecture changes.

Loss (:class:`PuckLoss`): penalty-reduced focal heatmap loss (CenterNet
form) under the dataset's don't-care weight mask, masked L1 on the offset
cell, and weighted BCE on visibility — the §1 anti-hallucination triple.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_block(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(inplace=True),
    )


@dataclass(frozen=True)
class PuckNetConfig:
    n_frames: int = 3
    width_mult: float = 1.0
    base_channels: int = 32
    temporal_offsets: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.n_frames < 1 or self.n_frames % 2 == 0:
            raise ValueError("n_frames must be a positive odd integer")
        if self.temporal_offsets is not None:
            if any(not isinstance(value, int) or isinstance(value, bool) for value in self.temporal_offsets):
                raise ValueError("temporal_offsets must contain integers")
            offsets = tuple(self.temporal_offsets)
            object.__setattr__(self, "temporal_offsets", offsets)
            if len(self.temporal_offsets) != self.n_frames:
                raise ValueError(
                    f"temporal_offsets has {len(self.temporal_offsets)} entries for "
                    f"n_frames={self.n_frames}"
                )
            if tuple(sorted(set(offsets))) != offsets or 0 not in offsets:
                raise ValueError("temporal_offsets must be unique, sorted, and contain 0")

    @property
    def resolved_temporal_offsets(self) -> tuple[int, ...]:
        if self.temporal_offsets is not None:
            return self.temporal_offsets
        half = self.n_frames // 2
        return tuple(range(-half, half + 1))[: self.n_frames]


def load_temporal_expanded_state(
    model: "PuckNet",
    source_state: dict[str, torch.Tensor],
    source_config: PuckNetConfig,
) -> None:
    """Strictly transplant a checkpoint while adding zero-impact frames.

    Every non-stem tensor must match exactly. Existing RGB channel groups are
    copied by their declared temporal offset; newly added offsets start at
    zero, so the expanded model is mathematically output-equivalent before
    its first update (convolution kernel selection may still change float
    roundoff at the last few bits).
    """

    target_state = model.state_dict()
    stem_key = "stem.0.weight"
    if set(source_state) != set(target_state):
        missing = sorted(set(target_state) - set(source_state))
        extra = sorted(set(source_state) - set(target_state))
        raise ValueError(f"checkpoint key mismatch: missing={missing[:3]} extra={extra[:3]}")
    if source_config.width_mult != model.cfg.width_mult or source_config.base_channels != model.cfg.base_channels:
        raise ValueError("temporal expansion requires identical width/base channel configuration")
    source_offsets = source_config.resolved_temporal_offsets
    target_offsets = model.cfg.resolved_temporal_offsets
    missing = [offset for offset in source_offsets if offset not in target_offsets]
    if missing:
        raise ValueError(f"target temporal offsets omit source offsets {missing}")
    for key, target in target_state.items():
        if key == stem_key:
            continue
        source = source_state.get(key)
        if source is None or source.shape != target.shape:
            raise ValueError(f"incompatible checkpoint tensor {key}")
        target_state[key] = source
    old_stem = source_state.get(stem_key)
    if old_stem is None:
        raise ValueError(f"checkpoint is missing {stem_key}")
    new_stem = torch.zeros_like(target_state[stem_key])
    if old_stem.shape[0] != new_stem.shape[0] or old_stem.shape[2:] != new_stem.shape[2:]:
        raise ValueError("incompatible stem convolution shape")
    if old_stem.shape[1] != 3 * len(source_offsets) or new_stem.shape[1] != 3 * len(target_offsets):
        raise ValueError("stem input channels do not match the declared temporal offsets")
    for source_index, offset in enumerate(source_offsets):
        target_index = target_offsets.index(offset)
        new_stem[:, 3 * target_index : 3 * (target_index + 1)] = old_stem[
            :, 3 * source_index : 3 * (source_index + 1)
        ]
    target_state[stem_key] = new_stem
    model.load_state_dict(target_state, strict=True)


class PuckNet(nn.Module):
    """UNet /2→/16 encoder with skips; heads at /2."""

    def __init__(self, cfg: PuckNetConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or PuckNetConfig()
        c = [max(8, int(round(self.cfg.base_channels * self.cfg.width_mult * m))) for m in (1, 2, 4, 8)]
        cin = 3 * self.cfg.n_frames

        self.stem = _conv_block(cin, c[0], stride=2)  # /2
        self.enc1 = _conv_block(c[0], c[1], stride=2)  # /4
        self.enc2 = _conv_block(c[1], c[2], stride=2)  # /8
        self.enc3 = _conv_block(c[2], c[3], stride=2)  # /16

        self.up2 = _conv_block(c[3] + c[2], c[2])
        self.up1 = _conv_block(c[2] + c[1], c[1])
        self.up0 = _conv_block(c[1] + c[0], c[0])

        self.heatmap_head = nn.Conv2d(c[0], 1, 1)
        self.offset_head = nn.Conv2d(c[0], 2, 1)
        self.visibility_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c[3], c[1]), nn.SiLU(inplace=True), nn.Linear(c[1], 1)
        )
        # focal-friendly init: rare-positive prior on the heatmap logits
        nn.init.constant_(self.heatmap_head.bias, -4.6)  # sigmoid ≈ 0.01

    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return the frozen local feature pyramid consumed by the context decoder.

        Keeping this path inside ``PuckNet`` ensures the context decoder sees
        the exact v8.2 activations that produced its candidate peaks; it never
        re-encodes RGB with a second visual backbone.
        """

        s0 = self.stem(x)  # /2
        s1 = self.enc1(s0)  # /4
        s2 = self.enc2(s1)  # /8
        s3 = self.enc3(s2)  # /16

        u2 = self.up2(torch.cat([F.interpolate(s3, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], 1))
        u1 = self.up1(torch.cat([F.interpolate(u2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], 1))
        u0 = self.up0(torch.cat([F.interpolate(u1, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0], 1))
        return {"fine": u0, "mid": u1, "coarse": u2, "semantic": s3}

    def heads_from_features(
        self, features: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Apply the unchanged v8.2 heads to a feature-pyramid result."""

        return {
            "heatmap": self.heatmap_head(features["fine"]),  # logits, /2
            "offset": self.offset_head(features["fine"]),  # /2
            "visibility": self.visibility_head(features["semantic"]).squeeze(-1),
        }

    def forward_with_features(
        self, x: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        features = self.forward_features(x)
        return self.heads_from_features(features), features

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        output, _ = self.forward_with_features(x)
        return output


class PuckLoss(nn.Module):
    """CenterNet-style focal + masked offset L1 + weighted visibility BCE.

    Optional carried-puck bag/MIL term (``w_bag > 0`` + ``bag_active`` in the
    batch; see :mod:`deephockeyvision.puck.bag_select`): a hinge that pushes the
    *best* in-disk heatmap response of a bag row up to a modest target
    probability. The hinge cap means an occluded/invisible-puck bag is never
    forced to full confidence, and the self-paced weight (a detached sigmoid
    of the bag's own response) discounts bags where the model finds nothing
    learnable — the ~60% invisible-bag noise floor measured on gold.
    """

    def __init__(self, alpha: float = 2.0, beta: float = 4.0,
                 w_heatmap: float = 1.0, w_offset: float = 1.0,
                 w_visibility: float = 0.5, negative_weight: float = 1.0,
                 w_bag: float = 0.0, bag_target_p: float = 0.35,
                 bag_lse_r: float = 4.0, bag_z0_p: float = 0.10,
                 bag_temp: float = 2.0, bag_w_min: float = 0.15) -> None:
        super().__init__()
        if negative_weight < 0:
            raise ValueError("negative_weight must be non-negative")
        if not 0.0 < bag_target_p < 1.0 or not 0.0 < bag_z0_p < 1.0:
            raise ValueError("bag probabilities must be in (0, 1)")
        self.alpha = alpha
        self.beta = beta
        self.w = (w_heatmap, w_offset, w_visibility)
        self.negative_weight = float(negative_weight)
        self.w_bag = float(w_bag)
        self.bag_lse_r = float(bag_lse_r)
        self.bag_temp = float(bag_temp)
        self.bag_w_min = float(bag_w_min)
        self.bag_z_star = float(math.log(bag_target_p / (1.0 - bag_target_p)))
        self.bag_z0 = float(math.log(bag_z0_p / (1.0 - bag_z0_p)))

    def _bag_loss(self, pred: dict, batch: dict) -> tuple["torch.Tensor", dict]:
        """Mean self-paced hinge over active bag rows (fp32 for AMP safety)."""
        active = batch["bag_active"].float()
        z = pred["heatmap"].squeeze(1).float()  # (B,H,W) logits
        b, h, w = z.shape
        params = batch["bag_params"].float()
        ys = torch.arange(h, device=z.device, dtype=torch.float32).view(1, h, 1)
        xs = torch.arange(w, device=z.device, dtype=torch.float32).view(1, 1, w)
        cx = params[:, 0].view(b, 1, 1)
        cy = params[:, 1].view(b, 1, 1)
        r = params[:, 2].view(b, 1, 1)
        mask = (((xs - cx) ** 2 + (ys - cy) ** 2) <= r ** 2).float() * active.view(b, 1, 1)
        n_cells = mask.sum(dim=(1, 2))
        act = active * (n_cells > 0).float()
        # Softmax-attention pooling over the disk: z_bag = sum(softmax(r*z) * z).
        # Unlike a mean-normalized LSE this has NO log(n_cells)/r offset — the
        # effective target on the best cell stays bag_target_p regardless of
        # disk size. Uniform maps pool to their own value; a single hot cell
        # pools to ~its value. Exponents are shifted by the masked max and
        # clamped so inactive rows (max = -inf) can never produce NaN.
        masked = torch.where(mask > 0, z, torch.full_like(z, torch.finfo(z.dtype).min))
        m = masked.amax(dim=(1, 2))
        expo = torch.clamp(self.bag_lse_r * (z - m.view(b, 1, 1)), min=-30.0, max=0.0)
        attn = torch.exp(expo) * mask
        attn = attn / attn.sum(dim=(1, 2), keepdim=True).clamp(min=1e-12)
        z_bag = (attn * z).sum(dim=(1, 2))
        hinge = torch.relu(self.bag_z_star - z_bag)
        paced = self.bag_w_min + (1.0 - self.bag_w_min) * torch.sigmoid(
            (z_bag.detach() - self.bag_z0) / self.bag_temp
        )
        # Frozen per-row visibility gate (bags_v003): a stop-gradient prior on
        # "this bag's crop contains a visible puck", floored so no wanted miss
        # is silenced entirely. Composes with pacing — the two are independent
        # signals (frozen appearance prior x current-model progress).
        gate = batch.get("bag_gate")
        if gate is not None:
            paced = paced * gate.float().clamp(min=0.02, max=1.0)
        # Normalize over the FULL batch, not active bags: a bag's pressure then
        # scales with the sampler draw share (like every other per-sample term
        # here), instead of every batch carrying ~one full-weight bag (codex
        # round-1 finding 1: mean-over-active made lambda a per-step constant).
        loss = (paced * hinge * act).sum() / float(b)
        # Diagnostics are SUMS, not means: the train loop averages every logged
        # key over all batches (bag-free ones included), which biases a
        # conditional mean toward zero (codex round-2 finding 4). Sums stay
        # exact under that averaging — divide any two to recover a true
        # bag-level mean: z_mean = bag_z_sum / bag_n, hit rate = bag_hit_sum /
        # bag_n, paced mean = bag_paced_sum / bag_n.
        stats = {
            "bag_n": act.sum().detach(),
            "bag_hit_sum": ((z_bag >= self.bag_z_star).float() * act).sum().detach(),
            "bag_paced_sum": (paced * act).sum().detach(),
            "bag_z_sum": (z_bag * act).sum().detach(),
        }
        return loss, stats

    def forward(self, pred: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        eps = 1e-6
        p = torch.sigmoid(pred["heatmap"]).squeeze(1).clamp(eps, 1 - eps)  # (B,H,W)
        gt = batch["heatmap"]
        weight = batch["weight"]

        # CenterNet contract: a positive is a cell whose target is exactly 1.
        # The dataset must therefore centre each positive Gaussian ON a cell
        # (PuckDatasetConfig.positive_center="cell"). Until 2026-11-13 it
        # centred on the fractional puck position, so the sampled peak was
        # < 1 and ~99.6% of positive draws had no positive term here at all.
        # `pos_cell_frac` below is logged every epoch to make that visible.
        pos = (gt >= 1.0 - 1e-4).float()
        pos_term = -pos * ((1 - p) ** self.alpha) * torch.log(p)
        neg_term = -(1 - pos) * ((1 - gt) ** self.beta) * (p**self.alpha) * torch.log(1 - p)
        n_pos = pos.sum(dim=(1, 2)).clamp(min=1.0)
        heat = (
            ((pos_term + self.negative_weight * neg_term) * weight).sum(dim=(1, 2))
            / n_pos
        ).mean()

        ow = batch["offset_weight"].unsqueeze(1)  # (B,1,H,W)
        off = (F.l1_loss(pred["offset"], batch["offset"], reduction="none") * ow).sum() / ow.sum().clamp(min=1.0)

        vw = batch["visibility_weight"]
        vis_raw = F.binary_cross_entropy_with_logits(pred["visibility"], batch["visibility"], reduction="none")
        vis = (vis_raw * vw).sum() / vw.sum().clamp(min=1.0)

        total = self.w[0] * heat + self.w[1] * off + self.w[2] * vis
        out = {"loss": total, "heatmap": heat.detach(), "offset": off.detach(), "visibility": vis.detach()}
        # Share of samples in the batch carrying at least one focal-positive
        # cell. Should track the sampler's positive share (~0.4-0.5 on the
        # canonical recipe); near zero means the targets are off-cell again.
        out["pos_cell_frac"] = (pos.sum(dim=(1, 2)) > 0).float().mean().detach()
        if self.w_bag > 0 and "bag_active" in batch and bool(batch["bag_active"].any()):
            bag, stats = self._bag_loss(pred, batch)
            out["loss"] = total + self.w_bag * bag
            out["bag"] = bag.detach()
            out.update(stats)
        return out


@torch.no_grad()
def peak_tensors(
    heatmap_logits: torch.Tensor,
    offset: torch.Tensor,
    *,
    k: int = 5,
    min_separation: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """GPU half of :func:`decode_peaks`: (scores, flat_idx, offsets_at_peak, width).

    Split out so a caller can enqueue this immediately after the forward pass
    and read the results back on its own CUDA event. Coordinate
    arithmetic deliberately stays on the CPU side in float64, matching what
    the original single-shot implementation produced bit for bit.
    """
    p = torch.sigmoid(heatmap_logits).squeeze(1)
    pooled = F.max_pool2d(p.unsqueeze(1), kernel_size=2 * min_separation + 1, stride=1,
                          padding=min_separation).squeeze(1)
    keep = (p == pooled).float() * p
    b, _h, w = keep.shape
    flat = keep.view(b, -1)
    scores, idx = flat.topk(min(k, flat.shape[1]), dim=1)
    duv = torch.stack([offset[:, 0].reshape(b, -1).gather(1, idx),
                       offset[:, 1].reshape(b, -1).gather(1, idx)], dim=-1)  # (B,k,2)
    return scores, idx, duv, w


def peaks_from_tensors(scores, idx, duv, width: int, *, stride: int = 2) -> list[list[dict]]:
    """CPU half of :func:`decode_peaks`; inputs must already be host tensors."""
    out: list[list[dict]] = []
    for s_row, i_row, d_row in zip(scores.tolist(), idx.tolist(), duv.tolist()):
        rows = []
        for s, i, (du, dv) in zip(s_row, i_row, d_row):
            if s <= 0:
                continue
            cy, cx = divmod(i, width)
            rows.append({"u": (cx + du) * stride, "v": (cy + dv) * stride, "score": float(s)})
        out.append(rows)
    return out


@torch.no_grad()
def decode_peaks(
    heatmap_logits: torch.Tensor,
    offset: torch.Tensor,
    *,
    k: int = 5,
    min_separation: int = 4,
    stride: int = 2,
) -> list[list[dict]]:
    """Top-K peaks with min-separation NMS → full-res (u, v, score) per image.

    The §6 export contract: top-K, not argmax — the tracker chooses.
    """
    scores, idx, duv, w = peak_tensors(heatmap_logits, offset, k=k, min_separation=min_separation)
    return peaks_from_tensors(scores.cpu(), idx.cpu(), duv.cpu(), w, stride=stride)
