"""The puck scene model's network and input encoding.

Moved verbatim from ``deephockeyvision.puck.occlusion_prior_train`` on 2026-11-23 so
the production occupancy and prior passes build the model without importing the
training script. The training script re-exports
these names, so training and inference keep sharing one builder.
"""

from __future__ import annotations

import numpy as np

GRID_W, GRID_H = 64, 36  # stride-8 over 512x288 (stride-16 fails the 24-in
# quantization oracle: p50 18.9 in / 63% <=24 in; stride-8 passes: p50 9.0 in /
# 95% <=24 in / 100% <=72 in — measured 2026-08-07 on the pilot store).
# These module constants describe the 512-wide default; the dataset derives
# its own grid from its render size (arm-1 runs 768x432 -> 96x54).
N_CELLS = GRID_W * GRID_H
OFF_FRAME_CLASS = N_CELLS
RINK_X_IN, RINK_Y_IN = 2400.0, 1020.0
CROWD_MARGIN = 0.12  # normalized rink units kept beyond the boards (~290 in on x)
PLAYER_ALLOWANCE_IN = 160.0  # keep-region upward extension above the boards.
# Converted via the GROUND-plane scale, but bodies are VERTICAL objects which
# the tilted camera foreshortens ~2x less than ground depth — hence ~2x a
# player's height (tuned 2026-08-09: 84 still clipped heads slightly).
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def cell_of(u: float, v: float, width: int, height: int,
            gw: int = GRID_W, gh: int = GRID_H) -> int:
    cx = min(gw - 1, max(0, int(u * gw / width)))
    cy = min(gh - 1, max(0, int(v * gh / height)))
    return cy * gw + cx


def cell_centre_uv(cell: int, width: int, height: int,
                   gw: int = GRID_W, gh: int = GRID_H) -> tuple[float, float]:
    cy, cx = divmod(int(cell), gw)
    return (cx + 0.5) * width / gw, (cy + 0.5) * height / gh


def compute_ice_coord_channels(h_i2r_row: np.ndarray, pix_h: np.ndarray,
                               width: int, height: int, grid_w: int,
                               grid_h: int) -> tuple[np.ndarray, np.ndarray]:
    """(2, H, W) normalized ice coords + (H, W) on-rink-ish mask.

    Crowd masking: pixels whose ice-plane unprojection lands beyond
    CROWD_MARGIN outside the rink are crowd/glass/scorebug (vertical
    surfaces smear outward under the ground homography); the margin keeps
    boards + kickplate + lower glass, kills upper crowd and overlays.

    Module-level so the production prior_inferred pass shares the EXACT
    training-input math (one canonical builder, no copies).
    """
    import cv2

    H = h_i2r_row.reshape(3, 3).astype(np.float32)
    if not np.abs(H).sum():
        return (np.zeros((2, height, width), np.float32),
                np.ones((height, width), np.float32))
    p = H @ pix_h
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = p[:2] / p[2:3]
    xy[0] = xy[0] / RINK_X_IN
    xy[1] = xy[1] / RINK_Y_IN
    raw = np.nan_to_num(xy.reshape(2, grid_h, grid_w), nan=10.0)
    keep = ((raw[0] > -CROWD_MARGIN) & (raw[0] < 1 + CROWD_MARGIN)
            & (raw[1] > -CROWD_MARGIN) & (raw[1] < 1 + CROWD_MARGIN))
    # Vertical objects near the boards (heads! — gaze is cue #1) rise above
    # the ice plane and unproject "outside the rink", so the pure ground
    # test shaved them off (caught 2026-08-09). Extend keep UPWARD
    # per column by a player-height allowance converted to cells via the
    # local homography scale (inches-per-cell from vertical neighbours).
    ice_y_in = raw[1] * RINK_Y_IN
    d_in = np.abs(np.diff(ice_y_in, axis=0))          # inches per cell, vertical
    d_in = np.clip(d_in, 1.0, None)
    allow = np.clip(np.ceil(PLAYER_ALLOWANCE_IN / d_in).astype(int), 0, grid_h)
    keep_d = keep.copy()
    for col in range(grid_w):
        kept = np.flatnonzero(keep[:, col])
        if len(kept):
            top = int(kept[0])
            a = int(allow[min(top, allow.shape[0] - 1), col])
            keep_d[max(0, top - a):top, col] = True
    keep = keep_d.astype(np.float32)
    coarse = np.clip(raw, -0.25, 1.25)
    coords = np.stack([
        cv2.resize(coarse[c], (width, height), interpolation=cv2.INTER_LINEAR)
        for c in (0, 1)
    ])
    mask = cv2.resize(keep, (width, height), interpolation=cv2.INTER_LINEAR)
    return coords, (mask > 0.5).astype(np.float32)


def build_model(in_ch: int = 5, backbone: str = "resnet34", pretrained: bool = True):
    """FPN-lite stride-8 grid head + off-frame logit + sub-cell offset head.

    Forward returns ``(cat_logits, offsets)``: cat_logits is (B, n_cells+1)
    with grid size following the input spatial dims; offsets is
    (B, 2, H/8, W/8) predicting (du, dv) in cell units for every cell.

    ``pretrained=False`` skips the ImageNet starting weights (and their
    download). Inference uses it: the trained checkpoint is loaded strictly
    over every parameter and buffer, so the starting values never survive.
    """
    import torch
    import torch.nn as nn

    if backbone == "resnet50":
        from torchvision.models import ResNet50_Weights, resnet50
        net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        c8, c16 = 512, 1024
    else:
        from torchvision.models import ResNet34_Weights, resnet34
        net = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        c8, c16 = 128, 256
    old = net.conv1
    conv = nn.Conv2d(in_ch, old.out_channels, 7, 2, 3, bias=False)
    with torch.no_grad():
        conv.weight[:, :3] = old.weight
        conv.weight[:, 3:] = 0.0
    net.conv1 = conv

    class Head(nn.Module):
        def __init__(self, bb: nn.Module):
            super().__init__()
            self.stem8 = nn.Sequential(
                bb.conv1, bb.bn1, bb.relu, bb.maxpool, bb.layer1, bb.layer2,
            )
            self.stem16 = bb.layer3
            self.lat8 = nn.Conv2d(c8, 128, 1)
            self.lat16 = nn.Conv2d(c16, 128, 1)
            self.fuse = nn.Sequential(
                nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            )
            self.cls = nn.Conv2d(128, 1, 1)
            self.offset = nn.Conv2d(128, 2, 1)
            self.off_frame = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c16, 1)
            )

        def forward_features(self, x):
            """(fused stride-8 features, stride-16 features) — the temporal
            neck consumes these per frame."""
            import torch.nn.functional as F
            f8 = self.stem8(x)
            f16 = self.stem16(f8)
            fused = self.fuse(self.lat8(f8) + F.interpolate(
                self.lat16(f16), size=f8.shape[-2:], mode="nearest"))
            return fused, f16

        def heads(self, fused, f16):
            grid_logits = self.cls(fused).flatten(1)
            offsets = self.offset(fused)
            off = self.off_frame(f16)
            return torch.cat([grid_logits, off], dim=1), offsets

        def forward(self, x):
            fused, f16 = self.forward_features(x)
            return self.heads(fused, f16)

    return Head(net)
