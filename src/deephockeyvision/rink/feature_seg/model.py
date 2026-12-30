"""HRNet-backed rink-feature segmentation + coarse-pose model.

``RinkFeatureSegNet`` predicts, from a broadcast frame:
  * ``feature_logits`` ``[B, NUM_FEATURES, H, W]`` -- per-feature segmentation at
    full input resolution (the ``FEATURE_NAMES``). High-res output preserves thin
    lines; the camera solver builds distance fields from the (thresholded) masks.
  * ``pose`` ``[B, 3]`` -- normalized ``(target_x, target_y, fov)`` used to
    initialize the differentiable camera solver (coarse; the solver refines).

Backbone: a timm HRNet (``hrnet_w18`` default) in ``features_only`` mode, whose
finest pyramid level is stride 2 -- HRNet keeps a high-resolution branch, which
is why it is preferred here over real-time nets whose detail lives at stride 8.
A lightweight top-down FPN fuses context into that stride-2 map; the seg head
then upsamples x2 to full resolution.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from deephockeyvision.rink.feature_seg.spec import NUM_FEATURES

# ImageNet normalization (timm backbones are pretrained with these).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class ModelConfig:
    arch: str = "hrnet_w18"
    num_features: int = NUM_FEATURES
    fpn_dim: int = 128
    pose_dim: int = 3
    pose_hidden: int = 256
    pretrained: bool = True


class _ConvBNReLU(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 3):
        super().__init__(
            nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


class RinkFeatureSegNet(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.backbone = timm.create_model(
            self.cfg.arch, features_only=True, pretrained=self.cfg.pretrained
        )
        chs = self.backbone.feature_info.channels()
        self.reductions = self.backbone.feature_info.reduction()
        fdim = self.cfg.fpn_dim

        # Top-down FPN to the finest (stride-2) level.
        self.laterals = nn.ModuleList([nn.Conv2d(c, fdim, 1) for c in chs])
        self.smooth = _ConvBNReLU(fdim, fdim, 3)
        self.seg_head = nn.Sequential(
            _ConvBNReLU(fdim, fdim, 3),
            nn.Conv2d(fdim, self.cfg.num_features, 1),
        )
        # Pose head off the deepest (most global) feature.
        self.pose_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(chs[-1], self.cfg.pose_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(self.cfg.pose_hidden, self.cfg.pose_dim),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h, w = x.shape[-2:]
        # HRNet's parallel-branch fusion requires H, W divisible by 32; pad
        # bottom/right, then crop the prediction back to the real region.
        ph = (32 - h % 32) % 32
        pw = (32 - w % 32) % 32
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph))
        hp, wp = x.shape[-2:]
        feats = self.backbone(x)  # finest -> coarsest, strides [2,4,8,16,32]
        laterals = [lat(f) for lat, f in zip(self.laterals, feats)]
        # Top-down: add coarser (upsampled) into finer.
        out = laterals[-1]
        for i in range(len(laterals) - 2, -1, -1):
            out = laterals[i] + F.interpolate(out, size=laterals[i].shape[-2:], mode="nearest")
        fused = self.smooth(out)  # stride 2
        logits = self.seg_head(fused)
        logits = F.interpolate(logits, size=(hp, wp), mode="bilinear", align_corners=False)
        logits = logits[..., :h, :w]
        pose = self.pose_head(feats[-1])
        return {"feature_logits": logits, "pose": pose}


def build_model(cfg: ModelConfig | None = None) -> RinkFeatureSegNet:
    return RinkFeatureSegNet(cfg)


def save_checkpoint(path, model: RinkFeatureSegNet, *, extra: dict | None = None) -> None:
    import dataclasses

    torch.save(
        {
            "arch": model.cfg.arch,
            "model_config": dataclasses.asdict(model.cfg),
            "state_dict": model.state_dict(),
            "extra": extra or {},
        },
        path,
    )


def load_model(path, *, device: str = "cpu", pretrained: bool = False) -> RinkFeatureSegNet:
    from deephockeyvision.model_io import load_checkpoint
    ckpt = load_checkpoint(path, map_location=device)
    mc = dict(ckpt.get("model_config") or {})
    mc["pretrained"] = pretrained  # don't re-download backbone weights when loading a checkpoint
    cfg = ModelConfig(**{k: v for k, v in mc.items() if k in ModelConfig.__dataclass_fields__})
    model = RinkFeatureSegNet(cfg)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device)
