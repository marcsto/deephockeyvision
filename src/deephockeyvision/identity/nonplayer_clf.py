"""Standalone crop role classifier: dark jersey / light jersey / official / not on the ice.

A small appearance classifier over person crops (classes ``home`` / ``away`` /
``ref`` / ``not_on_ice``; home and away are an appearance guess, dark jersey =
home, that the identity join checks against the names). It replaces a legacy
player-type model and is independent of the identity crop net. A broadcast
camera operator counts as not on the ice. This module holds the label space,
the net, and batch prediction.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from deephockeyvision.identity.model.dataset import INPUT_H, INPUT_W, letterbox, to_tensor
from deephockeyvision.device import default_device, pascal_native_fp32_enabled

CLASSES = ("home", "away", "ref", "not_on_ice")
CLASS_IDX = {c: i for i, c in enumerate(CLASSES)}
NOT_ON_ICE = CLASS_IDX["not_on_ice"]

# Legacy player-type label -> our class (for comparisons with the legacy model).
LEGACY_MAP = {"home": "home", "away": "away", "ref": "ref", "not_on_rink": "not_on_ice"}

# Promoted 2026-12-12 (Tier A auto-promote, shared with production_goal_run):
# threaded uint8 letterbox, GPU normalization, fixed-size CUDA batch padding,
# and hardware-aware autocast across CUDA & Apple Silicon MPS
# (HOCKEYVISION_FAST_NONPLAYER_CLF=0 rolls back).
DEFAULT_FAST_NONPLAYER_CLF = True
_FAST_NONPLAYER_CLF_ENV = "HOCKEYVISION_FAST_NONPLAYER_CLF"
_FAST_NPCLF_ENV = "HOCKEYVISION_FAST_NPCLF"
_FAST_IDENTITY_ENV = "HOCKEYVISION_FAST_IDENTITY"
_DEFAULT_PAD_BATCH = 256
_NORM_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
_PAD_BUF_CACHE: dict[tuple[str, int], torch.Tensor] = {}


def fast_nonplayer_clf_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether fast nonplayer-clf inference is active."""
    if explicit is not None:
        return bool(explicit)
    for env_name in (_FAST_NONPLAYER_CLF_ENV, _FAST_NPCLF_ENV, _FAST_IDENTITY_ENV):
        raw = os.environ.get(env_name)
        if raw is not None and raw.strip() != "":
            return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_FAST_NONPLAYER_CLF)


def select_clf_autocast(device: str, *, fast: bool | None = None) -> tuple[torch.dtype, bool]:
    """Select ``(dtype, enabled)`` for ``torch.amp.autocast`` on ``device``.

    - Legacy (``fast=False``): ``bfloat16`` on CUDA, disabled on CPU/MPS.
    - Fast CUDA SM >= 8.0: ``bfloat16`` (bit-identical to baseline with native Tensor Cores).
    - Fast CUDA SM 7.x & Apple Silicon MPS: ``float16``.
    - Fast CUDA SM < 7.0: ``bfloat16`` (preserves existing behavior without fp16 slowdown).
    - CPU: disabled (``float32``).
    """
    dev_type = str(device).split(":")[0]
    if dev_type == "cpu":
        return torch.float32, False
    if not fast_nonplayer_clf_enabled(fast):
        return torch.bfloat16, dev_type == "cuda"
    if dev_type == "mps":
        return torch.float16, True
    if dev_type == "cuda":
        try:
            major, _minor = torch.cuda.get_device_capability(torch.device(device))
            if major >= 8:
                return torch.bfloat16, True
            if major >= 7:
                return torch.float16, True
            if pascal_native_fp32_enabled():
                return torch.float32, False
            return torch.bfloat16, True
        except Exception:  # noqa: BLE001
            if pascal_native_fp32_enabled():
                return torch.float32, False
            return torch.bfloat16, True
    return torch.bfloat16, False


@lru_cache(maxsize=1)
def _letterbox_pool() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=4, thread_name_prefix="npclf-lbox")


def _norm_tensors(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = str(device)
    cached = _NORM_CACHE.get(key)
    if cached is None:
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(1, 3, 1, 1)
        cached = (mean, std)
        _NORM_CACHE[key] = cached
    return cached


def _pad_buffer(device: torch.device, batch_size: int) -> torch.Tensor:
    key = (str(device), int(batch_size))
    buf = _PAD_BUF_CACHE.get(key)
    if buf is None:
        buf = torch.zeros((int(batch_size), 3, INPUT_H, INPUT_W), dtype=torch.float32, device=device)
        _PAD_BUF_CACHE[key] = buf
    return buf


def build_letterbox_batch_u8(crops: list[np.ndarray], *, threaded: bool = True) -> np.ndarray:
    """Letterbox BGR crops into one contiguous ``(N, INPUT_H, INPUT_W, 3)`` uint8 array."""
    if not crops:
        return np.zeros((0, INPUT_H, INPUT_W, 3), dtype=np.uint8)
    if threaded and len(crops) > 8:
        boxes = list(_letterbox_pool().map(letterbox, crops))
    else:
        boxes = [letterbox(c) for c in crops]
    return np.stack(boxes, axis=0)


@torch.no_grad()
def predict_u8_batch(
    net,
    batch_u8: np.ndarray | torch.Tensor,
    device: str | None = None,
    *,
    pad_batch_size: int = _DEFAULT_PAD_BATCH,
    fast: bool | None = None,
) -> np.ndarray:
    """Run one ``(N, H, W, 3)`` uint8 BGR letterboxed batch -> ``(N, len(CLASSES))`` probs.

    Performs BGR->RGB channel flip and ImageNet normalization on-device, pads
    sub-batches on CUDA into a reusable fixed-size buffer to avoid per-shape
    cuDNN plan-cache stalls, and dispatches hardware-aware autocast.
    """
    device = device or default_device()
    n = int(batch_u8.shape[0])
    if n == 0:
        return np.zeros((0, len(CLASSES)), dtype=np.float32)
    dev = torch.device(device)
    if isinstance(batch_u8, torch.Tensor):
        t_cpu = batch_u8
    else:
        t_cpu = torch.from_numpy(batch_u8)
        if dev.type == "cuda" and not t_cpu.is_pinned():
            t_cpu = t_cpu.pin_memory()
    x = t_cpu.to(dev, non_blocking=(dev.type == "cuda"))
    x = x.flip(-1).permute(0, 3, 1, 2).float().div_(255.0)
    mean, std = _norm_tensors(dev)
    x = x.sub_(mean).div_(std)

    use_pad = (
        dev.type == "cuda"
        and isinstance(net, nn.Module)
        and 0 < n < pad_batch_size
    )
    if use_pad:
        buf = _pad_buffer(dev, pad_batch_size)
        buf[:n].copy_(x)
        if n < pad_batch_size:
            buf[n:].zero_()
        x_in = buf
    else:
        x_in = x

    amp_dtype, amp_on = select_clf_autocast(device, fast=fast if fast is not None else True)
    if amp_on:
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
            logits = net(x_in)
    else:
        logits = net(x_in)
    if use_pad:
        logits = logits[:n]
    return logits.softmax(1).float().cpu().numpy()


def build_model(arch: str = "convnext_nano", pretrained: bool = True):
    import timm

    return timm.create_model(arch, pretrained=pretrained, num_classes=len(CLASSES))


def load_classifier(checkpoint: str | Path, device: str | None = None):
    device = device or default_device()
    from deephockeyvision.model_io import load_checkpoint
    ck = load_checkpoint(checkpoint, map_location=device)
    net = build_model(ck["arch"], pretrained=False).to(device)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net


def predict_crops(
    net,
    crops: list[np.ndarray],
    device: str | None = None,
    batch: int = 256,
    *,
    fast: bool | None = None,
) -> np.ndarray:
    """BGR crops -> (n, len(CLASSES)) softmax probabilities."""
    device = device or default_device()
    if not crops:
        return np.zeros((0, len(CLASSES)), np.float32)
    out = []
    if fast_nonplayer_clf_enabled(fast):
        eff_batch = max(1, int(batch))
        for i in range(0, len(crops), eff_batch):
            arr = build_letterbox_batch_u8(crops[i : i + eff_batch], threaded=True)
            out.append(predict_u8_batch(net, arr, device, pad_batch_size=eff_batch, fast=True))
    else:
        for i in range(0, len(crops), batch):
            t = torch.stack([to_tensor(letterbox(c)) for c in crops[i : i + batch]]).to(device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                out.append(net(t).softmax(1).float().cpu().numpy())
    return np.concatenate(out)
