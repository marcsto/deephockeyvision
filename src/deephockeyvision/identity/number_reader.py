"""A sweater-number READER that is allowed to say "can't read".

Why a separate model: the identity crop net's number head recognises players
instead of reading digits (number-fold run 2026-11-16: ~1% on numbers it never
saw, and confidently wrong on 15% of those crops), and a blind read of 720
crops found only 14-19% of crops show a legible number at broadcast
resolution. A useful reader therefore has to read digits AND abstain on most
crops. Three choices force that:

* **Input**: the back-and-shoulders band of the crop (rows 10-62% of the pack
  crop, where the back number sits), not the whole player.
* **Output**: ``P(readable)`` times a tens digit (0 = single-digit number) and a
  units digit. A number the net never saw is still made of digits it saw.
* **Supervision**: a track's number is known, but not which of its crops show
  it. Each crop may either abstain or read the track's number (never another
  number); at least one crop of the track should read it (noisy-OR over the
  bag). So nothing pushes a blurry crop to commit.

Folds hold whole sweater NUMBERS out of training (``model.number_folds``): a
correct read of a held-out number cannot be recognition.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from deephockeyvision.device import default_device

REGION = (0.10, 0.62)          # rows of the pack crop that hold the back number
INPUT_W, INPUT_H = 128, 96

# Promoted 2026-12-12 (Tier A auto-promote, shared with production_goal_run):
# threaded uint8 prep, GPU normalization, fixed-size CUDA padding, and
# hardware-aware fp16 autocast on CUDA SM>=7.0 & MPS
# (HOCKEYVISION_FAST_NUMBER_READER=0 rolls back).
DEFAULT_FAST_NUMBER_READER = True
_FAST_NUMBER_READER_ENV = "HOCKEYVISION_FAST_NUMBER_READER"
_FAST_IDENTITY_ENV = "HOCKEYVISION_FAST_IDENTITY"
_DEFAULT_PAD_BATCH = 256
_NORM_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
_PAD_BUF_CACHE: dict[tuple[str, int], torch.Tensor] = {}


def fast_number_reader_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether fast batched number-reader inference is active."""
    if explicit is not None:
        return bool(explicit)
    for env_name in (_FAST_NUMBER_READER_ENV, _FAST_IDENTITY_ENV):
        raw = os.environ.get(env_name)
        if raw is not None and raw.strip() != "":
            return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_FAST_NUMBER_READER)


def select_number_reader_autocast(device: str, *, fast: bool | None = None) -> tuple[torch.dtype, bool]:
    """Select ``(dtype, enabled)`` for ``torch.amp.autocast`` on ``device``.

    - Legacy (``fast=False``) or CPU: fp32 (disabled).
    - Fast CUDA SM >= 7.0 & Apple Silicon MPS: ``float16``.
    - Fast CUDA SM < 7.0: fp32 (avoids slow fp16 throughput on older GPUs).
    """
    dev_type = str(device).split(":")[0]
    if dev_type == "cpu" or not fast_number_reader_enabled(fast):
        return torch.float32, False
    if dev_type == "mps":
        return torch.float16, True
    if dev_type == "cuda":
        try:
            major, _minor = torch.cuda.get_device_capability(torch.device(device))
            if major >= 7:
                return torch.float16, True
            return torch.float32, False
        except Exception:  # noqa: BLE001
            return torch.float32, False
    return torch.float32, False


@lru_cache(maxsize=1)
def _prep_pool() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=4, thread_name_prefix="numreader-prep")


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


def _prepare_canvas_u8(image: np.ndarray) -> np.ndarray:
    """Deterministic uint8 ``(INPUT_H, INPUT_W, 3)`` letterbox of the number band."""
    reg = number_region(image)
    h, w = reg.shape[:2]
    scale = min(INPUT_W / w, INPUT_H / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    reg = cv2.resize(reg, (nw, nh), interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    canvas = np.full((INPUT_H, INPUT_W, 3), 114, np.uint8)
    y0, x0 = (INPUT_H - nh) // 2, (INPUT_W - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = reg
    return canvas


def digits_of(number: int) -> tuple[int, int]:
    """(tens class, units class); tens class 0 = single-digit number."""
    return (number // 10, number % 10)


def number_region(image: np.ndarray) -> np.ndarray:
    h = image.shape[0]
    return image[int(REGION[0] * h):max(int(REGION[1] * h), int(REGION[0] * h) + 1), :]


def prepare(image: np.ndarray, rng: np.random.Generator | None = None, *, color_aug: bool = False) -> torch.Tensor:
    """RGB uint8 pack crop -> normalised CHW tensor of the number band (no flips: digits are chiral)."""
    reg = number_region(image)
    if rng is not None:
        h, w = reg.shape[:2]
        # small scale / shift jitter, blur, colour jitter
        s = rng.uniform(0.9, 1.1)
        dx, dy = rng.uniform(-0.06, 0.06) * w, rng.uniform(-0.06, 0.06) * h
        m = np.float32([[s, 0, dx + (1 - s) * w / 2], [0, s, dy + (1 - s) * h / 2]])
        reg = cv2.warpAffine(reg, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
        if color_aug:
            # Break team-colour memorisation: force the reader to rely on digit geometry, not jersey hue.
            if rng.random() < 0.35:
                reg = reg[:, :, rng.permutation(3)]
            if rng.random() < 0.25:
                g = cv2.cvtColor(reg, cv2.COLOR_RGB2GRAY)
                reg = np.stack((g, g, g), axis=-1)
            if rng.random() < 0.20:
                reg = 255 - reg
        if rng.random() < 0.3:
            reg = cv2.GaussianBlur(reg, (3, 3), rng.uniform(0.3, 1.2))
        reg = np.clip(reg.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
    h, w = reg.shape[:2]
    scale = min(INPUT_W / w, INPUT_H / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    reg = cv2.resize(reg, (nw, nh), interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    canvas = np.full((INPUT_H, INPUT_W, 3), 114, np.uint8)
    y0, x0 = (INPUT_H - nh) // 2, (INPUT_W - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = reg
    t = torch.from_numpy(canvas).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (t - mean) / std


class NumberReader(nn.Module):
    """``head="global"``: every output reads the whole pooled feature. ``head="split"``: the tens digit is read
    from the LEFT half of the feature map and the units digit from the RIGHT half, so neither digit can lean on
    the other digit's appearance (fold-0 run 2026-11-16: with global heads, wrong reads of held-out numbers were
    one digit off in 70 of 74 cases — 44 read as 14 or 94 — the joint drifting to seen combinations)."""

    def __init__(self, backbone: str = "convnext_atto", pretrained: bool = True, head: str = "global"):
        super().__init__()
        import timm

        if head not in ("global", "split"):
            raise ValueError(head)
        self.head = head
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        d = self.backbone.num_features
        self.readable = nn.Linear(d, 1)
        self.tens = nn.Linear(d, 10)
        self.units = nn.Linear(d, 10)

    def forward(self, x):
        if self.head == "global":
            f = self.backbone(x)
            return {"readable": self.readable(f).squeeze(-1), "tens": self.tens(f), "units": self.units(f)}
        fm = self.backbone.forward_features(x)              # (B, C, H, W)
        w = fm.shape[-1]
        whole = self.backbone.forward_head(fm, pre_logits=True)
        left = fm[..., : (w + 1) // 2].mean(dim=(-2, -1), keepdim=True)
        right = fm[..., w // 2:].mean(dim=(-2, -1), keepdim=True)
        norm = getattr(self.backbone.head, "norm", None)    # convnext: channels-first LayerNorm on (B, C, 1, 1)
        if norm is not None:
            left, right = norm(left), norm(right)
        left, right = left.flatten(1), right.flatten(1)
        return {"readable": self.readable(whole).squeeze(-1), "tens": self.tens(left), "units": self.units(right)}


def number_logp(out: dict) -> torch.Tensor:
    """(N, 100) log P(readable AND number = n); n = 0 never occurs in the NHL and is masked."""
    lr = F.logsigmoid(out["readable"])[:, None, None]
    lt = F.log_softmax(out["tens"].float(), -1)[:, :, None]
    lu = F.log_softmax(out["units"].float(), -1)[:, None, :]
    lp = (lr + lt + lu).reshape(-1, 100)
    lp[:, 0] = -1e4
    return lp


def _forward_number_chunk_fast(
    model,
    crops: list[np.ndarray],
    device: str,
    *,
    pad_batch_size: int = _DEFAULT_PAD_BATCH,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one chunk of crops through ``model`` with threaded uint8 prep, GPU
    normalization, fixed-size CUDA batch padding, and hardware-aware autocast.

    Returns ``(lp, readable)`` on CPU in ``float64`` for numerically stable
    per-tracklet log-posterior accumulation.
    """
    n = len(crops)
    if n > 8:
        canvases = list(_prep_pool().map(_prepare_canvas_u8, crops))
    else:
        canvases = [_prepare_canvas_u8(c) for c in crops]
    dev = torch.device(device)
    arr = np.stack(canvases, axis=0)
    t_cpu = torch.from_numpy(arr)
    if dev.type == "cuda":
        t_cpu = t_cpu.pin_memory()
    x = t_cpu.to(dev, non_blocking=(dev.type == "cuda")).permute(0, 3, 1, 2).float().div_(255.0)
    mean, std = _norm_tensors(dev)
    x = x.sub_(mean).div_(std)

    use_pad = (
        dev.type == "cuda"
        and isinstance(model, nn.Module)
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

    amp_dtype, amp_on = select_number_reader_autocast(device, fast=True)
    if amp_on:
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
            o = model(x_in)
    else:
        o = model(x_in)
    if use_pad:
        o = {k: v[:n] for k, v in o.items()}
    lp, readable = number_logp(o), o["readable"]
    if lp.device.type == "mps":
        lp, readable = lp.cpu(), readable.cpu()
    return lp.double().cpu(), readable.double().cpu()


@torch.no_grad()
def tracklet_number_logp(
    model,
    crops_bgr: list[np.ndarray],
    device: str | None = None,
    batch: int = 128,
    *,
    fast: bool | None = None,
) -> np.ndarray:
    """(100,) log-posterior over a tracklet's sweater number from all its crops (BGR, as video / packs store them).

    Each crop either cannot be read or reads the number, so P(crops | n) = prod_i [P(unread_i) + P(read_i = n)]:
    crops the reader abstains on are ~constant across n and drop out; one confident read dominates. Flat
    (= log 1/99) when nothing is readable. Index 0 is impossible."""
    device = device or default_device()
    if not crops_bgr:
        out = np.full(100, -np.log(99.0)); out[0] = -1e4
        return out
    model.eval()
    total = torch.zeros(100, dtype=torch.float64)
    if fast_number_reader_enabled(fast):
        eff_batch = max(int(batch), _DEFAULT_PAD_BATCH)
        for s in range(0, len(crops_bgr), eff_batch):
            lp, readable = _forward_number_chunk_fast(
                model, crops_bgr[s:s + eff_batch], device, pad_batch_size=eff_batch
            )
            lu = F.logsigmoid(-readable)[:, None]
            total += torch.logaddexp(lu, lp).sum(0)
    else:
        for s in range(0, len(crops_bgr), batch):
            x = torch.stack([prepare(c) for c in crops_bgr[s:s + batch]]).to(device)
            o = model(x)
            lp, readable = number_logp(o), o["readable"]
            if lp.device.type == "mps":  # the Apple GPU has no float64: finish this sum on the CPU
                lp, readable = lp.cpu(), readable.cpu()
            lp = lp.double()
            lu = F.logsigmoid(-readable.double())[:, None]
            total += torch.logaddexp(lu, lp).sum(0).cpu()
    total[0] = -1e4
    total -= torch.logsumexp(total, 0)
    return total.numpy()


@torch.no_grad()
def batch_tracklet_number_logp(
    model,
    tracklet_crops: dict[int, list[np.ndarray]],
    device: str | None = None,
    *,
    batch: int = _DEFAULT_PAD_BATCH,
    fast: bool | None = None,
) -> dict[int, np.ndarray]:
    """Compute ``(100,)`` log-posteriors for all tracklets in one batched GPU pass.

    Flattens all tracklet crops across a segment into fixed-size batches, runs
    one forward sweep, and scatters the exact per-tracklet noisy-OR log-sum
    back by tracklet id.
    """
    device = device or default_device()
    results: dict[int, np.ndarray] = {}
    if not tracklet_crops:
        return results
    if not fast_number_reader_enabled(fast):
        return {tid: tracklet_number_logp(model, cs, device, fast=False) for tid, cs in tracklet_crops.items()}

    flat: list[np.ndarray] = []
    spans: list[tuple[int, int, int]] = []
    flat_empty = np.full(100, -np.log(99.0), dtype=np.float64)
    flat_empty[0] = -1e4
    for tid, cs in tracklet_crops.items():
        if not cs:
            results[tid] = flat_empty.copy()
            continue
        start = len(flat)
        flat.extend(cs)
        spans.append((tid, start, len(flat)))

    if not flat:
        return results

    model.eval()
    n_total = len(flat)
    per_crop_log = torch.empty((n_total, 100), dtype=torch.float64)
    eff_batch = max(1, int(batch))
    for s in range(0, n_total, eff_batch):
        chunk = flat[s:s + eff_batch]
        lp, readable = _forward_number_chunk_fast(model, chunk, device, pad_batch_size=eff_batch)
        lu = F.logsigmoid(-readable)[:, None]
        per_crop_log[s:s + len(chunk)] = torch.logaddexp(lu, lp)

    for tid, start, end in spans:
        total = per_crop_log[start:end].sum(0)
        total[0] = -1e4
        total -= torch.logsumexp(total, 0)
        results[tid] = total.numpy()
    return results


def load_reader(checkpoint: str, device: str | None = None) -> "NumberReader":
    device = device or default_device()
    from deephockeyvision.model_io import load_checkpoint
    ck = load_checkpoint(checkpoint, map_location="cpu")
    m = NumberReader(ck["backbone"], pretrained=False, head=ck.get("head", "global"))
    # production copies are stored fp16 (data/production_models); cast back to fp32
    m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["state_dict"].items()})
    return m.to(device).eval()


def attach_production_reader(net, device: str | None = None, checkpoint: str | None = None) -> str | None:
    """Attach the production digit reader as ``net.number_reader`` (the assignment engines read it from there).
    ``checkpoint`` "off" leaves the net without one (rollback / A/B). Returns the checkpoint path used."""
    device = device or default_device()
    if checkpoint == "off":
        net.number_reader = None
        return None
    from deephockeyvision.identity import config as i_config
    path = str(checkpoint or i_config.production_number_reader())
    net.number_reader = load_reader(path, device=device)
    return path


@torch.no_grad()
def predict(model, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Per crop: (best number, P(readable AND that number))."""
    lp = number_logp(model(x))
    p, n = lp.exp().max(dim=1)
    return n.cpu().numpy(), p.float().cpu().numpy()
