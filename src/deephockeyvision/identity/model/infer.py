"""Inference API for the crop identity net.

``load()`` a checkpoint once, then ``predict(images_bgr)`` on lists of crops:
returns per-crop number posteriors (100-way), team probabilities, position
probabilities, and L2-normalized ReID embeddings. Downstream aggregation
(tracklet pooling, the assignment engine) consumes these.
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
from deephockeyvision.identity.model.net import IdentityNet, IdentityNetConfig
from deephockeyvision.device import default_device, pascal_native_fp32_enabled


PLAYER_NUMBERS_SIDECAR = "player_numbers.json"

# Promoted 2026-12-12 (Tier A auto-promote, shared with production_goal_run):
# threaded uint8 letterbox, GPU normalization, fixed-size CUDA batch padding,
# and hardware-aware autocast across CUDA & Apple Silicon MPS
# (HOCKEYVISION_FAST_IDENTITY_NET=0 rolls back).
DEFAULT_FAST_IDENTITY_NET = True
_FAST_IDENTITY_NET_ENV = "HOCKEYVISION_FAST_IDENTITY_NET"
_FAST_IDENTITY_ENV = "HOCKEYVISION_FAST_IDENTITY"
_NORM_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
_PAD_BUF_CACHE: dict[tuple[str, int], torch.Tensor] = {}


def fast_identity_net_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether fast crop-net inference is active."""
    if explicit is not None:
        return bool(explicit)
    for env_name in (_FAST_IDENTITY_NET_ENV, _FAST_IDENTITY_ENV):
        raw = os.environ.get(env_name)
        if raw is not None and raw.strip() != "":
            return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_FAST_IDENTITY_NET)


def select_identity_autocast(device: str, *, fast: bool | None = None) -> tuple[torch.dtype, bool]:
    """Select ``(dtype, enabled)`` for ``torch.amp.autocast`` on ``device``."""
    dev_type = str(device).split(":")[0]
    if dev_type == "cpu":
        return torch.float32, False
    if not fast_identity_net_enabled(fast):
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
def _lbox_pool() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=6, thread_name_prefix="idnet-lbox")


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


def load_trained_numbers(checkpoint_path: str | Path, checkpoint: dict | None = None) -> dict[int, frozenset[int]] | None:
    raw = (checkpoint or {}).get("player_numbers")
    if raw is None:
        sidecar = Path(checkpoint_path).with_name(PLAYER_NUMBERS_SIDECAR)
        if not sidecar.is_file():
            return None
        import json

        raw = json.loads(sidecar.read_text(encoding="utf-8"))["player_numbers"]
    return {int(pid): frozenset(int(n) for n in numbers) for pid, numbers in raw.items()}


def load(checkpoint_path: str | Path, device: str | None = None) -> IdentityNet:
    device = device or default_device()
    from deephockeyvision.model_io import load_checkpoint
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    cfg = checkpoint["cfg"]
    net = IdentityNet(
        IdentityNetConfig(
            arch=cfg["arch"],
            embedding_dim=cfg["embedding_dim"],
            pretrained=False,
            num_players=cfg.get("num_players", 0),
            # v1 checkpoints predate the field and were 2-class (home/away).
            num_team_classes=cfg.get("num_team_classes", 2),
        )
    )
    net.load_state_dict(checkpoint["state_dict"])
    net.player_ids = checkpoint.get("player_ids")  # type: ignore[attr-defined]
    # player_id -> numbers he wore in the training crops: from
    # the checkpoint when it carries them, else the sidecar the
    # ``player_numbers`` tool writes beside it. None when neither exists.
    net.trained_numbers = load_trained_numbers(checkpoint_path, checkpoint)  # type: ignore[attr-defined]
    net.eval()
    return net.to(device)


@torch.no_grad()
def predict(
    net: IdentityNet,
    images_bgr: list[np.ndarray],
    *,
    device: str | None = None,
    batch_size: int = 256,
    preprocess_workers: int = 6,
    fast: bool | None = None,
) -> dict[str, np.ndarray]:
    """Preprocessing (letterbox + normalize) is CPU-bound and cv2 releases
    the GIL, so it runs on a small thread pool — measured ~2.5x faster on
    thousands of crops with bit-identical tensors (same deterministic ops)."""
    device = device or default_device()
    use_fast = fast_identity_net_enabled(fast)

    numbers, teams, positions, embeddings = [], [], [], []
    if use_fast:
        dev = torch.device(device)
        mean, std = _norm_tensors(dev)
        amp_dtype, amp_on = select_identity_autocast(device, fast=True)
        pool = _lbox_pool() if preprocess_workers > 1 else None
        for start in range(0, len(images_bgr), batch_size):
            chunk = images_bgr[start : start + batch_size]
            n = len(chunk)
            if pool is not None and n > 8:
                boxes = list(pool.map(letterbox, chunk))
            else:
                boxes = [letterbox(img) for img in chunk]
            t_cpu = torch.from_numpy(np.stack(boxes, axis=0))
            if dev.type == "cuda":
                t_cpu = t_cpu.pin_memory()
            tensor = t_cpu.to(dev, non_blocking=(dev.type == "cuda"))
            tensor = tensor.flip(-1).permute(0, 3, 1, 2).float().div_(255.0).sub_(mean).div_(std)
            use_pad = (
                dev.type == "cuda"
                and isinstance(net, nn.Module)
                and 0 < n < batch_size
            )
            if use_pad:
                buf = _pad_buffer(dev, batch_size)
                buf[:n].copy_(tensor)
                if n < batch_size:
                    buf[n:].zero_()
                x_in = buf
            else:
                x_in = tensor
            if amp_on:
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                    outputs = net(x_in)
            else:
                outputs = net(x_in)
            if use_pad:
                outputs = {k: v[:n] for k, v in outputs.items()}
            numbers.append(torch.softmax(outputs["number"].float(), dim=1).cpu().numpy())
            teams.append(torch.softmax(outputs["team"].float(), dim=1).cpu().numpy())
            positions.append(torch.softmax(outputs["position"].float(), dim=1).cpu().numpy())
            embedding = outputs["embedding"].float()
            embeddings.append(torch.nn.functional.normalize(embedding).cpu().numpy())
    else:
        pool = ThreadPoolExecutor(max_workers=preprocess_workers) if preprocess_workers > 1 else None
        for start in range(0, len(images_bgr), batch_size):
            chunk = images_bgr[start : start + batch_size]
            if pool is not None:
                tensors = list(pool.map(lambda img: to_tensor(letterbox(img)), chunk))
            else:
                tensors = [to_tensor(letterbox(img)) for img in chunk]
            tensor = torch.stack(tensors).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                outputs = net(tensor)
            numbers.append(torch.softmax(outputs["number"].float(), dim=1).cpu().numpy())
            teams.append(torch.softmax(outputs["team"].float(), dim=1).cpu().numpy())
            positions.append(torch.softmax(outputs["position"].float(), dim=1).cpu().numpy())
            embedding = outputs["embedding"].float()
            embeddings.append(torch.nn.functional.normalize(embedding).cpu().numpy())
        if pool is not None:
            pool.shutdown(wait=False)
    return {
        "number_probs": np.concatenate(numbers) if numbers else np.zeros((0, 100), dtype=np.float32),
        "team_probs": np.concatenate(teams) if teams else np.zeros((0, net.cfg.num_team_classes), dtype=np.float32),
        "position_probs": np.concatenate(positions) if positions else np.zeros((0, 3), dtype=np.float32),
        "embeddings": np.concatenate(embeddings) if embeddings else np.zeros((0, net.cfg.embedding_dim), dtype=np.float32),
    }
