"""Which compute device the pipeline runs on.

``default_device()`` is ``DEEPHOCKEYVISION_DEVICE`` when set, else ``"cuda"``
when an NVIDIA GPU is usable, else ``"mps"`` (an Apple GPU), else ``"cpu"``.
Every model loader and GPU stage defaults to it, so the same commands run on
Windows and Linux with an NVIDIA card and on a Mac. Mixed precision stays
CUDA-only: on other devices the models run in full precision.
"""

from __future__ import annotations

import os
from functools import lru_cache

DEVICE_ENV = "DEEPHOCKEYVISION_DEVICE"

# Promoted 2026-12-14 (Tier A auto-promote, Fleet Multiplier Part 5;
# HOCKEYVISION_PASCAL_NATIVE_FP32=0 rolls back).
# Pascal GPUs (CUDA SM < 7.0, e.g. GTX 1080 Ti SM 6.1) lack hardware bfloat16
# (falling back to 25-35x slower software/emulated kernels) and run float16 at
# 1/64 FP32 throughput; disabling autocast runs native FP32 at full speed.
DEFAULT_PASCAL_NATIVE_FP32 = True
PASCAL_NATIVE_FP32_ENV = "HOCKEYVISION_PASCAL_NATIVE_FP32"


def pascal_native_fp32_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether Pascal (CUDA SM < 7.0) disables autocast to run native FP32."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(PASCAL_NATIVE_FP32_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_PASCAL_NATIVE_FP32)


@lru_cache(maxsize=1)
def _detected() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def default_device() -> str:
    """The device a model or stage uses when none is given (see the module docstring)."""
    return os.environ.get(DEVICE_ENV) or _detected()


def device_type(device) -> str:
    """``"cuda:1"`` -> ``"cuda"``; ``torch.device`` objects too."""
    return str(device).split(":")[0]
