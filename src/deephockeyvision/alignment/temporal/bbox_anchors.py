"""Detection bbox anchor helpers."""

from __future__ import annotations

from enum import StrEnum


class AnchorMode(StrEnum):
    ICE_FOOTPOINT = "ICE_FOOTPOINT"
    TORSO_CENTER = "TORSO_CENTER"
    LOWER_BODY = "LOWER_BODY"


def bbox_anchor(bbox_xyxy: tuple[float, float, float, float] | list[float], mode: str | AnchorMode) -> tuple[float, float]:
    x1, y1, x2, y2 = [float(value) for value in bbox_xyxy]
    mode = AnchorMode(mode)
    if mode == AnchorMode.ICE_FOOTPOINT:
        return (x1 + x2) / 2.0, y2
    if mode == AnchorMode.TORSO_CENTER:
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0
    if mode == AnchorMode.LOWER_BODY:
        return (x1 + x2) / 2.0, y1 + 0.7 * (y2 - y1)
    raise ValueError(f"Unsupported anchor mode: {mode}")
