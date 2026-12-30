"""Drawing a rink-segmentation result over a broadcast frame.

Moved verbatim from ``deephockeyvision.visualization.frame_prefetch`` on 2026-11-26
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations

import base64
import cv2
import numpy as np
from deephockeyvision.rink.feature_seg.spec import FEATURE_NAMES


# Per-feature segmentation overlay colours, BGRA (mirrors the UI's FEATURE_CSS).
FEATURE_COLORS_BGRA: dict[str, tuple[int, int, int, int]] = {
    "far_boards_yellow_kickplate": (20, 210, 240, 150),
    "faceoff_dot": (50, 120, 240, 180),
    "blue_line": (230, 130, 20, 160),
    "center_red_line": (40, 40, 235, 160),
    "faceoff_circle": (80, 210, 170, 160),
    "goal_crease_fill": (230, 170, 70, 150),
    "center_circle": (70, 220, 220, 160),
    "red_goal_line": (0, 128, 255, 170),   # orange
    "goal_post": (255, 0, 128, 190),       # purple
}


def _encode_png_data_url(rgba: np.ndarray) -> str:
    ok, encoded = cv2.imencode(".png", rgba)
    if not ok:
        raise RuntimeError("Could not encode overlay PNG")
    return "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


# -- overlay renderers -------------------------------------------------------
def render_seg_overlay(masks: dict, shape: tuple[int, int]) -> str:
    h, w = shape
    overlay = np.zeros((h, w, 4), dtype=np.uint8)
    for name in FEATURE_NAMES:
        mask = masks.get(name)
        if mask is None:
            continue
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            continue
        b, g, r, a = FEATURE_COLORS_BGRA[name]
        overlay[mask] = (b, g, r, a)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (b, g, r, 255), 1, lineType=cv2.LINE_8)
    return _encode_png_data_url(overlay)
