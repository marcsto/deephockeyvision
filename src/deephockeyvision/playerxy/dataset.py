"""Crop dataset for the XY point net.

Each item is built from one XY label record and its stage-2 anchor JPEG
(``image_path`` — no video decode):

    image    [4, H, W] float: RGB crop + a subject-bbox mask channel
             (crops overlap in scrums; the mask says whose point to predict).
             The crop window is the bbox expanded sideways/up and further
             *down* (that's where occluded feet and the target live).
    scalars  [4]: local ground scale + bbox geometry in frame coords — zoom
             varies and the net cannot infer metric scale from pixels alone.
    target   [2]: (target_uv − foot_uv) / bbox_height. Zero == today's
             bottom-center baseline; the head is zero-initialized to match.

Train-time aug: crop-window jitter (pure input aug — foot/bbox and hence the
normalized target are unchanged), horizontal flip (negates Δu), photometric
jitter. Records with an off-image target are KEPT (regression may point
off-crop); junk-guard drops only absurd normalized offsets.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import md5

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from deephockeyvision.playerxy.geometry import (
    SCALAR_VERSION_V1,
    SCALAR_VERSION_V2,
    flip_scalars_horizontal,
)

CROP_WIDTH = 128
CROP_HEIGHT = 256


@dataclass(frozen=True)
class XyDatasetConfig:
    expand_lateral: float = 0.25  # × bbox width, each side
    expand_up: float = 0.15  # × bbox height
    expand_down: float = 0.50  # × bbox height
    min_bbox_height_px: float = 16.0
    max_abs_norm_target: float = 6.0  # junk guard, ~6 bbox-heights away
    jitter_frac: float = 0.10  # train-time crop-window jitter
    flip_prob: float = 0.5
    color_jitter: float = 0.15
    val_frac: float = 0.10  # game-hash split within the (non-test-game) corpus
    hard_stratum_weight: float = 4.0  # sampler upweight for clipped/near-board records
    hard_height_ft: float = 6.5  # implied-height units (~1.5× true; see report_baseline)
    hard_board_ft: float = 5.0
    goalie_weight: float = 1.0  # optional sampler upweight for goalies (v002 default: 1.0)
    fallen_weight: float = 1.0  # optional sampler upweight for fallen/crouched (w>=h)
    scalar_version: str = SCALAR_VERSION_V1


def in_val_split(game_id: str, val_frac: float) -> bool:
    if val_frac <= 0:
        return False
    return (int(md5(str(game_id).encode("utf-8")).hexdigest()[:8], 16) % 10_000) < int(val_frac * 10_000)


def usable_record(record: dict, cfg: XyDatasetConfig) -> bool:
    x1, y1, x2, y2 = record["bbox"]
    bbox_h = y2 - y1
    if bbox_h < cfg.min_bbox_height_px or not record.get("image_path"):
        return False
    du = (record["target_uv"][0] - record["foot_uv"][0]) / bbox_h
    dv = (record["target_uv"][1] - record["foot_uv"][1]) / bbox_h
    return abs(du) <= cfg.max_abs_norm_target and abs(dv) <= cfg.max_abs_norm_target


def is_hard_stratum(record: dict, cfg: XyDatasetConfig) -> bool:
    height = record.get("implied_height_ft")
    return (height is not None and height < cfg.hard_height_ft) or (
        record.get("near_board_dist_ft") is not None and record["near_board_dist_ft"] < cfg.hard_board_ft
    )


def sample_weights(records: list[dict], cfg: XyDatasetConfig) -> np.ndarray:
    weights = []
    for r in records:
        w = cfg.hard_stratum_weight if is_hard_stratum(r, cfg) else 1.0
        if cfg.goalie_weight != 1.0 and r.get("is_goalie"):
            w = max(w, cfg.goalie_weight)
        if cfg.fallen_weight != 1.0 and (r.get("bbox_aspect") or 0.0) >= 1.0:
            w = max(w, cfg.fallen_weight)
        weights.append(w)
    return np.asarray(weights, dtype=np.float64)


@lru_cache(maxsize=64)
def _load_image(path: str) -> np.ndarray | None:
    return cv2.imread(path)  # BGR uint8; anchors repeat ~10× so cache per worker


def default_window(bbox: tuple[float, float, float, float], cfg: XyDatasetConfig) -> tuple[float, float, float, float]:
    """(left, top, right, bottom) crop window: bbox expanded per config."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    box_w, box_h = x2 - x1, y2 - y1
    return (
        x1 - cfg.expand_lateral * box_w,
        y1 - cfg.expand_up * box_h,
        x2 + cfg.expand_lateral * box_w,
        y2 + cfg.expand_down * box_h,
    )


def build_input_tensor(
    image_bgr: np.ndarray,
    bbox: list[float] | tuple[float, float, float, float],
    cfg: XyDatasetConfig,
    *,
    window: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """[4, CROP_HEIGHT, CROP_WIDTH] float32 (RGB + subject mask), no augmentation.

    The single input-building path shared by training (which augments on top)
    and production inference — any divergence here is train/serve skew.
    """
    left, top, right, bottom = window if window is not None else default_window(bbox, cfg)
    canvas, mask = _cut(image_bgr, left, top, right, bottom, bbox)
    crop = canvas.astype(np.float32) / 255.0
    return np.ascontiguousarray(np.concatenate([crop[..., ::-1].transpose(2, 0, 1), mask[None]], axis=0))


def build_scalars(
    bbox: list[float] | tuple[float, float, float, float],
    image_width: int,
    image_height: int,
    px_per_ft: float,
) -> np.ndarray:
    x1, y1, x2, y2 = (float(v) for v in bbox)
    return np.asarray(
        [
            float(px_per_ft) / 10.0,
            (y2 - y1) / max(image_height, 1),
            (x1 + x2) / 2.0 / max(image_width, 1),
            (y1 + y2) / 2.0 / max(image_height, 1),
        ],
        dtype=np.float32,
    )


def _cut(
    image: np.ndarray,
    left: float,
    top: float,
    right: float,
    bottom: float,
    bbox: list[float] | tuple[float, float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Crop with zero padding outside the frame + the subject-bbox mask channel."""
    img_h, img_w = image.shape[:2]
    left_i, top_i = int(np.floor(left)), int(np.floor(top))
    right_i, bottom_i = int(np.ceil(right)), int(np.ceil(bottom))
    width, height = max(right_i - left_i, 8), max(bottom_i - top_i, 8)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    src_x1, src_y1 = max(left_i, 0), max(top_i, 0)
    src_x2, src_y2 = min(right_i, img_w), min(bottom_i, img_h)
    if src_x2 > src_x1 and src_y2 > src_y1:
        canvas[src_y1 - top_i : src_y2 - top_i, src_x1 - left_i : src_x2 - left_i] = image[
            src_y1:src_y2, src_x1:src_x2
        ]
    mask = np.zeros((height, width), dtype=np.float32)
    bx1, by1, bx2, by2 = bbox
    mask_x1 = int(np.clip(bx1 - left_i, 0, width))
    mask_x2 = int(np.clip(bx2 - left_i, 0, width))
    mask_y1 = int(np.clip(by1 - top_i, 0, height))
    mask_y2 = int(np.clip(by2 - top_i, 0, height))
    mask[mask_y1:mask_y2, mask_x1:mask_x2] = 1.0
    canvas = cv2.resize(canvas, (CROP_WIDTH, CROP_HEIGHT), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (CROP_WIDTH, CROP_HEIGHT), interpolation=cv2.INTER_NEAREST)
    return canvas, mask


class XyCropDataset(Dataset):
    def __init__(self, records: list[dict], cfg: XyDatasetConfig | None = None, train: bool = True):
        self.cfg = cfg or XyDatasetConfig()
        self.records = [r for r in records if usable_record(r, self.cfg)]
        self.train = train

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        cfg = self.cfg
        record = self.records[index]
        rng = np.random.default_rng(None if self.train else index)
        image = _load_image(record["image_path"])
        if image is None:
            raise FileNotFoundError(record["image_path"])
        img_h, img_w = image.shape[:2]
        x1, y1, x2, y2 = (float(v) for v in record["bbox"])
        box_h = y2 - y1

        left, top, right, bottom = default_window(record["bbox"], cfg)
        if self.train and cfg.jitter_frac > 0:
            span_w, span_h = right - left, bottom - top
            left += rng.uniform(-cfg.jitter_frac, cfg.jitter_frac) * span_w
            right += rng.uniform(-cfg.jitter_frac, cfg.jitter_frac) * span_w
            top += rng.uniform(-cfg.jitter_frac, cfg.jitter_frac) * span_h
            bottom += rng.uniform(-cfg.jitter_frac, cfg.jitter_frac) * span_h

        tensor = build_input_tensor(image, record["bbox"], cfg, window=(left, top, right, bottom))
        flip = self.train and rng.random() < cfg.flip_prob
        if flip:
            tensor = np.ascontiguousarray(tensor[:, :, ::-1])
        if self.train and cfg.color_jitter > 0:
            tensor[:3] = np.clip(tensor[:3] * rng.uniform(1 - cfg.color_jitter, 1 + cfg.color_jitter), 0.0, 1.0)

        foot_u, foot_v = record["foot_uv"]
        target_u, target_v = record["target_uv"]
        du = (target_u - foot_u) / box_h
        dv = (target_v - foot_v) / box_h
        if flip:
            du = -du

        px_per_ft = float(record.get("px_per_ft") or 6.0)
        if cfg.scalar_version == SCALAR_VERSION_V2 and record.get("scalars_v2") is not None:
            scalars = np.asarray(record["scalars_v2"], dtype=np.float32)
        else:
            scalars = build_scalars(record["bbox"], img_w, img_h, px_per_ft)
        if flip:
            scalars = flip_scalars_horizontal(scalars, cfg.scalar_version)
        return {
            "image": torch.from_numpy(tensor),
            "scalars": torch.from_numpy(scalars),
            "target": torch.tensor([du, dv], dtype=torch.float32),
            "bbox_height_px": torch.tensor(box_h, dtype=torch.float32),
            "px_per_ft": torch.tensor(px_per_ft, dtype=torch.float32),
            "is_hard": torch.tensor(is_hard_stratum(record, cfg)),
        }
