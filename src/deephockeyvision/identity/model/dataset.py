"""Torch dataset over the packed crop shards (identity.crop_dataset).

Windows-safe: the underlying ``CropReader`` holds open file handles, which do
not survive DataLoader worker spawn — each worker lazily opens its own reader
on first use.

Input geometry: letterbox to 128(w) x 256(h) on grey padding. Augmentation is
photometric plus mild scale/translate jitter. **No horizontal flip** — it
mirrors digits and would poison the number head.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from deephockeyvision.identity.crop_reader import CropReader

INPUT_W, INPUT_H = 128, 256
PAD_VALUE = 114
# ImageNet stats (timm pretrained backbones).
_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class AugmentConfig:
    scale_jitter: float = 0.12
    translate_frac: float = 0.06
    brightness: float = 0.25
    contrast: float = 0.25
    hue_deg: float = 6.0
    saturation: float = 0.25
    gamma: float = 0.2
    noise_std: float = 4.0
    blur_prob: float = 0.15


def letterbox(image: np.ndarray, width: int = INPUT_W, height: int = INPUT_H) -> np.ndarray:
    scale = min(width / image.shape[1], height / image.shape[0])
    new_w, new_h = max(1, int(round(image.shape[1] * scale))), max(1, int(round(image.shape[0] * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.full((height, width, 3), PAD_VALUE, dtype=np.uint8)
    x0, y0 = (width - new_w) // 2, (height - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def _augment(image: np.ndarray, rng: np.random.Generator, cfg: AugmentConfig) -> np.ndarray:
    h, w = image.shape[:2]
    # Scale + translate jitter via a crop of the (already margined) crop.
    scale = 1.0 + rng.uniform(-cfg.scale_jitter, cfg.scale_jitter)
    tx = rng.uniform(-cfg.translate_frac, cfg.translate_frac) * w
    ty = rng.uniform(-cfg.translate_frac, cfg.translate_frac) * h
    matrix = np.asarray([[scale, 0, tx + (1 - scale) * w / 2], [0, scale, ty + (1 - scale) * h / 2]], dtype=np.float32)
    image = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=(PAD_VALUE,) * 3)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-cfg.hue_deg, cfg.hue_deg)) % 180
    hsv[..., 1] *= 1.0 + rng.uniform(-cfg.saturation, cfg.saturation)
    hsv[..., 2] *= 1.0 + rng.uniform(-cfg.brightness, cfg.brightness)
    image = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)

    if cfg.contrast:
        alpha = 1.0 + rng.uniform(-cfg.contrast, cfg.contrast)
        image = np.clip((image.astype(np.float32) - 127.5) * alpha + 127.5, 0, 255).astype(np.uint8)
    if cfg.gamma:
        gamma = 1.0 + rng.uniform(-cfg.gamma, cfg.gamma)
        lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
        image = lut[image]
    if cfg.noise_std:
        image = np.clip(
            image.astype(np.float32) + rng.normal(0, cfg.noise_std, image.shape).astype(np.float32), 0, 255
        ).astype(np.uint8)
    if cfg.blur_prob and rng.random() < cfg.blur_prob:
        image = cv2.GaussianBlur(image, (3, 3), 0)
    return image


def to_tensor(image_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - _MEAN) / _STD
    return torch.from_numpy(rgb.transpose(2, 0, 1))


class IdentityCropDataset(Dataset):
    """split: 0 = train (augmented), 1 = val (letterbox only)."""

    def __init__(
        self,
        root: str | Path,
        split: int,
        augment: AugmentConfig | None = None,
        keep_teams: set[int] | None = None,
        player_id_to_index: dict | None = None,
        exclude_numbers: frozenset[int] | None = None,
        only_numbers: frozenset[int] | None = None,
    ):
        self.root = str(root)
        self.split = split
        self.augment_cfg = augment if augment is not None else (AugmentConfig() if split == 0 else None)
        reader = CropReader(self.root)
        # Player crops need a sweater; non-player crops (team_side 2/3/4 = ref/other/
        # camera) carry sweater == -1 and train only the team head (losses mask
        # the rest). ``keep_teams`` lets the caller restrict classes — e.g. the
        # a player-only pack passes {0,1} to drop its circular legacy-veto 2/3.
        is_player = (reader.index["team_side"] <= 1) & (reader.index["sweater"] >= 0)
        is_nonplayer = (reader.index["team_side"] >= 2) & (reader.index["team_side"] <= 4)
        valid = (reader.index["split"] == split) & (is_player | is_nonplayer)
        if keep_teams is not None:
            valid = valid & np.isin(reader.index["team_side"], list(keep_teams))
        # Number folds (model.number_folds): drop, or keep only, the player
        # crops wearing the given sweater numbers. Non-player crops are kept
        # by ``exclude_numbers`` (they carry no number) and dropped by
        # ``only_numbers``.
        if exclude_numbers:
            valid = valid & ~np.isin(reader.index["sweater"], list(exclude_numbers))
        if only_numbers is not None:
            valid = valid & is_player & np.isin(reader.index["sweater"], list(only_numbers))
        self.indices = np.nonzero(valid)[0].astype(np.int64)
        # Labels are small: keep them in the parent process; JPEGs load lazily.
        self.sweater = reader.index["sweater"][self.indices].astype(np.int64)
        self.team = reader.index["team_side"][self.indices].astype(np.int64)
        self.position = reader.index["position"][self.indices].astype(np.int64)
        player_ids = reader.index["player_id"]
        # Multi-root (mixed-season) training passes a shared UNION map so the
        # ArcFace player classes agree across datasets; default is this root's
        # own meta order (single-root behavior, unchanged).
        if player_id_to_index is None:
            id_map = {pid: i for i, pid in enumerate(reader.meta["player_ids"])}
            self.num_players = len(reader.meta["player_ids"])
        else:
            id_map = {int(k): int(v) for k, v in player_id_to_index.items()}
            self.num_players = (max(id_map.values()) + 1) if id_map else 0
        self.player_index = np.asarray(
            [id_map.get(int(p), -1) for p in player_ids[self.indices]], dtype=np.int64
        )
        reader.close()
        self._reader: CropReader | None = None
        self._rng: np.random.Generator | None = None

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict:
        if self._reader is None:  # per-worker lazy open (spawn-safe)
            cv2.setNumThreads(0)  # oversubscription makes cv2 throw on Windows
            self._reader = CropReader(self.root)
            self._rng = np.random.default_rng(torch.initial_seed() % (2**32))
        image = self._reader.image(int(self.indices[i]))
        if self.augment_cfg is not None:
            image = _augment(image, self._rng, self.augment_cfg)
        image = letterbox(image)
        return {
            "image": to_tensor(image),
            "sweater": int(self.sweater[i]),
            "team": int(self.team[i]),
            "position": int(self.position[i]),
            "player_index": int(self.player_index[i]),
        }
