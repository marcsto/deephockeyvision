"""Streaming DINOv2-Small-Reg4 player-crop visual encoder for EntityPuck inference.

Projects each tracked skater's 3D skates (z=0) and helmet (z=-72 in) through the
smoothed pinhole camera to extract scale-normalized native-resolution crops
covering head/gaze, torso, and full stick reach on both sides.

Supports both 5-channel micro-temporal checkpoints (``RGB(t)`` plus signed
grayscale motion deltas ``t - 33ms`` and ``t + 33ms``, production default) and
legacy 3-channel RGB checkpoints.

Each 196x196 crop (14x14 patches) is pooled into 4 semantic regions:
  [CLS (384), HEAD/GAZE (384), STICK_LEFT (384), STICK_RIGHT (384)] = 1536-d.

Uses a single background decode/crop thread feeding a bounded queue to the GPU
consumer so CPU video decode overlaps GPU inference while keeping peak memory
around ~1 GB on full-game 1080p streams.
"""

from __future__ import annotations

import bisect
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os
import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn

from deephockeyvision.model_registry import path as model_path
from deephockeyvision.puck.camera_interp import BatchCameraSource
from deephockeyvision.puck_entity.features import MAX_PLAYERS
from deephockeyvision.rink.projection import intrinsics_from_fov, look_at_rotation
from deephockeyvision.tracking.camera_validity import CameraValidity

BACKBONE_NAME = "vit_small_patch14_reg4_dinov2.lvd142m"
PRODUCTION_VISUAL_BACKBONE_FILE = "puck_entity/hockey_dinov2s_motion_merged.pt"
VISUAL_BACKBONE_ID = "hockey_dinov2s_motion_v1"
CROP_SIZE = 196
GRID_SIDE = 14
VIS_DIM = 4 * 384  # 1536

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

# Promoted 2026-12-12 (Tier A auto-promote, shared with production_goal_run):
# Apple Silicon MPS fp16 autocast, per-frame camera matrix reuse, patch-level
# BGR->RGB/Gray conversion, multi-threaded crop encoding overlapped with video
# decode, and pinned H2D transfers (HOCKEYVISION_FAST_VISUAL=0 rolls back).
DEFAULT_FAST_VISUAL = True
_FAST_VISUAL_ENV = "HOCKEYVISION_FAST_VISUAL"


def fast_visual_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether fast streaming visual extraction is active."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_FAST_VISUAL_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_FAST_VISUAL)


@lru_cache(maxsize=1)
def _visual_crop_pool() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=4, thread_name_prefix="vis-crop")


def _camera_mats(cam_entry: Any, nat_w: int, nat_h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cp = cam_entry.camera
    C = np.asarray(cp.center_xyz, dtype=np.float64)
    R = look_at_rotation(C, cp.target_xy, up=(0.0, 0.0, 1.0), roll_deg=cp.roll_deg)
    K = intrinsics_from_fov(cp.fov_deg, nat_w, nat_h)
    return C, R, K


def project_player_crop_box_from_mats(
    C: np.ndarray,
    R: np.ndarray,
    K: np.ndarray,
    x_in: float,
    y_in: float,
    nat_w: int,
    nat_h: int,
) -> tuple[int, int, int, int] | None:
    """Same as ``project_player_crop_box`` using precomputed ``(C, R, K)``."""
    p_foot = R @ (np.array([x_in, y_in, 0.0], dtype=np.float64) - C)
    p_head = R @ (np.array([x_in, y_in, -72.0], dtype=np.float64) - C)
    if p_foot[2] <= 1.0 or p_head[2] <= 1.0:
        return None
    uv_f = (K @ p_foot)[:2] / p_foot[2]
    uv_h = (K @ p_head)[:2] / p_head[2]
    uf, vf = float(uv_f[0]), float(uv_f[1])
    uh, vh = float(uv_h[0]), float(uv_h[1])

    scale = max(1.0, float(nat_h) / 720.0)
    if (
        uf < -30.0 * scale
        or uf > nat_w + 30.0 * scale
        or vf < -20.0 * scale
        or vf > nat_h + 40.0 * scale
    ):
        return None

    h_px = max(24.0 * scale, min(260.0 * scale, vf - vh))
    u_mid = 0.5 * (uf + uh)
    y0 = int(round(vh - 0.15 * h_px))
    y1 = int(round(vf + 0.30 * h_px))
    half_w = 0.90 * h_px
    x0 = int(round(u_mid - half_w))
    x1 = int(round(u_mid + half_w))

    ix0, iy0 = max(0, x0), max(0, y0)
    ix1, iy1 = min(nat_w, x1), min(nat_h, y1)
    min_ov = int(round(16.0 * scale))
    if (ix1 - ix0) < min_ov or (iy1 - iy0) < min_ov:
        return None
    return (x0, y0, x1, y1)


def project_player_crop_box(
    cam_entry: Any,
    x_in: float,
    y_in: float,
    nat_w: int,
    nat_h: int,
) -> tuple[int, int, int, int] | None:
    """Return expanded native-res crop box ``(x0, y0, x1, y1)`` covering head,
    torso, and full stick reach on both sides, or None if off-frame.

    Resolution-scaled relative to 720p so 720p clips match training bit-for-bit
    while 1080p full-game streams never clip near-boards players.
    """
    C, R, K = _camera_mats(cam_entry, nat_w, nat_h)
    return project_player_crop_box_from_mats(C, R, K, x_in, y_in, nat_w, nat_h)


def crop_with_pad(frame_rgb: np.ndarray, box: tuple[int, int, int, int], size: int = CROP_SIZE) -> np.ndarray:
    """Crop ``box`` from ``frame_rgb`` with edge-replication padding and resize."""
    H, W = frame_rgb.shape[:2]
    x0, y0, x1, y1 = box
    pl = max(0, -x0)
    pt = max(0, -y0)
    pr = max(0, x1 - W)
    pb = max(0, y1 - H)
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(W, x1), min(H, y1)
    patch = frame_rgb[cy0:cy1, cx0:cx1]
    if pl or pt or pr or pb:
        patch = cv2.copyMakeBorder(patch, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
    return cv2.resize(patch, (size, size), interpolation=cv2.INTER_LINEAR)


def encode_motion_crop_u8(
    rgb_cur: np.ndarray,
    gray_prev: np.ndarray | None,
    gray_cur: np.ndarray,
    gray_next: np.ndarray | None,
    box: tuple[int, int, int, int],
    size: int = CROP_SIZE,
) -> np.ndarray:
    """Build a ``(size, size, 5)`` uint8 micro-temporal crop aligned to ``box`` at ``t``.

    Channels 0..2: RGB at ``t``.
    Channel 3: ``128 + 0.5 * (gray(t) - gray(t - dt))`` (uint8).
    Channel 4: ``128 + 0.5 * (gray(t + dt) - gray(t))`` (uint8).
    """
    out = np.empty((size, size, 5), dtype=np.uint8)
    out[..., :3] = crop_with_pad(rgb_cur, box, size)
    g_c = crop_with_pad(gray_cur, box, size).astype(np.int16)
    if gray_prev is not None:
        g_p = crop_with_pad(gray_prev, box, size).astype(np.int16)
        out[..., 3] = np.clip(128 + ((g_c - g_p) >> 1), 0, 255).astype(np.uint8)
    else:
        out[..., 3] = 128
    if gray_next is not None:
        g_n = crop_with_pad(gray_next, box, size).astype(np.int16)
        out[..., 4] = np.clip(128 + ((g_n - g_c) >> 1), 0, 255).astype(np.uint8)
    else:
        out[..., 4] = 128
    return out


def _crop_bgr_patch(
    frame_bgr: np.ndarray, box: tuple[int, int, int, int]
) -> tuple[np.ndarray, int, int, int, int]:
    H, W = frame_bgr.shape[:2]
    x0, y0, x1, y1 = box
    pl = max(0, -x0)
    pt = max(0, -y0)
    pr = max(0, x1 - W)
    pb = max(0, y1 - H)
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(W, x1), min(H, y1)
    return frame_bgr[cy0:cy1, cx0:cx1], pt, pb, pl, pr


def _pad_and_resize(patch: np.ndarray, pt: int, pb: int, pl: int, pr: int, size: int) -> np.ndarray:
    if pl or pt or pr or pb:
        patch = cv2.copyMakeBorder(patch, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
    return cv2.resize(patch, (size, size), interpolation=cv2.INTER_LINEAR)


def crop_rgb_from_bgr_u8(
    bgr_cur: np.ndarray, box: tuple[int, int, int, int], size: int = CROP_SIZE
) -> np.ndarray:
    """Patch-level BGR->RGB equivalent to ``crop_with_pad(cvtColor(bgr, BGR2RGB), box)``."""
    patch, pt, pb, pl, pr = _crop_bgr_patch(bgr_cur, box)
    return _pad_and_resize(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB), pt, pb, pl, pr, size)


def encode_motion_crop_from_bgr_u8(
    bgr_cur: np.ndarray,
    bgr_prev: np.ndarray | None,
    bgr_next: np.ndarray | None,
    box: tuple[int, int, int, int],
    size: int = CROP_SIZE,
) -> np.ndarray:
    """Bit-identical patch-level equivalent of ``encode_motion_crop_u8`` operating directly
    on BGR frames without full-frame ``BGR->RGB`` or ``BGR->GRAY`` conversions."""
    out = np.empty((size, size, 5), dtype=np.uint8)
    patch_c, pt, pb, pl, pr = _crop_bgr_patch(bgr_cur, box)
    out[..., :3] = _pad_and_resize(cv2.cvtColor(patch_c, cv2.COLOR_BGR2RGB), pt, pb, pl, pr, size)
    g_c = _pad_and_resize(cv2.cvtColor(patch_c, cv2.COLOR_BGR2GRAY), pt, pb, pl, pr, size).astype(np.int16)
    if bgr_prev is not None:
        patch_p, pt_p, pb_p, pl_p, pr_p = _crop_bgr_patch(bgr_prev, box)
        g_p = _pad_and_resize(cv2.cvtColor(patch_p, cv2.COLOR_BGR2GRAY), pt_p, pb_p, pl_p, pr_p, size).astype(np.int16)
        out[..., 3] = np.clip(128 + ((g_c - g_p) >> 1), 0, 255).astype(np.uint8)
    else:
        out[..., 3] = 128
    if bgr_next is not None:
        patch_n, pt_n, pb_n, pl_n, pr_n = _crop_bgr_patch(bgr_next, box)
        g_n = _pad_and_resize(cv2.cvtColor(patch_n, cv2.COLOR_BGR2GRAY), pt_n, pb_n, pl_n, pr_n, size).astype(np.int16)
        out[..., 4] = np.clip(128 + ((g_n - g_c) >> 1), 0, 255).astype(np.uint8)
    else:
        out[..., 4] = 128
    return out


def _encode_frame_crops_task(
    bgr_cur: np.ndarray,
    bgr_prev: np.ndarray | None,
    bgr_next: np.ndarray | None,
    boxes: list[tuple[int, int, int, int]],
    keys: list[tuple[int, int]],
    is_motion: bool,
    size: int = CROP_SIZE,
) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    if is_motion:
        crops = [encode_motion_crop_from_bgr_u8(bgr_cur, bgr_prev, bgr_next, box, size) for box in boxes]
    else:
        crops = [crop_rgb_from_bgr_u8(bgr_cur, box, size) for box in boxes]
    return crops, keys


def _expand_patch_embed_in_chans(backbone: nn.Module, in_chans: int) -> None:
    """Resize ``backbone.patch_embed.proj`` input channels before loading a multi-channel checkpoint."""
    old: nn.Conv2d = backbone.patch_embed.proj
    if int(old.in_channels) == int(in_chans):
        return
    new = nn.Conv2d(
        int(in_chans),
        old.out_channels,
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        dilation=old.dilation,
        groups=old.groups,
        bias=old.bias is not None,
    )
    backbone.patch_embed.proj = new
    backbone.patch_embed.in_chans = int(in_chans)


@dataclass
class SegmentVisualStore:
    """Compact sparse store of float16 1536-d visual embeddings for one segment."""

    feats_fp16: np.ndarray               # (M, 1536) float16
    time_to_idx: dict[int, int]          # round(t * 1000) -> frame idx
    lookup: dict[tuple[int, int], int]   # (frame_idx, track_id) -> row in feats_fp16
    n_crops: int = 0
    n_frames: int = 0

    def fill_window(self, win: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        """Populate ``(player_vis [T, MAX_PLAYERS, 1536], player_vis_valid [T, MAX_PLAYERS])``."""
        T = int(win["T"])
        K_act = int(win["K_act"])
        tids = win["track_ids"]
        vts = win["video_times"]
        pres = win["player_present"]

        vis = np.zeros((T, MAX_PLAYERS, VIS_DIM), dtype=np.float32)
        valid = np.zeros((T, MAX_PLAYERS), dtype=bool)
        if self.n_crops == 0:
            return vis, valid

        for t_i in range(T):
            t_ms = int(round(float(vts[t_i]) * 1000.0))
            f_idx = self.time_to_idx.get(t_ms)
            if f_idx is None:
                # Allow +/- 2 ms float rounding tolerance
                for d_ms in (-1, 1, -2, 2):
                    f_idx = self.time_to_idx.get(t_ms + d_ms)
                    if f_idx is not None:
                        break
            if f_idx is None:
                continue
            for k in range(K_act):
                if not bool(pres[t_i, k]):
                    continue
                row = self.lookup.get((f_idx, int(tids[k])))
                if row is not None:
                    vis[t_i, k] = self.feats_fp16[row].astype(np.float32)
                    valid[t_i, k] = True
        return vis, valid


def _amp_dtype_for_device(device: torch.device, *, fast: bool | None = None) -> torch.dtype | None:
    if device.type == "cuda":
        from deephockeyvision.device import pascal_native_fp32_enabled

        major, _minor = torch.cuda.get_device_capability(device)
        if major >= 8:
            # Ampere+ (SM >= 8.0) has native bf16.
            return torch.bfloat16
        if major < 7 and fast_visual_enabled(fast) and pascal_native_fp32_enabled():
            # Pascal (SM 6.x) runs fp16 at 1/64 FP32 rate; disable autocast for native FP32.
            return None
        return torch.float16
    if device.type == "mps" and fast_visual_enabled(fast):
        # Apple Silicon MPS has native fast fp16 execution.
        return torch.float16
    return None


class HockeySpatialRegionPool(nn.Module):
    """Learned 3-region attention pooling over the 14x14 patch grid + CLS token."""

    def __init__(self, embed_dim: int = 384, grid_side: int = GRID_SIDE) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.grid_side = int(grid_side)
        self.n_patches = self.grid_side * self.grid_side
        self.scorer = nn.Linear(self.embed_dim, 3)
        nn.init.zeros_(self.scorer.weight)
        nn.init.zeros_(self.scorer.bias)
        prior = torch.full((3, self.grid_side, self.grid_side), -4.5, dtype=torch.float32)
        prior[0, 0:5, 3:11] = 0.0
        prior[1, 8:14, 0:7] = 0.0
        prior[2, 8:14, 7:14] = 0.0
        self.spatial_prior = nn.Parameter(prior.reshape(3, self.n_patches))

    def forward(self, tokens: torch.Tensor, n_prefix: int) -> torch.Tensor:
        cls_tok = tokens[:, 0, :]
        patches = tokens[:, n_prefix:, :]
        logits = self.scorer(patches).transpose(1, 2) + self.spatial_prior.unsqueeze(0)
        attn = torch.softmax(logits.float(), dim=-1).to(patches.dtype)
        pooled = torch.bmm(attn, patches)
        return torch.cat([cls_tok, pooled[:, 0], pooled[:, 1], pooled[:, 2]], dim=-1)


class StreamingDinoV2Extractor:
    """Reusable streaming DINOv2-Small-Reg4 visual feature extractor.

    Defaults to the 5-channel micro-temporal hockey-fine-tuned merged checkpoint
    registered in ``model_registry`` (``hockey_dinov2s_motion_merged.pt``) with
    learned 3-region spatial attention pooling; automatically supports legacy
    3-channel checkpoints or ``use_frozen_base=True``.
    """

    def __init__(
        self,
        device: torch.device,
        *,
        batch_size: int = 128,
        checkpoint: Path | str | None = None,
        use_frozen_base: bool = False,
        fast: bool | None = None,
    ) -> None:
        import timm

        self.device = device
        self.fast = fast
        self.batch_size = int(batch_size)
        self.amp_dtype = _amp_dtype_for_device(device, fast=fast)
        self.pool: HockeySpatialRegionPool | None = None
        self.in_chans: int = 3

        if use_frozen_base:
            self.backbone_id = BACKBONE_NAME
            self.model = (
                timm.create_model(
                    BACKBONE_NAME,
                    pretrained=True,
                    num_classes=0,
                    img_size=CROP_SIZE,
                    dynamic_img_size=False,
                )
                .to(device)
                .eval()
            )
            self.n_prefix = int(getattr(self.model, "num_prefix_tokens", 5))
        else:
            from deephockeyvision.model_io import load_checkpoint

            ckpt_path = Path(checkpoint) if checkpoint is not None else model_path(PRODUCTION_VISUAL_BACKBONE_FILE)
            ck = load_checkpoint(ckpt_path, map_location="cpu")
            self.backbone_id = str(ck.get("version") or VISUAL_BACKBONE_ID)
            bname = str(ck.get("backbone_name") or BACKBONE_NAME)
            csize = int(ck.get("crop_size") or CROP_SIZE)
            self.in_chans = int(ck.get("in_chans") or 3)
            self.model = timm.create_model(
                bname,
                pretrained=False,
                num_classes=0,
                img_size=csize,
                dynamic_img_size=False,
            )
            if self.in_chans != 3:
                _expand_patch_embed_in_chans(self.model, self.in_chans)
            self.model.load_state_dict(ck["backbone_state_dict"], strict=True)
            self.model = self.model.to(device).eval()
            self.n_prefix = int(ck.get("n_prefix") or getattr(self.model, "num_prefix_tokens", 5))
            if "pool_state_dict" in ck:
                pool = HockeySpatialRegionPool(embed_dim=384, grid_side=GRID_SIDE)
                pool.load_state_dict(ck["pool_state_dict"], strict=True)
                self.pool = pool.to(device).eval()

        self.mean = torch.from_numpy(IMAGENET_MEAN).to(device)
        self.std = torch.from_numpy(IMAGENET_STD).to(device)

    @torch.no_grad()
    def _encode_batch_u8(self, batch_u8: np.ndarray) -> np.ndarray:
        """Encode ``(B, 196, 196, C)`` uint8 crops (``C=3`` or ``5``) -> ``(B, 1536)`` float16."""
        t_cpu = torch.from_numpy(batch_u8)
        if self.device.type == "cuda" and fast_visual_enabled(self.fast) and not t_cpu.is_pinned():
            t_cpu = t_cpu.pin_memory()
        x = t_cpu.to(self.device, non_blocking=(self.device.type == "cuda"))
        x = x.permute(0, 3, 1, 2).float()
        if self.in_chans == 5:
            rgb = (x[:, :3].div_(255.0) - self.mean) / self.std
            diff = (x[:, 3:5] - 128.0) / 32.0
            x = torch.cat([rgb, diff], dim=1)
        else:
            x = (x.div_(255.0) - self.mean) / self.std
        if self.amp_dtype is not None:
            with torch.amp.autocast(self.device.type, dtype=self.amp_dtype):
                tokens = self.model.forward_features(x)
                feat = self._pool_tokens(tokens)
        else:
            tokens = self.model.forward_features(x)
            feat = self._pool_tokens(tokens)
        return feat.float().cpu().numpy().astype(np.float16)

    def _pool_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.pool is not None:
            return self.pool(tokens, self.n_prefix)
        cls_tok = tokens[:, 0, :]
        patch = tokens[:, self.n_prefix :, :].reshape(-1, GRID_SIDE, GRID_SIDE, 384)
        head = patch[:, 0:5, 3:11, :].mean(dim=(1, 2))
        stick_l = patch[:, 8:14, 0:7, :].mean(dim=(1, 2))
        stick_r = patch[:, 8:14, 7:14, :].mean(dim=(1, 2))
        return torch.cat([cls_tok, head, stick_l, stick_r], dim=-1)

    def extract_segment(
        self,
        *,
        video_path: Path,
        tdoc: dict[str, Any],
        cam_source: BatchCameraSource,
        video_times: np.ndarray,
        validity: CameraValidity | None = None,
        cap: cv2.VideoCapture | None = None,
        cap_pos: list[int] | None = None,
    ) -> SegmentVisualStore:
        """Stream video frames for ``video_times`` and encode all visible player crops.

        If ``cap`` (an already-open ``cv2.VideoCapture``) and ``cap_pos`` (1-element
        list holding its current frame index) are passed, the capture is reused across
        segments without reopening the file.
        """
        T = int(len(video_times))
        time_to_idx = {int(round(float(video_times[i]) * 1000.0)): i for i in range(T)}
        if T == 0:
            return SegmentVisualStore(np.zeros((0, VIS_DIM), dtype=np.float16), time_to_idx, {}, 0, 0)

        if validity is None:
            validity = CameraValidity(tdoc)

        # Build sorted track series (track_id, ts, xs, ys) for all skater/goalie tracks
        t_v0 = float(video_times[0]) - 0.15
        t_v1 = float(video_times[-1]) + 0.15
        track_series: list[tuple[int, list[float], list[float], list[float]]] = []
        for tr in tdoc.get("tracks") or []:
            ident = tr.get("identity") or {}
            clf = (tr.get("clf") or {}).get("pred")
            tr_team = tr.get("team")
            side = (
                ident.get("team_side")
                or (tr_team if tr_team in ("home", "away") else None)
                or (clf if clf in ("home", "away") else None)
            )
            if side not in ("home", "away"):
                continue
            tid = int(tr.get("track_id", -1))
            pts = [
                (float(f["video_time_sec"]), float(f["x_in"]), float(f["y_in"]))
                for f in (tr.get("frames") or [])
                if f.get("video_time_sec") is not None
                and t_v0 <= float(f["video_time_sec"]) <= t_v1
            ]
            if pts:
                pts.sort(key=lambda r: r[0])
                track_series.append((tid, [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]))

        if not track_series:
            return SegmentVisualStore(np.zeros((0, VIS_DIM), dtype=np.float16), time_to_idx, {}, 0, T)

        own_cap = cap is None
        if own_cap:
            cap = cv2.VideoCapture(str(video_path))
            cap_pos = [0]
        assert cap is not None and cap_pos is not None

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 59.94)
        delta_fi = max(1, int(round(fps / 30.0))) if self.in_chans == 5 else 0
        nat_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        nat_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # Group 10 Hz steps by video frame index
        fi_to_steps: dict[int, list[tuple[int, float]]] = {}
        need_gray_fis: set[int] = set()
        for i in range(T):
            tv = float(video_times[i])
            if validity.blocked_at_time(tv):
                continue
            fi = int(round(tv * fps))
            if fi < 0 or (n_vid > 0 and fi >= n_vid):
                continue
            fi_to_steps.setdefault(fi, []).append((i, tv))
            if delta_fi > 0:
                need_gray_fis.add(fi)
                if fi - delta_fi >= 0:
                    need_gray_fis.add(fi - delta_fi)
                if n_vid <= 0 or (fi + delta_fi) < n_vid:
                    need_gray_fis.add(fi + delta_fi)

        if not fi_to_steps:
            if own_cap:
                cap.release()
            return SegmentVisualStore(np.zeros((0, VIS_DIM), dtype=np.float16), time_to_idx, {}, 0, T)

        want_fis = sorted(need_gray_fis) if delta_fi > 0 else sorted(fi_to_steps)
        # Seek to first needed frame if cap position is unknown, jumping backward, or > 180 frames ahead
        start_fi = want_fis[0]
        if cap_pos[0] < 0 or cap_pos[0] > start_fi or (start_fi - cap_pos[0]) > 180:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_fi)
            cap_pos[0] = start_fi

        use_fast = fast_visual_enabled(self.fast)
        if use_fast:
            from deephockeyvision.puck_entity.features import fast_entity_puck_enabled

            if (
                fast_entity_puck_enabled()
                and len(fi_to_steps) >= 240
                and Path(video_path).is_file()
            ):
                if own_cap:
                    cap.release()
                else:
                    cap_pos[0] = -1
                return self._extract_segment_parallel(
                    video_path=Path(video_path),
                    T=T,
                    time_to_idx=time_to_idx,
                    track_series=track_series,
                    cam_source=cam_source,
                    fi_to_steps=fi_to_steps,
                    delta_fi=delta_fi,
                    nat_w=nat_w,
                    nat_h=nat_h,
                    n_vid=n_vid,
                )
            return self._extract_segment_fast(
                cap=cap,
                cap_pos=cap_pos,
                own_cap=own_cap,
                T=T,
                time_to_idx=time_to_idx,
                track_series=track_series,
                cam_source=cam_source,
                fi_to_steps=fi_to_steps,
                want_fis=want_fis,
                delta_fi=delta_fi,
                nat_w=nat_w,
                nat_h=nat_h,
                n_vid=n_vid,
            )

        q: queue.Queue = queue.Queue(maxsize=4)
        err_holder: list[BaseException] = []

        def _producer() -> None:
            crop_buf: list[np.ndarray] = []
            key_buf: list[tuple[int, int]] = []

            def _emit_target_frame(
                target_fi: int,
                rgb: np.ndarray,
                g_prev: np.ndarray | None,
                g_cur: np.ndarray | None,
                g_next: np.ndarray | None,
            ) -> None:
                cam = cam_source.camera_at_frame(target_fi, nat_w, nat_h)
                if cam is None:
                    return
                for step_i, tv in fi_to_steps[target_fi]:
                    for tid, ts_l, xs_l, ys_l in track_series:
                        j = bisect.bisect_left(ts_l, tv)
                        best_idx = None
                        best_d = 0.08
                        for idx in (j - 1, j):
                            if 0 <= idx < len(ts_l):
                                d = abs(ts_l[idx] - tv)
                                if d < best_d:
                                    best_d = d
                                    best_idx = idx
                        if best_idx is None:
                            continue
                        box = project_player_crop_box(cam, xs_l[best_idx], ys_l[best_idx], nat_w, nat_h)
                        if box is None:
                            continue
                        if delta_fi > 0 and g_cur is not None:
                            crop = encode_motion_crop_u8(rgb, g_prev, g_cur, g_next, box, CROP_SIZE)
                        else:
                            crop = crop_with_pad(rgb, box, CROP_SIZE)
                        crop_buf.append(crop)
                        key_buf.append((step_i, tid))
                        if len(crop_buf) >= self.batch_size:
                            q.put((np.stack(crop_buf, axis=0), list(key_buf)))
                            crop_buf.clear()
                            key_buf.clear()

            try:
                cur_fi = cap_pos[0]
                if delta_fi == 0:
                    for want_fi in want_fis:
                        while cur_fi < want_fi:
                            if not cap.grab():
                                cur_fi = want_fi + 1
                                break
                            cur_fi += 1
                        if cur_fi != want_fi:
                            break
                        ok, bgr = cap.read()
                        cur_fi += 1
                        if not ok or bgr is None:
                            break
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        _emit_target_frame(want_fi, rgb, None, None, None)
                else:
                    gray_cache: dict[int, np.ndarray] = {}
                    rgb_pending: dict[int, np.ndarray] = {}
                    pending_targets: deque[int] = deque()

                    def _flush_ready(latest_fi: int, *, force_all: bool = False) -> None:
                        while pending_targets:
                            t_fi = pending_targets[0]
                            at_eof = (n_vid > 0 and (t_fi + delta_fi) >= n_vid)
                            if not force_all and not at_eof and (t_fi + delta_fi) > latest_fi:
                                break
                            pending_targets.popleft()
                            rgb_t = rgb_pending.pop(t_fi)
                            g_c = gray_cache[t_fi]
                            g_p = gray_cache.get(t_fi - delta_fi)
                            g_n = gray_cache.get(t_fi + delta_fi)
                            _emit_target_frame(t_fi, rgb_t, g_p, g_c, g_n)
                        min_keep = (pending_targets[0] - delta_fi) if pending_targets else (latest_fi - delta_fi)
                        for k_old in [k for k in gray_cache if k < min_keep]:
                            gray_cache.pop(k_old, None)

                    for want_fi in want_fis:
                        while cur_fi < want_fi:
                            if not cap.grab():
                                cur_fi = want_fi + 1
                                break
                            cur_fi += 1
                        if cur_fi != want_fi:
                            break
                        ok, bgr = cap.read()
                        cur_fi += 1
                        if not ok or bgr is None:
                            break
                        gray_cache[want_fi] = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                        if want_fi in fi_to_steps:
                            rgb_pending[want_fi] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                            pending_targets.append(want_fi)
                        _flush_ready(want_fi)
                    _flush_ready(cur_fi, force_all=True)

                cap_pos[0] = cur_fi
                if crop_buf:
                    q.put((np.stack(crop_buf, axis=0), list(key_buf)))
                    crop_buf.clear()
                    key_buf.clear()
            except BaseException as exc:  # noqa: BLE001
                err_holder.append(exc)
            finally:
                q.put(None)

        th = threading.Thread(target=_producer, daemon=True)
        th.start()

        feat_chunks: list[np.ndarray] = []
        lookup: dict[tuple[int, int], int] = {}
        offset = 0
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                arr_u8, keys = item
                feats = self._encode_batch_u8(arr_u8)
                feat_chunks.append(feats)
                for k_i, key in enumerate(keys):
                    lookup[key] = offset + k_i
                offset += len(keys)
        finally:
            th.join()
            if own_cap:
                cap.release()

        if err_holder:
            raise err_holder[0]

        all_feats = (
            np.concatenate(feat_chunks, axis=0)
            if feat_chunks
            else np.zeros((0, VIS_DIM), dtype=np.float16)
        )
        return SegmentVisualStore(
            feats_fp16=all_feats,
            time_to_idx=time_to_idx,
            lookup=lookup,
            n_crops=offset,
            n_frames=T,
        )

    def _extract_segment_fast(
        self,
        *,
        cap: cv2.VideoCapture,
        cap_pos: list[int],
        own_cap: bool,
        T: int,
        time_to_idx: dict[int, int],
        track_series: list[tuple[int, list[float], list[float], list[float]]],
        cam_source: BatchCameraSource,
        fi_to_steps: dict[int, list[tuple[int, float]]],
        want_fis: list[int],
        delta_fi: int,
        nat_w: int,
        nat_h: int,
        n_vid: int,
    ) -> SegmentVisualStore:
        """Decoupled decode -> 4-thread patch-level crop encode -> GPU batch encode.

        Eliminates full-frame BGR->RGB / BGR->GRAY conversions, caches camera
        projection matrices once per target frame, overlaps OpenCV crop prep on
        a 4-thread pool with sequential video decode and GPU inference, and
        produces bit-identical uint8 crops in exact deterministic order.
        """
        fut_q: queue.Queue = queue.Queue(maxsize=8)
        err_holder: list[BaseException] = []
        stop_ev = threading.Event()
        pool = _visual_crop_pool()
        eff_batch = max(self.batch_size, 256) if self.device.type == "cuda" else self.batch_size

        def _collect_frame_boxes(
            target_fi: int,
        ) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int]]]:
            cam = cam_source.camera_at_frame(target_fi, nat_w, nat_h)
            if cam is None:
                return [], []
            C, R, K = _camera_mats(cam, nat_w, nat_h)
            boxes: list[tuple[int, int, int, int]] = []
            keys: list[tuple[int, int]] = []
            for step_i, tv in fi_to_steps[target_fi]:
                for tid, ts_l, xs_l, ys_l in track_series:
                    j = bisect.bisect_left(ts_l, tv)
                    best_idx = None
                    best_d = 0.08
                    for idx in (j - 1, j):
                        if 0 <= idx < len(ts_l):
                            d = abs(ts_l[idx] - tv)
                            if d < best_d:
                                best_d = d
                                best_idx = idx
                    if best_idx is None:
                        continue
                    box = project_player_crop_box_from_mats(
                        C, R, K, xs_l[best_idx], ys_l[best_idx], nat_w, nat_h
                    )
                    if box is None:
                        continue
                    boxes.append(box)
                    keys.append((step_i, tid))
            return boxes, keys

        def _put_future(val: Any) -> bool:
            while not stop_ev.is_set():
                try:
                    fut_q.put(val, timeout=0.25)
                    return True
                except queue.Full:
                    continue
            return False

        def _producer() -> None:
            try:
                cur_fi = cap_pos[0]
                if delta_fi == 0:
                    for want_fi in want_fis:
                        if stop_ev.is_set():
                            return
                        while cur_fi < want_fi:
                            if not cap.grab():
                                cur_fi = want_fi + 1
                                break
                            cur_fi += 1
                        if cur_fi != want_fi:
                            break
                        ok, bgr = cap.read()
                        cur_fi += 1
                        if not ok or bgr is None:
                            break
                        boxes, keys = _collect_frame_boxes(want_fi)
                        if boxes:
                            fut = pool.submit(_encode_frame_crops_task, bgr, None, None, boxes, keys, False, CROP_SIZE)
                            if not _put_future(fut):
                                return
                else:
                    bgr_cache: dict[int, np.ndarray] = {}
                    pending_targets: deque[int] = deque()

                    def _flush_ready(latest_fi: int, *, force_all: bool = False) -> bool:
                        while pending_targets:
                            t_fi = pending_targets[0]
                            at_eof = (n_vid > 0 and (t_fi + delta_fi) >= n_vid)
                            if not force_all and not at_eof and (t_fi + delta_fi) > latest_fi:
                                break
                            pending_targets.popleft()
                            bgr_c = bgr_cache[t_fi]
                            bgr_p = bgr_cache.get(t_fi - delta_fi)
                            bgr_n = bgr_cache.get(t_fi + delta_fi)
                            boxes, keys = _collect_frame_boxes(t_fi)
                            if boxes:
                                fut = pool.submit(
                                    _encode_frame_crops_task, bgr_c, bgr_p, bgr_n, boxes, keys, True, CROP_SIZE
                                )
                                if not _put_future(fut):
                                    return False
                        min_keep = (pending_targets[0] - delta_fi) if pending_targets else (latest_fi - delta_fi)
                        for k_old in [k for k in bgr_cache if k < min_keep]:
                            bgr_cache.pop(k_old, None)
                        return True

                    for want_fi in want_fis:
                        if stop_ev.is_set():
                            return
                        while cur_fi < want_fi:
                            if not cap.grab():
                                cur_fi = want_fi + 1
                                break
                            cur_fi += 1
                        if cur_fi != want_fi:
                            break
                        ok, bgr = cap.read()
                        cur_fi += 1
                        if not ok or bgr is None:
                            break
                        bgr_cache[want_fi] = bgr
                        if want_fi in fi_to_steps:
                            pending_targets.append(want_fi)
                        if not _flush_ready(want_fi):
                            return
                    _flush_ready(cur_fi, force_all=True)
                cap_pos[0] = cur_fi
            except BaseException as exc:  # noqa: BLE001
                err_holder.append(exc)
            finally:
                while True:
                    try:
                        fut_q.put(None, timeout=0.25)
                        break
                    except queue.Full:
                        if stop_ev.is_set():
                            try:
                                fut_q.get_nowait()
                            except queue.Empty:
                                pass

        th = threading.Thread(target=_producer, daemon=True)
        th.start()

        feat_chunks: list[np.ndarray] = []
        lookup: dict[tuple[int, int], int] = {}
        offset = 0
        crop_buf: list[np.ndarray] = []
        key_buf: list[tuple[int, int]] = []

        def _flush_gpu() -> None:
            nonlocal offset
            if not crop_buf:
                return
            arr_u8 = np.stack(crop_buf, axis=0)
            feats = self._encode_batch_u8(arr_u8)
            feat_chunks.append(feats)
            for k_i, key in enumerate(key_buf):
                lookup[key] = offset + k_i
            offset += len(key_buf)
            crop_buf.clear()
            key_buf.clear()

        try:
            while True:
                fut = fut_q.get()
                if fut is None:
                    break
                crops, keys = fut.result()
                for c, k in zip(crops, keys, strict=True):
                    crop_buf.append(c)
                    key_buf.append(k)
                    if len(crop_buf) >= eff_batch:
                        _flush_gpu()
            _flush_gpu()
        except BaseException:
            stop_ev.set()
            raise
        finally:
            th.join()
            if own_cap:
                cap.release()

        if err_holder:
            raise err_holder[0]

        all_feats = (
            np.concatenate(feat_chunks, axis=0)
            if feat_chunks
            else np.zeros((0, VIS_DIM), dtype=np.float16)
        )
        return SegmentVisualStore(
            feats_fp16=all_feats,
            time_to_idx=time_to_idx,
            lookup=lookup,
            n_crops=offset,
            n_frames=T,
        )

    def _extract_segment_parallel(
        self,
        *,
        video_path: Path,
        T: int,
        time_to_idx: dict[int, int],
        track_series: list[tuple[int, list[float], list[float], list[float]]],
        cam_source: BatchCameraSource,
        fi_to_steps: dict[int, list[tuple[int, float]]],
        delta_fi: int,
        nat_w: int,
        nat_h: int,
        n_vid: int,
    ) -> SegmentVisualStore:
        """Parallel chunked VideoCapture decode + in-worker patch crop encode -> single GPU encoder."""
        target_fis = sorted(fi_to_steps)
        n_workers = min(4, max(2, len(target_fis) // 200))
        chunk_sz = (len(target_fis) + n_workers - 1) // n_workers
        chunks = [target_fis[i : i + chunk_sz] for i in range(0, len(target_fis), chunk_sz)]
        n_workers = len(chunks)

        # Precompute camera boxes for all target frames on the main thread (fast & thread-safe).
        boxes_by_fi: dict[int, tuple[list[tuple[int, int, int, int]], list[tuple[int, int]]]] = {}
        for t_fi in target_fis:
            cam = cam_source.camera_at_frame(t_fi, nat_w, nat_h)
            if cam is None:
                continue
            C, R, K = _camera_mats(cam, nat_w, nat_h)
            boxes: list[tuple[int, int, int, int]] = []
            keys: list[tuple[int, int]] = []
            for step_i, tv in fi_to_steps[t_fi]:
                for tid, ts_l, xs_l, ys_l in track_series:
                    j = bisect.bisect_left(ts_l, tv)
                    best_idx = None
                    best_d = 0.08
                    for idx in (j - 1, j):
                        if 0 <= idx < len(ts_l):
                            d = abs(ts_l[idx] - tv)
                            if d < best_d:
                                best_d = d
                                best_idx = idx
                    if best_idx is None:
                        continue
                    box = project_player_crop_box_from_mats(
                        C, R, K, xs_l[best_idx], ys_l[best_idx], nat_w, nat_h
                    )
                    if box is None:
                        continue
                    boxes.append(box)
                    keys.append((step_i, tid))
            if boxes:
                boxes_by_fi[t_fi] = (boxes, keys)

        if not boxes_by_fi:
            return SegmentVisualStore(
                feats_fp16=np.zeros((0, VIS_DIM), dtype=np.float16),
                time_to_idx=time_to_idx,
                lookup={},
                n_crops=0,
                n_frames=T,
            )

        out_q: queue.Queue = queue.Queue(maxsize=max(4, n_workers * 3))
        stop_ev = threading.Event()
        err_holder: list[BaseException] = []
        eff_batch = max(self.batch_size, 256) if self.device.type == "cuda" else self.batch_size

        def _put(item: Any) -> bool:
            while not stop_ev.is_set():
                try:
                    out_q.put(item, timeout=0.25)
                    return True
                except queue.Full:
                    continue
            return False

        def _put_done() -> None:
            while True:
                try:
                    out_q.put(("done", None), timeout=0.25)
                    return
                except queue.Full:
                    if stop_ev.is_set():
                        try:
                            out_q.get_nowait()
                        except queue.Empty:
                            pass

        def _worker(chunk_targets: list[int]) -> None:
            active_targets = [t_fi for t_fi in chunk_targets if t_fi in boxes_by_fi]
            if not active_targets:
                _put_done()
                return
            active_set = set(active_targets)
            if delta_fi > 0:
                need_set: set[int] = set()
                for t_fi in active_targets:
                    need_set.add(t_fi)
                    if t_fi - delta_fi >= 0:
                        need_set.add(t_fi - delta_fi)
                    if n_vid <= 0 or (t_fi + delta_fi) < n_vid:
                        need_set.add(t_fi + delta_fi)
                want = sorted(need_set)
            else:
                want = active_targets

            cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
            try:
                if not cap.isOpened():
                    cap = cv2.VideoCapture(str(video_path))
                if not cap.isOpened():
                    raise RuntimeError(f"could not open {video_path}")
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(want[0]))
                cur_fi = want[0]

                if delta_fi == 0:
                    for w_fi in want:
                        if stop_ev.is_set():
                            return
                        if w_fi - cur_fi > 180:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, float(w_fi))
                            cur_fi = w_fi
                        while cur_fi < w_fi:
                            if not cap.grab():
                                cur_fi = w_fi + 1
                                break
                            cur_fi += 1
                        if cur_fi != w_fi:
                            break
                        ok, bgr = cap.read()
                        cur_fi += 1
                        if not ok or bgr is None:
                            break
                        boxes, keys = boxes_by_fi[w_fi]
                        crops, out_keys = _encode_frame_crops_task(
                            bgr, None, None, boxes, keys, False, CROP_SIZE
                        )
                        if crops and not _put(("crops", (crops, out_keys))):
                            return
                else:
                    bgr_cache: dict[int, np.ndarray] = {}
                    pending: deque[int] = deque()

                    def _flush(latest_fi: int, *, force_all: bool = False) -> bool:
                        while pending:
                            t_fi = pending[0]
                            at_eof = (n_vid > 0 and (t_fi + delta_fi) >= n_vid)
                            if not force_all and not at_eof and (t_fi + delta_fi) > latest_fi:
                                break
                            pending.popleft()
                            bgr_c = bgr_cache[t_fi]
                            bgr_p = bgr_cache.get(t_fi - delta_fi)
                            bgr_n = bgr_cache.get(t_fi + delta_fi)
                            boxes, keys = boxes_by_fi[t_fi]
                            crops, out_keys = _encode_frame_crops_task(
                                bgr_c, bgr_p, bgr_n, boxes, keys, True, CROP_SIZE
                            )
                            if crops and not _put(("crops", (crops, out_keys))):
                                return False
                        min_keep = (pending[0] - delta_fi) if pending else (latest_fi - delta_fi)
                        for k_old in [k for k in bgr_cache if k < min_keep]:
                            bgr_cache.pop(k_old, None)
                        return True

                    for w_fi in want:
                        if stop_ev.is_set():
                            return
                        if w_fi - cur_fi > 180:
                            if not _flush(cur_fi, force_all=True):
                                return
                            bgr_cache.clear()
                            cap.set(cv2.CAP_PROP_POS_FRAMES, float(w_fi))
                            cur_fi = w_fi
                        while cur_fi < w_fi:
                            if not cap.grab():
                                cur_fi = w_fi + 1
                                break
                            cur_fi += 1
                        if cur_fi != w_fi:
                            break
                        ok, bgr = cap.read()
                        cur_fi += 1
                        if not ok or bgr is None:
                            break
                        bgr_cache[w_fi] = bgr
                        if w_fi in active_set:
                            pending.append(w_fi)
                        if not _flush(w_fi):
                            return
                    _flush(cur_fi, force_all=True)
            except BaseException as exc:  # noqa: BLE001
                err_holder.append(exc)
                stop_ev.set()
            finally:
                cap.release()
                _put_done()

        threads = [
            threading.Thread(target=_worker, args=(ch,), name=f"ep-vis-w{i}", daemon=True)
            for i, ch in enumerate(chunks)
        ]
        for th in threads:
            th.start()

        feat_chunks: list[np.ndarray] = []
        lookup: dict[tuple[int, int], int] = {}
        offset = 0
        crop_buf: list[np.ndarray] = []
        key_buf: list[tuple[int, int]] = []

        def _flush_gpu() -> None:
            nonlocal offset
            if not crop_buf:
                return
            arr_u8 = np.stack(crop_buf, axis=0)
            feats = self._encode_batch_u8(arr_u8)
            feat_chunks.append(feats)
            for k_i, key in enumerate(key_buf):
                lookup[key] = offset + k_i
            offset += len(key_buf)
            crop_buf.clear()
            key_buf.clear()

        done_workers = 0
        try:
            while done_workers < n_workers:
                kind, payload = out_q.get()
                if kind == "done":
                    done_workers += 1
                    continue
                crops, keys = payload
                for c, k in zip(crops, keys, strict=True):
                    crop_buf.append(c)
                    key_buf.append(k)
                    if len(crop_buf) >= eff_batch:
                        _flush_gpu()
            _flush_gpu()
        except BaseException:
            stop_ev.set()
            raise
        finally:
            for th in threads:
                th.join(timeout=10.0)

        if err_holder:
            raise err_holder[0]

        all_feats = (
            np.concatenate(feat_chunks, axis=0)
            if feat_chunks
            else np.zeros((0, VIS_DIM), dtype=np.float16)
        )
        return SegmentVisualStore(
            feats_fp16=all_feats,
            time_to_idx=time_to_idx,
            lookup=lookup,
            n_crops=offset,
            n_frames=T,
        )


def resolve_game_video(
    game_id: str,
    game_dir: Path,
    *,
    explicit_video: str | Path | None = None,
) -> Path | None:
    """Resolve the broadcast recording for a full game (prefers local working copy over archive)."""
    if explicit_video is not None:
        p = Path(explicit_video)
        if not p.is_file():
            raise FileNotFoundError(f"Explicit video not found: {p}")
        return p
    from deephockeyvision.metrics.gamedata import pinned_recording_inputs, segment_frame_files

    try:
        pinned = pinned_recording_inputs(game_dir, prefer_archive=False)
        if pinned and pinned[0].is_file():
            return pinned[0]
    except FileNotFoundError:
        pass
    try:
        from deephockeyvision.tracking.production_game_run import find_video_inputs

        vid, _db = find_video_inputs(game_id)
        if vid is not None and vid.is_file():
            return vid
    except Exception:  # noqa: BLE001
        pass
    import json

    for _seg, path in segment_frame_files(game_dir):
        try:
            vp = json.loads(path.read_text(encoding="utf-8")).get("video_path")
        except (OSError, json.JSONDecodeError):
            continue
        if vp and Path(vp).is_file():
            return Path(vp)
        break
    return None
