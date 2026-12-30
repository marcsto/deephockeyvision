"""Distance fields + occlusion-aware robust chamfer for SAM camera fitting.

The data term is a one-directional chamfer: project the analytical rink
primitives and read a precomputed distance transform of the matching SAM feature
mask at each projected pixel. The distance transform is sampled differentiably
(bilinear ``grid_sample``), so gradients flow back to the camera parameters.

Robustness comes from (a) a Geman-McClure influence that saturates beyond a
scale ``tau`` -- so a primitive point with no nearby evidence (missing/occluded
feature) cannot drag the solution -- annealed coarse-to-fine from a wide capture
radius to a tight one, and (b) occlusion weights that drop primitive points
landing on SAM ``person``/``hockey stick`` masks, where rink paint is legitimately
hidden.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np
import torch

_EPS = 1e-8

# Fast-path switch (promoted 2026-12-13, Tier A auto-promote; shared across BOTH
# production_game_run and production_goal_run; HOCKEYVISION_FAST_SAM_CAMERA=0 rolls back bit-identically).
DEFAULT_FAST_SAM_CAMERA = True
_FAST_SAM_CAMERA_ENV = "HOCKEYVISION_FAST_SAM_CAMERA"


def fast_sam_camera_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether fast Stage-2 sam_camera CPU optimizations are active."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_FAST_SAM_CAMERA_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_FAST_SAM_CAMERA)


def _build_zhang_suen_luts() -> tuple[np.ndarray, np.ndarray]:
    """Precompute exact 256-entry 3x3 thinning LUTs for Zhang-Suen steps 0 and 1."""
    lut0 = np.zeros(256, dtype=np.bool_)
    lut1 = np.zeros(256, dtype=np.bool_)
    for code in range(256):
        p = [(code >> i) & 1 for i in range(8)]
        p2, p3, p4, p5, p6, p7, p8, p9 = p
        nb = sum(p)
        if not (2 <= nb <= 6):
            continue
        trans = sum(1 for i in range(8) if p[i] == 0 and p[(i + 1) & 7] == 1)
        if trans != 1:
            continue
        if (p2 & p4 & p6) == 0 and (p4 & p6 & p8) == 0:
            lut0[code] = True
        if (p2 & p4 & p8) == 0 and (p2 & p6 & p8) == 0:
            lut1[code] = True
    return lut0, lut1


_ZS_LUT0, _ZS_LUT1 = _build_zhang_suen_luts()
_ELLIPSE_KERNEL_CACHE: dict[int, np.ndarray] = {}
_ERODE_3X3 = np.ones((3, 3), np.uint8)


def _tight_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return ``(y0, y1, x0, x1)`` tight bounding box of a 2D bool mask, or ``None`` if empty."""
    rows = mask.any(axis=1)
    if not rows.any():
        return None
    cols = mask.any(axis=0)
    h, w = mask.shape
    y0 = int(np.argmax(rows))
    y1 = int(h - np.argmax(rows[::-1]))
    x0 = int(np.argmax(cols))
    x1 = int(w - np.argmax(cols[::-1]))
    return y0, y1, x0, x1


def build_distance_field(
    mask: np.ndarray,
    *,
    fast: bool | None = None,
    dst: np.ndarray | None = None,
) -> np.ndarray:
    """Distance (px) from each pixel to the nearest ``True`` pixel of ``mask``."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        fill_val = float(max(m.shape))
        if dst is not None:
            dst.fill(fill_val)
            return dst
        return np.full(m.shape, fill_val, dtype=np.float32)
    if fast_sam_camera_enabled(fast):
        inv = np.logical_not(m).view(np.uint8)
        if dst is not None:
            cv2.distanceTransform(inv, cv2.DIST_L2, 5, dst=dst)
            return dst
        return cv2.distanceTransform(inv, cv2.DIST_L2, 5)
    inv = (~m).astype(np.uint8)  # 0 on the mask, 1 elsewhere
    out = cv2.distanceTransform(inv, cv2.DIST_L2, 5).astype(np.float32)
    if dst is not None:
        np.copyto(dst, out)
        return dst
    return out


def mask_boundary(mask: np.ndarray, *, exclude_border_px: int = 3, fast: bool | None = None) -> np.ndarray:
    """Outline of a filled mask, dropping the image-frame border.

    For the ice surface the mask is cut off by the image edges; those cuts are
    not real rink boundary, so a border band is excluded to avoid attracting the
    projected perimeter to the frame edge.
    """
    m = np.asarray(mask, dtype=bool)
    if fast_sam_camera_enabled(fast):
        bbox = _tight_bbox(m)
        if bbox is None:
            return np.zeros_like(m)
        h, w = m.shape
        y0, y1, x0, x1 = bbox
        py0, py1 = max(0, y0 - 1), min(h, y1 + 1)
        px0, px1 = max(0, x0 - 1), min(w, x1 + 1)
        sub_m = m[py0:py1, px0:px1]
        sub_u8 = np.ascontiguousarray(sub_m).view(np.uint8)
        eroded = cv2.erode(sub_u8, _ERODE_3X3)
        boundary = np.zeros_like(m)
        boundary[py0:py1, px0:px1] = sub_m & (eroded == 0)
    else:
        if not m.any():
            return np.zeros_like(m)
        eroded = cv2.erode(m.astype(np.uint8), _ERODE_3X3)
        boundary = m & ~eroded.astype(bool)
    b = int(max(0, exclude_border_px))
    if b > 0:
        boundary[:b, :] = False
        boundary[-b:, :] = False
        boundary[:, :b] = False
        boundary[:, -b:] = False
    return boundary


def build_boundary_field(
    mask: np.ndarray,
    *,
    exclude_border_px: int = 3,
    fast: bool | None = None,
    dst: np.ndarray | None = None,
) -> np.ndarray:
    """Distance field to a filled mask's outline (ice surface)."""
    return build_distance_field(
        mask_boundary(mask, exclude_border_px=exclude_border_px, fast=fast),
        fast=fast,
        dst=dst,
    )


def _shift(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Neighbour value at ``(y+dy, x+dx)`` placed at ``(y, x)`` (zero-padded edges)."""
    return np.roll(np.roll(img, -dy, axis=0), -dx, axis=1)


def _zhang_suen_legacy(image: np.ndarray) -> np.ndarray:
    """Reference Zhang-Suen morphological thinning to a connected 1px skeleton."""
    img = np.asarray(image, dtype=np.uint8).copy()
    for _ in range(200):
        removed = False
        for step in (0, 1):
            p2, p3, p4, p5, p6, p7, p8, p9 = (
                _shift(img, -1, 0), _shift(img, -1, 1), _shift(img, 0, 1), _shift(img, 1, 1),
                _shift(img, 1, 0), _shift(img, 1, -1), _shift(img, 0, -1), _shift(img, -1, -1),
            )
            neighbours = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            transitions = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8) for i in range(8))
            if step == 0:
                c2, c3 = p2 * p4 * p6, p4 * p6 * p8
            else:
                c2, c3 = p2 * p4 * p8, p2 * p6 * p8
            cond = (img == 1) & (neighbours >= 2) & (neighbours <= 6) & (transitions == 1) & (c2 == 0) & (c3 == 0)
            if cond.any():
                img[cond] = 0
                removed = True
        if not removed:
            break
    return img.astype(bool)


def _zhang_suen_fast(image: np.ndarray) -> np.ndarray:
    """Bit-identical active-pixel 256-entry LUT Zhang-Suen thinning."""
    img = np.asarray(image, dtype=np.uint8).copy()
    if img.ndim != 2 or img.shape[0] < 3 or img.shape[1] < 3:
        return _zhang_suen_legacy(img)
    # Legacy _shift wraps around borders via np.roll; fall back only if border has non-zero pixels
    # (medial_axis always 2px zero-pads, so the active-pixel LUT always runs there).
    if img[0].any() or img[-1].any() or img[:, 0].any() or img[:, -1].any():
        return _zhang_suen_legacy(img)
    # Non-binary inputs (values > 1) are outside standard bool masks; keep legacy parity if ever passed.
    if img.max() > 1:
        return _zhang_suen_legacy(img)
    h, w = img.shape
    flat = img.ravel()
    act = np.flatnonzero(flat).astype(np.int32)
    if act.size == 0:
        return img.astype(bool)
    wm1 = w - 1
    wp1 = w + 1
    for _ in range(200):
        removed = False
        for lut in (_ZS_LUT0, _ZS_LUT1):
            if act.size == 0:
                break
            code = (
                flat[act - w]
                | (flat[act - wm1] << 1)
                | (flat[act + 1] << 2)
                | (flat[act + wp1] << 3)
                | (flat[act + w] << 4)
                | (flat[act + wm1] << 5)
                | (flat[act - 1] << 6)
                | (flat[act - wp1] << 7)
            )
            rm = lut[code]
            if rm.any():
                flat[act[rm]] = 0
                act = act[~rm]
                removed = True
        if not removed:
            break
    return img.astype(bool)


def _zhang_suen(image: np.ndarray, *, fast: bool | None = None) -> np.ndarray:
    """Zhang-Suen morphological thinning to a connected 1px skeleton."""
    if fast_sam_camera_enabled(fast):
        return _zhang_suen_fast(image)
    return _zhang_suen_legacy(image)


def medial_axis(mask: np.ndarray, *, fast: bool | None = None) -> np.ndarray:
    """Centerline of a (line-like) mask via Zhang-Suen thinning.

    For a painted line band this is the band's centerline -- targeting it removes
    the band-thickness slack that lets a projected line settle anywhere inside the
    paint. Thinning is run on the mask's bounding box (zero-padded) for speed and
    to avoid wrap-around at the image edges.
    """
    m = np.asarray(mask, dtype=bool)
    use_fast = fast_sam_camera_enabled(fast)
    if use_fast:
        bbox = _tight_bbox(m)
        if bbox is None:
            return m
        y0, y1, x0, x1 = bbox
        sub = np.pad(m[y0:y1, x0:x1], 2)
        thin = _zhang_suen_fast(sub)[2:-2, 2:-2]
    else:
        if not m.any():
            return m
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        sub = np.pad(m[y0:y1, x0:x1], 2)
        thin = _zhang_suen_legacy(sub)[2:-2, 2:-2]
    out = np.zeros_like(m)
    out[y0:y1, x0:x1] = thin
    return out


def build_skeleton_field(
    mask: np.ndarray,
    *,
    fast: bool | None = None,
    dst: np.ndarray | None = None,
) -> np.ndarray:
    """Distance field to a line mask's centerline (medial axis)."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        fill_val = float(max(m.shape))
        if dst is not None:
            dst.fill(fill_val)
            return dst
        return np.full(m.shape, fill_val, dtype=np.float32)
    skeleton = medial_axis(m, fast=fast)
    return build_distance_field(skeleton if skeleton.any() else m, fast=fast, dst=dst)


def build_centroid_field(
    mask: np.ndarray,
    *,
    min_area_px: int = 8,
    border_px: int = 3,
    fast: bool | None = None,
    dst: np.ndarray | None = None,
) -> np.ndarray:
    """Distance field to the centroids of a blob mask (e.g. faceoff dots).

    Targets each detected dot's center instead of its whole filled disk, so a
    projected dot center is pulled to the middle rather than stopping at the rim.
    Blobs touching the image border are skipped: a cut-off dot's centroid is
    biased toward its visible part, so chasing it distorts the fit (and such
    detections are often spurious). If no reliable centroid survives, falls back
    to the filled-mask distance transform.
    """
    m = np.asarray(mask, dtype=bool)
    use_fast = fast_sam_camera_enabled(fast)
    if use_fast:
        bbox = _tight_bbox(m)
        if bbox is None:
            fill_val = float(max(m.shape))
            if dst is not None:
                dst.fill(fill_val)
                return dst
            return np.full(m.shape, fill_val, dtype=np.float32)
        by0, by1, bx0, bx1 = bbox
        sub = np.ascontiguousarray(m[by0:by1, bx0:bx1]).view(np.uint8)
        num, _labels, stats, centroids = cv2.connectedComponentsWithStatsWithAlgorithm(
            sub, connectivity=8, ltype=cv2.CV_16U, ccltype=cv2.CCL_BBDT
        )
        if num >= 65535:
            num, _labels, stats, centroids = cv2.connectedComponentsWithStats(sub, connectivity=8)
        seed = np.zeros(m.shape, dtype=bool)
        height, width = m.shape
        has_seed = False
        for idx in range(1, num):
            if stats[idx, cv2.CC_STAT_AREA] < min_area_px:
                continue
            x0 = bx0 + int(stats[idx, cv2.CC_STAT_LEFT])
            y0 = by0 + int(stats[idx, cv2.CC_STAT_TOP])
            x1 = x0 + int(stats[idx, cv2.CC_STAT_WIDTH])
            y1 = y0 + int(stats[idx, cv2.CC_STAT_HEIGHT])
            if x0 <= border_px or y0 <= border_px or x1 >= width - border_px or y1 >= height - border_px:
                continue  # cut-off / edge blob: unreliable centroid
            cx = int(round(bx0 + float(centroids[idx][0])))
            cy = int(round(by0 + float(centroids[idx][1])))
            if 0 <= cy < height and 0 <= cx < width:
                seed[cy, cx] = True
                has_seed = True
        return build_distance_field(seed if has_seed else m, fast=True, dst=dst)

    if not m.any():
        fill_val = float(max(m.shape))
        if dst is not None:
            dst.fill(fill_val)
            return dst
        return np.full(m.shape, fill_val, dtype=np.float32)
    num, _labels, stats, centroids = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    seed = np.zeros(m.shape, dtype=bool)
    height, width = m.shape
    for idx in range(1, num):
        if stats[idx, cv2.CC_STAT_AREA] < min_area_px:
            continue
        x0, y0 = stats[idx, cv2.CC_STAT_LEFT], stats[idx, cv2.CC_STAT_TOP]
        x1 = x0 + stats[idx, cv2.CC_STAT_WIDTH]
        y1 = y0 + stats[idx, cv2.CC_STAT_HEIGHT]
        if x0 <= border_px or y0 <= border_px or x1 >= width - border_px or y1 >= height - border_px:
            continue  # cut-off / edge blob: unreliable centroid
        cx, cy = int(round(centroids[idx][0])), int(round(centroids[idx][1]))
        if 0 <= cy < height and 0 <= cx < width:
            seed[cy, cx] = True
    return build_distance_field(seed if seed.any() else m, fast=False, dst=dst)


def usable_weight_map(
    occluder_mask: np.ndarray,
    *,
    dilate_px: int = 6,
    fast: bool | None = None,
) -> np.ndarray:
    """``1.0`` where rink paint could be seen, ``0.0`` under (dilated) occluders."""
    occ = np.asarray(occluder_mask, dtype=bool)
    if fast_sam_camera_enabled(fast):
        if not occ.any():
            return np.ones(occ.shape, dtype=np.float32)
        u8 = np.ascontiguousarray(occ).view(np.uint8)
        if dilate_px > 0:
            k = _ELLIPSE_KERNEL_CACHE.get(dilate_px)
            if k is None:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
                _ELLIPSE_KERNEL_CACHE[dilate_px] = k
            u8 = cv2.dilate(u8, k)
        return (u8 == 0).astype(np.float32)
    if occ.any() and dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        occ = cv2.dilate(occ.astype(np.uint8), k).astype(bool)
    return (~occ).astype(np.float32)


class LazyFieldDict(dict):
    """Dict of ``feature -> torch.Tensor`` that materializes lazy entries on first access.

    Keeps full ``dict`` semantics (``isinstance(..., dict)``, ``in``, ``keys()``,
    ``items()``, ``get()``, ``copy()``) while letting coarse distance transforms
    skip construction entirely on warm-solved frames that never read them.
    """

    def __init__(self, initial: dict[str, torch.Tensor] | None = None, factories: dict[str, Callable[[], torch.Tensor]] | None = None) -> None:
        super().__init__(initial or {})
        self._factories: dict[str, Callable[[], torch.Tensor]] = dict(factories or {})

    def set_lazy(self, key: str, factory: Callable[[], torch.Tensor]) -> None:
        super().pop(key, None)
        self._factories[key] = factory

    def _materialize(self, key: str) -> torch.Tensor:
        factory = self._factories.pop(key)
        val = factory()
        super().__setitem__(key, val)
        return val

    def __getitem__(self, key: str) -> torch.Tensor:
        if super().__contains__(key):
            return super().__getitem__(key)
        if key in self._factories:
            return self._materialize(key)
        raise KeyError(key)

    def __setitem__(self, key: str, value: torch.Tensor) -> None:
        self._factories.pop(key, None)
        super().__setitem__(key, value)

    def __contains__(self, key: object) -> bool:
        return super().__contains__(key) or (key in self._factories)

    def __len__(self) -> int:
        return super().__len__() + len(self._factories)

    def __iter__(self):
        yield from super().__iter__()
        yield from list(self._factories.keys())

    def get(self, key: str, default=None):
        if super().__contains__(key):
            return super().__getitem__(key)
        if key in self._factories:
            return self._materialize(key)
        return default

    def keys(self):
        return list(self.__iter__())

    def items(self):
        for k in list(self._factories.keys()):
            self._materialize(k)
        return super().items()

    def values(self):
        for k in list(self._factories.keys()):
            self._materialize(k)
        return super().values()

    def copy(self) -> "LazyFieldDict":
        return LazyFieldDict(dict(super().items()), dict(self._factories))


@dataclass
class FrameFields:
    """Precomputed per-frame targets, as torch tensors on a device."""

    width: int
    height: int
    fields: dict[str, torch.Tensor]  # feature -> distance field [H, W]
    usable: torch.Tensor  # [H, W] in {0,1}, occlusion mask
    _contig_buf: np.ndarray | None = field(default=None, repr=False, compare=False)
    _contig_index: dict[str, int] | None = field(default=None, repr=False, compare=False)

    def to(self, device: torch.device | str) -> "FrameFields":
        return FrameFields(
            width=self.width,
            height=self.height,
            fields={k: v.to(device) for k, v in self.fields.items()},
            usable=self.usable.to(device),
        )


def sample_field(field: torch.Tensor, pixels: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Bilinearly sample ``field[H, W]`` at ``pixels[N, 2]`` (u, v). Differentiable."""
    gx = 2.0 * pixels[:, 0] / max(width - 1, 1) - 1.0
    gy = 2.0 * pixels[:, 1] / max(height - 1, 1) - 1.0
    grid = torch.stack([gx, gy], dim=-1).reshape(1, 1, -1, 2)
    sampled = torch.nn.functional.grid_sample(
        field.reshape(1, 1, height, width),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return sampled.reshape(-1)


def sample_field_stack(field_stack: torch.Tensor, pixels: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Batched :func:`sample_field`: sample ``field_stack[F, 1, H, W]`` at ``pixels[F, N, 2]``.

    One ``grid_sample`` call samples each feature's own distance field at its own
    projected points -- the batched equivalent of looping :func:`sample_field` over
    features, used by the solver's fused hot loop. Returns ``[F, N]``. Identical
    bilinear/border/align-corners sampling as :func:`sample_field`.
    """
    gx = 2.0 * pixels[..., 0] / max(width - 1, 1) - 1.0
    gy = 2.0 * pixels[..., 1] / max(height - 1, 1) - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(1)  # [F, 1, N, 2]
    sampled = torch.nn.functional.grid_sample(
        field_stack, grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    return sampled.reshape(field_stack.shape[0], -1)  # [F, N]


def in_bounds_weight(pixels: torch.Tensor, depth: torch.Tensor, width: int, height: int, margin: float) -> torch.Tensor:
    """Hard ``{0,1}`` weight: point is in front of the camera and on-screen."""
    u, v = pixels[:, 0], pixels[:, 1]
    inside = (
        (depth > _EPS)
        & (u >= -margin)
        & (u <= width - 1 + margin)
        & (v >= -margin)
        & (v <= height - 1 + margin)
    )
    return inside.to(pixels.dtype)


def robust_rho(d: torch.Tensor, tau: float) -> torch.Tensor:
    """Geman-McClure influence in ``[0, 1)``; saturates for ``d >> tau``."""
    d2 = d * d
    t2 = float(tau) * float(tau)
    return d2 / (d2 + t2)


@dataclass
class FeatureTerm:
    loss: torch.Tensor  # scalar, differentiable
    weight_sum: torch.Tensor  # scalar, total visible+usable weight (detached ok)
    median_px: float  # raw distance median over contributing points (diagnostic)
    n_visible: int


def feature_chamfer(
    pixels: torch.Tensor,
    depth: torch.Tensor,
    field: torch.Tensor,
    usable: torch.Tensor,
    width: int,
    height: int,
    *,
    tau: float,
    margin: float = 32.0,
) -> FeatureTerm:
    """Occlusion-aware robust chamfer of one feature's projected primitive points."""
    vis = in_bounds_weight(pixels, depth, width, height, margin).detach()
    occ_w = sample_field(usable, pixels, width, height).detach().clamp(0.0, 1.0)
    weight = vis * occ_w
    d = sample_field(field, pixels, width, height)
    wsum = weight.sum()
    if float(wsum) <= _EPS:
        zero = (pixels.sum() * 0.0)  # keep graph/device/dtype, value 0
        return FeatureTerm(loss=zero, weight_sum=wsum, median_px=float("nan"), n_visible=0)
    loss = (weight * robust_rho(d, tau)).sum() / wsum
    with torch.no_grad():
        contrib = weight > 0.5
        med = float(d[contrib].median()) if int(contrib.sum()) > 0 else float("nan")
    return FeatureTerm(loss=loss, weight_sum=wsum, median_px=med, n_visible=int((weight > 0.5).sum()))
