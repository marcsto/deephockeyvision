"""Vectorized multi-frame warm solve: K sequential frames in ONE tensor program.

The per-frame solver (``solver.solve_frame``) is dispatch-bound: each Adam
iteration is ~100 tiny tensor ops (project + grid_sample + priors + backward +
step), so 8 sequential warm solves pay that Python/ATen overhead 8 times for
work a CPU core barely notices. This module solves a CHUNK of K frames as one
stacked program -- per-frame params in four leaf tensors, one batched projection, one batched
``grid_sample`` over all (frame, feature) rows -- so the per-iteration dispatch
cost is paid once per chunk instead of once per frame.

Semantics match ``solve_frame(cfg=warm_start())`` per frame:
  * identical loss terms (fused robust chamfer + the same pose/center priors),
  * the SAME four Adam parameter groups and learning rates as the sequential
    ``solver._optimize`` (center/target/roll/fov leaf tensors), so optimizer
    semantics are identical -- only the loss evaluation is vectorized,
  * identical post-step clamps (fov bounds, negative-z branch).

Differences vs the sequential warm chain (validated at parity by
``scripts/`` A/B): frames within a chunk warm-start from an extrapolated
previous-chunk solution instead of literally the previous frame, and each
frame keeps its own independent center (tethered to the same chunk init).
Failed fits fall back exactly like before (per-frame cold re-solve, driven by
the caller -- see ``rink.chunk_runner``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from deephockeyvision.rink.sam_camera import camera_model as cm
from deephockeyvision.rink.sam_camera.objective import _EPS, fast_sam_camera_enabled, robust_rho
from deephockeyvision.rink.sam_camera.solver import (
    _CONFIDENCE_SCALE_PX,
    _PerFrameInit,
    _prior_deviation_px,
    FrameInput,
    FrameSolution,
    SamCameraSolverConfig,
    _stage_fields,
)

def _look_at_rotation_batched(center: torch.Tensor, target: torch.Tensor, roll: torch.Tensor) -> torch.Tensor:
    """[K, 3, 3] world->camera rotations; batched twin of ``cm.look_at_rotation``."""
    k = center.shape[0]
    target3 = torch.cat([target, target.new_zeros(k, 1)], dim=1)
    up = center.new_zeros(3)
    up[2] = 1.0

    def _norm(v: torch.Tensor) -> torch.Tensor:
        return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    forward = _norm(target3 - center)
    right0 = _norm(torch.linalg.cross(up.expand_as(forward), forward))
    down0 = torch.linalg.cross(forward, right0)
    cos_r = torch.cos(roll).unsqueeze(-1)
    sin_r = torch.sin(roll).unsqueeze(-1)
    right = cos_r * right0 + sin_r * down0
    down = -sin_r * right0 + cos_r * down0
    return torch.stack([right, down, forward], dim=1)


def _project_points_batched(
    center: torch.Tensor,  # [K, 3]
    target: torch.Tensor,  # [K, 2]
    roll: torch.Tensor,  # [K]
    fov_rad: torch.Tensor,  # [K]
    world: torch.Tensor,  # [K, N, 3]
    width: int,
    height: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched twin of ``cm.project_points`` -> (pixels [K, N, 2], depth [K, N])."""
    rotation = _look_at_rotation_batched(center, target, roll)
    f = (height / 2.0) / torch.tan(fov_rad / 2.0).clamp_min(1e-8)
    rel = world - center.unsqueeze(1)
    cam = torch.einsum("kij,knj->kni", rotation, rel)
    cam_z = cam[..., 2]
    safe_z = torch.where(cam_z.abs() < 1e-8, torch.full_like(cam_z, 1e-8), cam_z)
    inv_z = 1.0 / safe_z
    u = f.unsqueeze(-1) * cam[..., 0] * inv_z + width / 2.0
    v = f.unsqueeze(-1) * cam[..., 1] * inv_z + height / 2.0
    return torch.stack([u, v], dim=-1), cam_z


def _homography_batched(
    center: torch.Tensor, target: torch.Tensor, roll: torch.Tensor, fov_rad: torch.Tensor, width: int, height: int
) -> torch.Tensor:
    """[K, 3, 3] rink->image homographies (batched ``cm.homography_rink_to_image``)."""
    k = center.shape[0]
    rotation = _look_at_rotation_batched(center, target, roll)
    f = (height / 2.0) / torch.tan(fov_rad / 2.0).clamp_min(1e-8)
    kmat = center.new_zeros(k, 3, 3)
    kmat[:, 0, 0] = f
    kmat[:, 1, 1] = f
    kmat[:, 0, 2] = width / 2.0
    kmat[:, 1, 2] = height / 2.0
    kmat[:, 2, 2] = 1.0
    third = -torch.einsum("kij,kj->ki", rotation, center)
    plane = torch.stack([rotation[:, :, 0], rotation[:, :, 1], third], dim=2)
    h = kmat @ plane
    return h / h[:, 2:3, 2:3]


@dataclass
class _RowBucket:
    """Rows (frame, feature pairs) of similar point count, padded together.

    Bucketing by size keeps a 1300-point kickplate row from forcing every
    100-point line row to pad (and grid_sample) to its length -- ~3x less
    sampled points than a single shared ``Mmax``.
    """

    field_stack: torch.Tensor  # [R, 1, H, W]
    gather_idx: torch.Tensor  # [R * M] long into flattened [K * Nmax]
    row_valid: torch.Tensor  # [R, M] {0,1}
    row_weight: torch.Tensor  # [R] per-feature loss weight
    row_frame: torch.Tensor  # [R] long
    row_feature: list[str]
    m: int


# Rows with fewer points than this pad together; larger rows form a second bucket.
_BUCKET_SPLIT_POINTS = 256


@dataclass
class ChunkPack:
    """All K frames' data-term inputs packed for the batched chamfer."""

    world: torch.Tensor  # [K, Nmax, 3] padded world points
    point_valid: torch.Tensor  # [K, Nmax] {0,1}
    usable_stack: torch.Tensor  # [K, 1, H, W]
    buckets: list[_RowBucket]
    n_frames: int
    n_max: int  # Nmax
    width: int
    height: int

    def to(self, device: torch.device | str) -> "ChunkPack":
        device = torch.device(device)
        if self.world.device == device:
            return self
        return ChunkPack(
            world=self.world.to(device, non_blocking=True),
            point_valid=self.point_valid.to(device, non_blocking=True),
            usable_stack=self.usable_stack.to(device, non_blocking=True),
            buckets=[
                _RowBucket(
                    field_stack=b.field_stack.to(device, non_blocking=True),
                    gather_idx=b.gather_idx.to(device, non_blocking=True),
                    row_valid=b.row_valid.to(device, non_blocking=True),
                    row_weight=b.row_weight.to(device, non_blocking=True),
                    row_frame=b.row_frame.to(device, non_blocking=True),
                    row_feature=b.row_feature,
                    m=b.m,
                )
                for b in self.buckets
            ],
            n_frames=self.n_frames,
            n_max=self.n_max,
            width=self.width,
            height=self.height,
        )


def build_chunk_pack(
    frames: list[FrameInput],
    weights: dict[str, float],
    *,
    fine: bool = True,
) -> ChunkPack | None:
    """Pack K frames' evidence features once per chunk solve.

    Frames may have different evidence sets; every (frame, feature-with-evidence)
    pair becomes one row of a stacked distance-field tensor (bucketed by point
    count). Returns ``None`` when no frame has any evidence (caller should fall
    back to per-frame solves).
    """
    if not frames:
        return None
    width, height = frames[0].width, frames[0].height
    device = None
    dtype = None
    per_frame_worlds: list[torch.Tensor] = []
    rows: list[tuple[int, str, int, int]] = []  # frame, feature, start-in-frame, count
    for i, fr in enumerate(frames):
        if fr.width != width or fr.height != height:
            raise ValueError("chunk frames must share one resolution")
        feats = [f for f in fr.primitives if f in fr.has_evidence]
        worlds = []
        start = 0
        for f in feats:
            w = fr.primitives[f]
            if w.shape[-1] == 2:
                w = torch.cat([w, torch.zeros_like(w[:, :1])], dim=1)
            worlds.append(w)
            rows.append((i, f, start, int(w.shape[0])))
            start += int(w.shape[0])
        if worlds:
            allw = torch.cat(worlds, dim=0)
        else:
            allw = torch.zeros(0, 3)
        per_frame_worlds.append(allw)
        if device is None and allw.numel():
            device = allw.device
            dtype = allw.dtype
    if not rows:
        return None
    device = device or torch.device("cpu")
    dtype = dtype or torch.float32

    k = len(frames)
    n_max = max(int(w.shape[0]) for w in per_frame_worlds)
    n_max = max(n_max, 1)
    world = torch.zeros(k, n_max, 3, dtype=dtype, device=device)
    point_valid = torch.zeros(k, n_max, dtype=dtype, device=device)
    for i, w in enumerate(per_frame_worlds):
        n = int(w.shape[0])
        if n:
            world[i, :n] = w
            point_valid[i, :n] = 1.0

    def _build_bucket(sub: list[tuple[int, str, int, int]]) -> _RowBucket:
        m = max(c for (_i, _f, _s, c) in sub)
        r_n = len(sub)
        gather = torch.zeros(r_n, m, dtype=torch.long, device=device)
        row_valid = torch.zeros(r_n, m, dtype=dtype, device=device)
        row_frame = torch.zeros(r_n, dtype=torch.long, device=device)
        row_weight = torch.zeros(r_n, dtype=dtype, device=device)
        fields = []
        row_feature: list[str] = []
        for r, (i, f, s, c) in enumerate(sub):
            gather[r, :c] = torch.arange(i * n_max + s, i * n_max + s + c, device=device)
            row_valid[r, :c] = 1.0
            row_frame[r] = i
            row_weight[r] = float(weights.get(f, 1.0))
            fields.append(_stage_fields(frames[i], fine=fine).fields[f])
            row_feature.append(f)
        return _RowBucket(
            field_stack=torch.stack(fields, dim=0).unsqueeze(1),
            gather_idx=gather.reshape(-1),
            row_valid=row_valid,
            row_weight=row_weight,
            row_frame=row_frame,
            row_feature=row_feature,
            m=m,
        )

    small = [r for r in rows if r[3] <= _BUCKET_SPLIT_POINTS]
    large = [r for r in rows if r[3] > _BUCKET_SPLIT_POINTS]
    buckets = [_build_bucket(sub) for sub in (small, large) if sub]

    usable_stack = torch.stack([_stage_fields(fr, fine=fine).usable for fr in frames], dim=0).unsqueeze(1)
    return ChunkPack(
        world=world,
        point_valid=point_valid,
        usable_stack=usable_stack,
        buckets=buckets,
        n_frames=k,
        n_max=n_max,
        width=width,
        height=height,
    )


def _grid_sample_stack(stack: torch.Tensor, pixels: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Sample ``stack[B, 1, H, W]`` at ``pixels[B, M, 2]`` -> ``[B, M]`` (bilinear/border)."""
    gx = 2.0 * pixels[..., 0] / max(width - 1, 1) - 1.0
    gy = 2.0 * pixels[..., 1] / max(height - 1, 1) - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(1)  # [B, 1, M, 2]
    sampled = torch.nn.functional.grid_sample(stack, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return sampled.reshape(stack.shape[0], -1)


def _chunk_data_loss(
    center: torch.Tensor,  # [K, 3]
    target: torch.Tensor,  # [K, 2]
    roll: torch.Tensor,  # [K]
    fov: torch.Tensor,  # [K]
    pack: ChunkPack,
    tau: float,
    margin: float = 32.0,
) -> torch.Tensor:
    """Sum over frames of the fused robust chamfer (identical math, one program)."""
    pixels, depth = _project_points_batched(center, target, roll, fov, pack.world, pack.width, pack.height)
    with torch.no_grad():
        u, v = pixels[..., 0], pixels[..., 1]
        vis = (
            (depth > _EPS)
            & (u >= -margin)
            & (u <= pack.width - 1 + margin)
            & (v >= -margin)
            & (v <= pack.height - 1 + margin)
        ).to(pixels.dtype)
        occ = _grid_sample_stack(pack.usable_stack, pixels, pack.width, pack.height).clamp(0.0, 1.0)
        weight = (vis * occ * pack.point_valid).reshape(-1)  # [K * Nmax]
    flat_pixels = pixels.reshape(-1, 2)
    loss = pixels.new_zeros(())
    for b in pack.buckets:
        p = flat_pixels[b.gather_idx].reshape(-1, b.m, 2)  # [R, M, 2]
        d = _grid_sample_stack(b.field_stack, p, pack.width, pack.height)  # [R, M]
        w = weight[b.gather_idx].reshape(-1, b.m) * b.row_valid  # [R, M]
        num = (w * robust_rho(d, tau)).sum(dim=1)
        den = w.sum(dim=1).clamp_min(_EPS)
        loss = loss + (b.row_weight * (num / den)).sum()
    return loss


def _chunk_residual_stats(
    center: torch.Tensor,
    target: torch.Tensor,
    roll: torch.Tensor,
    fov: torch.Tensor,
    pack: ChunkPack,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float]], np.ndarray]:
    """Batched twin of ``solver._frame_residual_stats`` over the chunk's fine fields.

    Returns per-frame (median, p90, per_feature_median dict, n_points), matching
    the reference's strict on-screen bounds (no margin) and >0.5 contribution rule.
    """
    k = pack.n_frames
    with torch.no_grad():
        pixels, depth = _project_points_batched(center, target, roll, fov, pack.world, pack.width, pack.height)
        u, v = pixels[..., 0], pixels[..., 1]
        vis = (depth > 1e-6) & (u >= 0) & (u <= pack.width - 1) & (v >= 0) & (v <= pack.height - 1)
        occ = _grid_sample_stack(pack.usable_stack, pixels, pack.width, pack.height) > 0.5
        keep = (vis & occ).reshape(-1)
        flat_pixels = pixels.reshape(-1, 2)

        per_feature: list[dict[str, float]] = [{} for _ in range(k)]
        frame_ds: list[list[torch.Tensor]] = [[] for _ in range(k)]
        for b in pack.buckets:
            p = flat_pixels[b.gather_idx].reshape(-1, b.m, 2)
            d = _grid_sample_stack(b.field_stack, p, pack.width, pack.height)
            w = keep[b.gather_idx].reshape(-1, b.m) & (b.row_valid > 0.5)
            d_masked = torch.where(w, d, torch.full_like(d, float("nan")))
            row_median = torch.nanmedian(d_masked, dim=1).values  # [R]; nan when row empty
            for r in range(len(b.row_feature)):
                i = int(b.row_frame[r])
                per_feature[i][b.row_feature[r]] = float(row_median[r])
                di = d_masked[r]
                frame_ds[i].append(di[~torch.isnan(di)])

        medians = np.full(k, float("nan"))
        p90s = np.full(k, float("nan"))
        npts = np.zeros(k, dtype=int)
        for i in range(k):
            if not frame_ds[i]:
                continue
            di = torch.cat(frame_ds[i])
            if not di.numel():
                continue
            medians[i] = float(di.median())
            p90s[i] = float(torch.quantile(di, 0.90))
            npts[i] = int(di.numel())
    return medians, p90s, per_feature, npts


def solve_frames_warm_batched(
    frames: list[FrameInput],
    center_inits: list[tuple[float, float, float]],
    per_inits: list[_PerFrameInit],
    cfg: SamCameraSolverConfig,
) -> list[FrameSolution]:
    """Solve K frames jointly with per-frame independent params (one tensor program).

    ``cfg`` should be a warm schedule (every tau <= ``fine_tau_switch_px``): the
    chunk pack is built from the FINE fields once and reused across stages, which
    is exactly what the sequential warm solve does. Each frame keeps its own
    center/target/roll/fov, tethered to its own priors -- this is K independent
    ``solve_frame`` problems sharing one optimizer, NOT a bundle.
    """
    for tau in cfg.tau_schedule:
        if tau > cfg.fine_tau_switch_px:
            raise ValueError("solve_frames_warm_batched requires a fine-only (warm) tau schedule")
    return _solve_packed(frames, center_inits, per_inits, cfg, need_coarse=False)[0]


def solve_frames_cold_batched(
    frames: list[FrameInput],
    cfg: SamCameraSolverConfig,
    center_inits: list[tuple[float, float, float]] | None = None,
) -> list[FrameSolution]:
    """Batched INDEPENDENT cold solves: the full coarse-to-fine schedule, K frames at once.

    Matches per-frame ``solve_frame(finput, cfg)`` semantics: each frame starts
    from its own template/pose prior with the tight single-frame center tether.
    Used by the chunk fallback when several frames of a chunk need cold re-solves
    (a persistent-fallback clip), and by the bundle's stage A: sequential solves
    there each pay the full 360-iteration dispatch cost, which is exactly what
    batching amortizes.
    """
    center_inits = center_inits or [fr.init_center for fr in frames]
    per_inits = [(fr.init_target_xy, 0.0, math.radians(fr.init_fov_deg)) for fr in frames]
    return _solve_packed(frames, center_inits, per_inits, cfg, need_coarse=True)[0]


def solve_bundle_stage_b_batched(
    frames: list[FrameInput],
    center_init: tuple[float, float, float],
    warm_inits: list[_PerFrameInit],
    cfg: SamCameraSolverConfig,
) -> tuple[list[FrameSolution], tuple[float, float, float]]:
    """The bundle's joint refine as one tensor program: ONE shared center (and one
    shared roll when ``cfg.share_roll``) across per-frame target/fov.

    Same semantics as ``solver._optimize(frames, ...)`` with a shared center:
    the center prior applies once (weight ``center_prior_weight``), the roll
    prior once per unique roll parameter. Returns per-frame solutions plus the
    refined shared center.
    """
    solutions, centers = _solve_packed(
        frames,
        [center_init],
        warm_inits,
        cfg,
        need_coarse=True,
        share_center=True,
        share_roll=cfg.share_roll and len(frames) > 1,
        center_prior_weight=cfg.center_prior_weight,
    )
    return solutions, centers[0]


@dataclass
class _FastChunkPack:
    """Zero-copy NumPy pack for the analytical-gradient CPU solver."""

    k: int
    width: int
    height: int
    n_max: int
    n_rows: int
    world: np.ndarray  # [K, Nmax, 3] float32
    valid: np.ndarray  # [K, Nmax] bool
    pt_row_flat: np.ndarray  # [K * Nmax] int32
    pt_base_flat: np.ndarray  # [K * Nmax] int32 offset into per-frame flat field buffer
    row_weight: np.ndarray  # [R] float32
    row_frame: np.ndarray  # [R] int32
    row_feature: list[str]
    frame_bufs: list[np.ndarray | None]  # K x flat float32 [F_k * H * W]
    frame_usables: list[np.ndarray | None]  # K x flat float32 [H * W]
    frame_ends: np.ndarray  # [K] int32 = (1..K) * Nmax


def _build_fast_pack(
    frames: list[FrameInput],
    weights: dict[str, float],
    *,
    fine: bool,
) -> _FastChunkPack | None:
    """Pack K frames for the analytical NumPy solver, reusing contiguous fine slabs with zero copy."""
    if not frames:
        return None
    k = len(frames)
    width, height = int(frames[0].width), int(frames[0].height)
    hw = height * width
    per_w: list[np.ndarray] = []
    per_row: list[np.ndarray] = []
    per_base: list[np.ndarray] = []
    row_weight: list[float] = []
    row_frame: list[int] = []
    row_feature: list[str] = []
    frame_bufs: list[np.ndarray | None] = []
    frame_usables: list[np.ndarray | None] = []
    r_idx = 0

    for i, fr in enumerate(frames):
        if int(fr.width) != width or int(fr.height) != height:
            raise ValueError("chunk frames must share one resolution")
        feats = [f for f in fr.primitives if f in fr.has_evidence]
        if not feats:
            frame_bufs.append(None)
            frame_usables.append(None)
            per_w.append(np.zeros((0, 3), dtype=np.float32))
            per_row.append(np.zeros(0, dtype=np.int32))
            per_base.append(np.zeros(0, dtype=np.int32))
            continue

        ff = _stage_fields(fr, fine=fine)
        u_arr = ff.usable.detach().cpu().numpy()
        if u_arr.dtype != np.float32 or not u_arr.flags.c_contiguous:
            u_arr = np.ascontiguousarray(u_arr, dtype=np.float32)
        frame_usables.append(u_arr.ravel())

        # Zero-copy path when build_frame_input allocated the contiguous fine slab.
        if (
            ff._contig_buf is not None
            and ff._contig_index is not None
            and all(f in ff._contig_index for f in feats)
        ):
            frame_bufs.append(ff._contig_buf.ravel())
            feat_slots = [ff._contig_index[f] for f in feats]
        else:
            field_arrs = []
            for f in feats:
                arr = ff.fields[f].detach().cpu().numpy()
                if arr.dtype != np.float32 or not arr.flags.c_contiguous:
                    arr = np.ascontiguousarray(arr, dtype=np.float32)
                field_arrs.append(arr)
            frame_bufs.append(np.ascontiguousarray(np.stack(field_arrs, axis=0), dtype=np.float32).ravel())
            feat_slots = list(range(len(feats)))

        ws, rs, bs = [], [], []
        for slot, feat in zip(feat_slots, feats):
            w = fr.primitives[feat].detach().cpu().numpy()
            if w.dtype != np.float32:
                w = w.astype(np.float32)
            if w.shape[-1] == 2:
                w = np.concatenate([w, np.zeros((w.shape[0], 1), dtype=np.float32)], axis=1)
            n = int(w.shape[0])
            ws.append(w)
            rs.append(np.full(n, r_idx, dtype=np.int32))
            bs.append(np.full(n, slot * hw, dtype=np.int32))
            row_weight.append(float(weights.get(feat, 1.0)))
            row_frame.append(i)
            row_feature.append(feat)
            r_idx += 1
        per_w.append(np.concatenate(ws, axis=0))
        per_row.append(np.concatenate(rs))
        per_base.append(np.concatenate(bs))

    if r_idx == 0:
        return None
    n_max = max(1, max(int(w.shape[0]) for w in per_w))
    world = np.zeros((k, n_max, 3), dtype=np.float32)
    valid = np.zeros((k, n_max), dtype=np.bool_)
    pt_row = np.zeros((k, n_max), dtype=np.int32)
    pt_base = np.zeros((k, n_max), dtype=np.int32)
    for i in range(k):
        n = int(per_w[i].shape[0])
        if n:
            world[i, :n] = per_w[i]
            valid[i, :n] = True
            pt_row[i, :n] = per_row[i]
            pt_base[i, :n] = per_base[i]
    return _FastChunkPack(
        k=k,
        width=width,
        height=height,
        n_max=n_max,
        n_rows=r_idx,
        world=world,
        valid=valid,
        pt_row_flat=pt_row.ravel(),
        pt_base_flat=pt_base.ravel(),
        row_weight=np.asarray(row_weight, dtype=np.float32),
        row_frame=np.asarray(row_frame, dtype=np.int32),
        row_feature=row_feature,
        frame_bufs=frame_bufs,
        frame_usables=frame_usables,
        frame_ends=np.arange(1, k + 1, dtype=np.int32) * n_max,
    )


def _look_at_rot_np(
    center: np.ndarray, target: np.ndarray, roll: np.ndarray
) -> tuple[np.ndarray, tuple]:
    """Batched look-at rotation ``R^T`` [K, 3, 3] + backward intermediates (float32)."""
    dx = target[:, 0] - center[:, 0]
    dy = target[:, 1] - center[:, 1]
    dz = -center[:, 2]
    d_norm = np.sqrt(dx * dx + dy * dy + dz * dz)
    ld = np.maximum(d_norm, np.float32(1e-8))
    inv_ld = np.float32(1.0) / ld
    fx, fy, fz = dx * inv_ld, dy * inv_ld, dz * inv_ld

    c_norm = np.sqrt(fx * fx + fy * fy)
    lc = np.maximum(c_norm, np.float32(1e-8))
    inv_lc = np.float32(1.0) / lc
    r0x, r0y = -fy * inv_lc, fx * inv_lc
    d0x, d0y, d0z = -fz * r0y, fz * r0x, fx * r0y - fy * r0x

    cr = np.cos(roll)
    sr = np.sin(roll)
    rx_r = cr * r0x + sr * d0x
    ry_r = cr * r0y + sr * d0y
    rz_r = sr * d0z
    dnx = -sr * r0x + cr * d0x
    dny = -sr * r0y + cr * d0y
    dnz = cr * d0z

    rt = np.empty((center.shape[0], 3, 3), dtype=np.float32)
    rt[:, 0, 0], rt[:, 1, 0], rt[:, 2, 0] = rx_r, ry_r, rz_r
    rt[:, 0, 1], rt[:, 1, 1], rt[:, 2, 1] = dnx, dny, dnz
    rt[:, 0, 2], rt[:, 1, 2], rt[:, 2, 2] = fx, fy, fz
    return rt, (d_norm, inv_ld, fx, fy, fz, c_norm, inv_lc, r0x, r0y, rx_r, ry_r, rz_r, dnx, dny, dnz, cr, sr)


def _homography_batched_np(
    center: np.ndarray,
    target: np.ndarray,
    roll: np.ndarray,
    fov_rad: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """[K, 3, 3] float64 rink->image homographies (matches ``_homography_batched``)."""
    c64 = np.asarray(center, dtype=np.float64)
    t64 = np.asarray(target, dtype=np.float64)
    r64 = np.asarray(roll, dtype=np.float64)
    f64 = np.asarray(fov_rad, dtype=np.float64)
    k = c64.shape[0]
    dx = t64[:, 0] - c64[:, 0]
    dy = t64[:, 1] - c64[:, 1]
    dz = -c64[:, 2]
    ld = np.maximum(np.sqrt(dx * dx + dy * dy + dz * dz), 1e-8)
    fx, fy, fz = dx / ld, dy / ld, dz / ld
    lc = np.maximum(np.sqrt(fx * fx + fy * fy), 1e-8)
    r0x, r0y = -fy / lc, fx / lc
    d0x, d0y, d0z = -fz * r0y, fz * r0x, fx * r0y - fy * r0x
    cr, sr = np.cos(r64), np.sin(r64)

    rot = np.empty((k, 3, 3), dtype=np.float64)
    rot[:, 0, 0] = cr * r0x + sr * d0x
    rot[:, 0, 1] = cr * r0y + sr * d0y
    rot[:, 0, 2] = sr * d0z
    rot[:, 1, 0] = -sr * r0x + cr * d0x
    rot[:, 1, 1] = -sr * r0y + cr * d0y
    rot[:, 1, 2] = cr * d0z
    rot[:, 2, 0] = fx
    rot[:, 2, 1] = fy
    rot[:, 2, 2] = fz

    focal = (height / 2.0) / np.maximum(np.tan(f64 / 2.0), 1e-8)
    kmat = np.zeros((k, 3, 3), dtype=np.float64)
    kmat[:, 0, 0] = focal
    kmat[:, 1, 1] = focal
    kmat[:, 0, 2] = width / 2.0
    kmat[:, 1, 2] = height / 2.0
    kmat[:, 2, 2] = 1.0
    third = -np.einsum("kij,kj->ki", rot, c64)
    plane = np.stack([rot[:, :, 0], rot[:, :, 1], third], axis=2)
    h = np.matmul(kmat, plane)
    return h / h[:, 2:3, 2:3]


def _chunk_residual_stats_fast(
    center: np.ndarray,
    target: np.ndarray,
    roll: np.ndarray,
    fov: np.ndarray,
    pack: _FastChunkPack,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float]], np.ndarray]:
    """Exact NumPy twin of ``_chunk_residual_stats`` without tensor stacking."""
    k = pack.k
    W, H = pack.width, pack.height
    Wm1, Hm1 = np.float32(W - 1), np.float32(H - 1)
    half_W, half_H = np.float32(0.5 * W), np.float32(0.5 * H)
    rt, _ = _look_at_rot_np(center, target, roll)
    focal = half_H / np.maximum(np.tan(np.float32(0.5) * fov), np.float32(1e-8))
    rel = pack.world - center[:, None, :]
    cam = np.matmul(rel, rt)
    cz = cam[:, :, 2]
    inv_z = np.float32(1.0) / np.where(np.abs(cz) < 1e-8, np.float32(1e-8), cz)
    fiz = inv_z * focal[:, None]
    u = cam[:, :, 0] * fiz + half_W
    v = cam[:, :, 1] * fiz + half_H

    vis = pack.valid & (cz > 1e-6) & (u >= 0.0) & (u <= Wm1) & (v >= 0.0) & (v <= Hm1)
    vi = np.flatnonzero(vis)
    per_feature: list[dict[str, float]] = [{} for _ in range(k)]
    medians = np.full(k, float("nan"))
    p90s = np.full(k, float("nan"))
    npts = np.zeros(k, dtype=int)
    for r in range(pack.n_rows):
        per_feature[int(pack.row_frame[r])][pack.row_feature[r]] = float("nan")
    if vi.size == 0:
        return medians, p90s, per_feature, npts

    uv = u.ravel()[vi]
    vv = v.ravel()[vi]
    uc = np.clip(uv, np.float32(0.0), Wm1)
    vc = np.clip(vv, np.float32(0.0), Hm1)
    x0 = uc.astype(np.int32)
    y0 = vc.astype(np.int32)
    wxb = uc - x0
    wyb = vc - y0
    omx = np.float32(1.0) - wxb
    omy = np.float32(1.0) - wyb
    dxo = (x0 < W - 1).astype(np.int32)
    dyo = (y0 < H - 1).astype(np.int32) * W
    i00 = y0 * W + x0
    i01 = i00 + dxo
    i10 = i00 + dyo
    i11 = i10 + dxo
    base_v = pack.pt_base_flat[vi]
    b00 = base_v + i00
    b01 = base_v + i01
    b10 = base_v + i10
    b11 = base_v + i11

    bounds = np.searchsorted(vi, pack.frame_ends, side="left")
    occ = np.empty(vi.size, dtype=np.float32)
    d = np.empty(vi.size, dtype=np.float32)
    prev_b = 0
    for i in range(k):
        cur_b = int(bounds[i])
        if cur_b > prev_b:
            sl = slice(prev_b, cur_b)
            uf = pack.frame_usables[i]
            fb = pack.frame_bufs[i]
            assert uf is not None and fb is not None
            occ[sl] = (
                omy[sl] * (omx[sl] * uf[i00[sl]] + wxb[sl] * uf[i01[sl]])
                + wyb[sl] * (omx[sl] * uf[i10[sl]] + wxb[sl] * uf[i11[sl]])
            )
            top = omx[sl] * fb[b00[sl]] + wxb[sl] * fb[b01[sl]]
            bot = omx[sl] * fb[b10[sl]] + wxb[sl] * fb[b11[sl]]
            d[sl] = omy[sl] * top + wyb[sl] * bot
        prev_b = cur_b

    keep = occ > 0.5
    if not keep.any():
        return medians, p90s, per_feature, npts
    d_keep = d[keep]
    r_keep = pack.pt_row_flat[vi[keep]]
    frame_ds: list[list[np.ndarray]] = [[] for _ in range(k)]
    # Group kept distances by row (r_keep is sorted because vi is sorted and rows are contiguous!).
    order_r = np.searchsorted(r_keep, np.arange(pack.n_rows + 1, dtype=np.int32), side="left")
    for r in range(pack.n_rows):
        lo, hi = int(order_r[r]), int(order_r[r + 1])
        if lo < hi:
            dr = d_keep[lo:hi]
            fi = int(pack.row_frame[r])
            per_feature[fi][pack.row_feature[r]] = float(np.median(dr))
            frame_ds[fi].append(dr)

    for i in range(k):
        if not frame_ds[i]:
            continue
        di = np.concatenate(frame_ds[i]) if len(frame_ds[i]) > 1 else frame_ds[i][0]
        if di.size == 0:
            continue
        medians[i] = float(np.median(di))
        p90s[i] = float(np.quantile(di, 0.90))
        npts[i] = int(di.size)
    return medians, p90s, per_feature, npts


def _solve_packed_fast(
    frames: list[FrameInput],
    center_inits: list[tuple[float, float, float]],
    per_inits: list[_PerFrameInit],
    cfg: SamCameraSolverConfig,
    *,
    need_coarse: bool,
    share_center: bool = False,
    share_roll: bool = False,
    center_prior_weight: float | None = None,
) -> tuple[list[FrameSolution], list[tuple[float, float, float]]]:
    """Zero-autograd exact analytical-gradient + fused Adam CPU solver."""
    k = len(frames)
    c_rows = 1 if share_center else k
    if len(center_inits) != c_rows:
        raise ValueError(f"expected {c_rows} center init row(s), got {len(center_inits)}")

    pack = _build_fast_pack(frames, cfg.feature_weights, fine=True)
    has_coarse_stage = any(tau > cfg.fine_tau_switch_px for tau in cfg.tau_schedule)
    pack_coarse = (
        _build_fast_pack(frames, cfg.feature_weights, fine=False)
        if (need_coarse and has_coarse_stage and pack is not None)
        else None
    )

    roll_inits = [pi[1] for pi in per_inits]
    if share_roll:
        roll_inits = [float(np.median(roll_inits))]

    c_arr = np.asarray([list(c) for c in center_inits], dtype=np.float32)
    t_arr = np.asarray([[pi[0][0], pi[0][1]] for pi in per_inits], dtype=np.float32)
    r_arr = np.asarray(roll_inits, dtype=np.float32)
    f_arr = np.asarray([pi[2] for pi in per_inits], dtype=np.float32)

    c_prior = c_arr.copy()
    t_prior = np.asarray([list(fr.init_target_xy) for fr in frames], dtype=np.float32)
    f_prior = np.asarray([math.radians(fr.init_fov_deg) for fr in frames], dtype=np.float32)
    f_min = np.float32(math.radians(cfg.fov_min_deg))
    f_max = np.float32(math.radians(cfg.fov_max_deg))
    min_h = np.float32(-cfg.min_height_inches)
    w_center = cfg.single_frame_center_prior_weight if center_prior_weight is None else center_prior_weight

    w_c = np.float32(2.0 * w_center / (cfg.center_prior_scale_inches ** 2))
    w_t = np.float32(2.0 * cfg.target_prior_weight / (cfg.target_prior_scale_inches ** 2))
    w_r = np.float32(2.0 * cfg.roll_prior_weight / (cfg.roll_prior_scale_rad ** 2))
    w_fp = np.float32(2.0 * cfg.fov_prior_weight) / (f_prior * f_prior)
    w_fb = np.float32(2.0 * cfg.fov_bound_weight)

    mc, vc = np.zeros_like(c_arr), np.zeros_like(c_arr)
    mt, vt = np.zeros_like(t_arr), np.zeros_like(t_arr)
    mr, vr = np.zeros_like(r_arr), np.zeros_like(r_arr)
    mf, vf = np.zeros_like(f_arr), np.zeros_like(f_arr)
    b1, b2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-8)
    om_b1, om_b2 = np.float32(0.1), np.float32(0.001)
    b1_t = 1.0
    b2_t = 1.0

    half_H_const = np.float32(0.5 * frames[0].height)
    half_W_const = np.float32(0.5 * frames[0].width)
    margin = np.float32(32.0)

    # Preallocate reusable stage scratch buffers (sized to max n_max across fine/coarse).
    if pack is not None:
        max_n = max(pack.n_max, pack_coarse.n_max if pack_coarse is not None else 0)
        rel_buf = np.empty((k, max_n, 3), dtype=np.float32)
        cam_buf = np.empty((k, max_n, 3), dtype=np.float32)
        G_cam_buf = np.empty((k * max_n, 3), dtype=np.float32)
        dL_df_buf = np.empty(k * max_n, dtype=np.float32)
        occ_buf = np.empty(k * max_n, dtype=np.float32)
        a00_buf = np.empty(k * max_n, dtype=np.float32)
        a01_buf = np.empty(k * max_n, dtype=np.float32)
        a10_buf = np.empty(k * max_n, dtype=np.float32)
        a11_buf = np.empty(k * max_n, dtype=np.float32)
        u00_buf = np.empty(k * max_n, dtype=np.float32)
        u01_buf = np.empty(k * max_n, dtype=np.float32)
        u10_buf = np.empty(k * max_n, dtype=np.float32)
        u11_buf = np.empty(k * max_n, dtype=np.float32)
    else:
        rel_buf = cam_buf = G_cam_buf = dL_df_buf = None
        occ_buf = a00_buf = a01_buf = a10_buf = a11_buf = None
        u00_buf = u01_buf = u10_buf = u11_buf = None

    for tau in cfg.tau_schedule:
        pk = pack if (tau <= cfg.fine_tau_switch_px or pack_coarse is None) else pack_coarse
        if pk is not None:
            W, H, n_max, R_n = pk.width, pk.height, pk.n_max, pk.n_rows
            KN = k * n_max
            Wm1, Hm1 = np.float32(W - 1), np.float32(H - 1)
            neg_m = np.float32(-margin)
            Wm1_m = np.float32(W - 1 + float(margin))
            Hm1_m = np.float32(H - 1 + float(margin))
            world = pk.world
            valid = pk.valid
            pt_row_flat = pk.pt_row_flat
            pt_base_flat = pk.pt_base_flat
            frame_bufs = pk.frame_bufs
            frame_usables = pk.frame_usables
            frame_ends = pk.frame_ends
            t2 = np.float32(tau * tau)
            two_t2_rw = (pk.row_weight * np.float32(2.0 * tau * tau)).astype(np.float32)
            rel = rel_buf[:, :n_max, :]
            cam = cam_buf[:, :n_max, :]
            G_cam_full = G_cam_buf[:KN, :]
            dL_df_full = dL_df_buf[:KN]

        for _ in range(cfg.iters_per_stage):
            b1_t *= 0.9
            b2_t *= 0.999
            bc1 = 1.0 - b1_t
            inv_bc2 = np.float32(1.0 / (1.0 - b2_t))

            c_use = np.broadcast_to(c_arr, (k, 3)) if share_center else c_arr
            r_use = np.broadcast_to(r_arr, (k,)) if share_roll else r_arr

            if pk is not None:
                rt, rot_cache = _look_at_rot_np(c_use, t_arr, r_use)
                (
                    d_norm, inv_ld, fx, fy, fz, c_norm, inv_lc, r0x, r0y,
                    rx_r, ry_r, rz_r, dnx, dny, dnz, cr, sr,
                ) = rot_cache

                hf = np.float32(0.5) * f_arr
                tan_hf = np.tan(hf)
                tan_safe = np.maximum(tan_hf, np.float32(1e-8))
                focal = half_H_const / tan_safe
                df_dfov = np.where(
                    tan_hf > 1e-8,
                    np.float32(-0.5) * focal * (np.float32(1.0) + tan_hf * tan_hf) / tan_safe,
                    np.float32(0.0),
                )

                np.subtract(world, c_use[:, None, :], out=rel)
                np.matmul(rel, rt, out=cam)
                cz = cam[:, :, 2]
                inv_z = np.reciprocal(np.where(np.abs(cz) < 1e-8, np.float32(1e-8), cz))
                fiz = inv_z * focal[:, None]
                u = cam[:, :, 0] * fiz + half_W_const
                v = cam[:, :, 1] * fiz + half_H_const

                vis = valid & (cz > 1e-8) & (u >= neg_m) & (u <= Wm1_m) & (v >= neg_m) & (v <= Hm1_m)
                vi = np.flatnonzero(vis)
                nv = vi.size
                if nv > 0:
                    uv = u.ravel()[vi]
                    vv = v.ravel()[vi]
                    uc = np.clip(uv, np.float32(0.0), Wm1)
                    vc_b = np.clip(vv, np.float32(0.0), Hm1)
                    x0 = uc.astype(np.int32)
                    y0 = vc_b.astype(np.int32)
                    wxb = uc - x0
                    wyb = vc_b - y0
                    omx = np.float32(1.0) - wxb
                    omy = np.float32(1.0) - wyb
                    dxo = (x0 < W - 1).astype(np.int32)
                    dyo = (y0 < H - 1).astype(np.int32) * W
                    i00 = y0 * W + x0
                    i01 = i00 + dxo
                    i10 = i00 + dyo
                    i11 = i10 + dxo
                    base_v = pt_base_flat[vi]
                    b00 = base_v + i00
                    b01 = base_v + i01
                    b10 = base_v + i10
                    b11 = base_v + i11

                    a00 = a00_buf[:nv]
                    a01 = a01_buf[:nv]
                    a10 = a10_buf[:nv]
                    a11 = a11_buf[:nv]
                    u00 = u00_buf[:nv]
                    u01 = u01_buf[:nv]
                    u10 = u10_buf[:nv]
                    u11 = u11_buf[:nv]

                    if k == 1:
                        uf = frame_usables[0]
                        fb = frame_bufs[0]
                        np.take(uf, i00, out=u00)
                        np.take(uf, i01, out=u01)
                        np.take(uf, i10, out=u10)
                        np.take(uf, i11, out=u11)
                        np.take(fb, b00, out=a00)
                        np.take(fb, b01, out=a01)
                        np.take(fb, b10, out=a10)
                        np.take(fb, b11, out=a11)
                    else:
                        bounds = np.searchsorted(vi, frame_ends, side="left")
                        prev_b = 0
                        for i in range(k):
                            cur_b = int(bounds[i])
                            if cur_b > prev_b:
                                sl = slice(prev_b, cur_b)
                                uf = frame_usables[i]
                                fb = frame_bufs[i]
                                np.take(uf, i00[sl], out=u00[sl])
                                np.take(uf, i01[sl], out=u01[sl])
                                np.take(uf, i10[sl], out=u10[sl])
                                np.take(uf, i11[sl], out=u11[sl])
                                np.take(fb, b00[sl], out=a00[sl])
                                np.take(fb, b01[sl], out=a01[sl])
                                np.take(fb, b10[sl], out=a10[sl])
                                np.take(fb, b11[sl], out=a11[sl])
                            prev_b = cur_b

                    occ = occ_buf[:nv]
                    occ[:] = omy * (omx * u00 + wxb * u01) + wyb * (omx * u10 + wxb * u11)
                    np.clip(occ, np.float32(0.0), np.float32(1.0), out=occ)

                    top = omx * a00 + wxb * a01
                    bot = omx * a10 + wxb * a11
                    d = omy * top + wyb * bot
                    ridx = pt_row_flat[vi]
                    wsum_r = np.bincount(ridx, weights=occ, minlength=R_n).astype(np.float32)
                    inv_wsum_r = np.where(
                        wsum_r > 1e-8, two_t2_rw / np.maximum(wsum_r, np.float32(1e-8)), np.float32(0.0)
                    )
                    den = d * d + t2
                    dL_dd = (inv_wsum_r[ridx] * occ * d) / (den * den)
                    gu = np.where(
                        (uv >= 0.0) & (uv <= Wm1),
                        dL_dd * (omy * (a01 - a00) + wyb * (a11 - a10)),
                        np.float32(0.0),
                    )
                    gv = np.where(
                        (vv >= 0.0) & (vv <= Hm1),
                        dL_dd * (bot - top),
                        np.float32(0.0),
                    )

                    cam_flat = cam.reshape(KN, 3)
                    cxv = cam_flat[vi, 0]
                    cyv = cam_flat[vi, 1]
                    izv = inv_z.ravel()[vi]
                    fizv = fiz.ravel()[vi]
                    mix = gu * cxv + gv * cyv

                    G_cam_full.fill(0.0)
                    G_cam_full[vi, 0] = gu * fizv
                    G_cam_full[vi, 1] = gv * fizv
                    G_cam_full[vi, 2] = -mix * fizv * izv
                    G_cam = G_cam_full.reshape(k, n_max, 3)
                    g_R = np.matmul(G_cam.transpose(0, 2, 1), rel)
                    sg = G_cam.sum(axis=1)
                    g_c_dir = -np.matmul(rt, sg[:, :, None])[:, :, 0]
                    dL_df_full.fill(0.0)
                    dL_df_full[vi] = mix * izv
                    dL_df = dL_df_full.reshape(k, n_max).sum(axis=1)
                else:
                    g_R = np.zeros((k, 3, 3), dtype=np.float32)
                    g_c_dir = np.zeros((k, 3), dtype=np.float32)
                    dL_df = np.zeros(k, dtype=np.float32)

                grx, gry, grz = g_R[:, 0, 0], g_R[:, 0, 1], g_R[:, 0, 2]
                gdx, gdy, gdz = g_R[:, 1, 0], g_R[:, 1, 1], g_R[:, 1, 2]
                gfx, gfy, gfz = g_R[:, 2, 0], g_R[:, 2, 1], g_R[:, 2, 2]
                g_roll_frame = (grx * dnx + gry * dny + grz * dnz) - (gdx * rx_r + gdy * ry_r + gdz * rz_r)
                gr0x = cr * grx - sr * gdx
                gr0y = cr * gry - sr * gdy
                gd0x = sr * grx + cr * gdx
                gd0y = sr * gry + cr * gdy
                gd0z = sr * grz + cr * gdz
                gfx = gfx + r0y * gd0z
                gfy = gfy - r0x * gd0z
                gfz = gfz + (r0x * gd0y - r0y * gd0x)
                gr0x = gr0x + (gd0y * fz - gd0z * fy)
                gr0y = gr0y + (gd0z * fx - gd0x * fz)
                dot_r0 = np.where(c_norm > 1e-8, gr0x * r0x + gr0y * r0y, np.float32(0.0))
                gc0x = (gr0x - dot_r0 * r0x) * inv_lc
                gc0y = (gr0y - dot_r0 * r0y) * inv_lc
                gfx = gfx + gc0y
                gfy = gfy - gc0x
                dot_f = np.where(d_norm > 1e-8, gfx * fx + gfy * fy + gfz * fz, np.float32(0.0))
                gdvx = (gfx - dot_f * fx) * inv_ld
                gdvy = (gfy - dot_f * fy) * inv_ld
                gdvz = (gfz - dot_f * fz) * inv_ld

                g_c_frame = g_c_dir
                g_c_frame[:, 0] -= gdvx
                g_c_frame[:, 1] -= gdvy
                g_c_frame[:, 2] -= gdvz
                g_c = g_c_frame.sum(axis=0, keepdims=True) if share_center else g_c_frame
                g_t = np.stack([gdvx, gdvy], axis=1)
                g_r = g_roll_frame.sum(axis=0, keepdims=True) if share_roll else g_roll_frame
                g_f = dL_df * df_dfov
            else:
                g_c = np.zeros_like(c_arr)
                g_t = np.zeros_like(t_arr)
                g_r = np.zeros_like(r_arr)
                g_f = np.zeros_like(f_arr)

            # Priors (exact match to _solve_packed)
            g_c = g_c + w_c * (c_arr - c_prior)
            g_t = g_t + w_t * (t_arr - t_prior)
            g_r = g_r + w_r * r_arr
            g_f = g_f + w_fp * (f_arr - f_prior)
            g_f = g_f + w_fb * (
                np.maximum(f_arr - f_max, np.float32(0.0)) - np.maximum(f_min - f_arr, np.float32(0.0))
            )

            # Exact Adam update + physical clamps
            mc = b1 * mc + om_b1 * g_c
            vc = b2 * vc + om_b2 * (g_c * g_c)
            c_arr -= np.float32(cfg.lr_center_inches / bc1) * mc / (np.sqrt(vc * inv_bc2) + eps)

            mt = b1 * mt + om_b1 * g_t
            vt = b2 * vt + om_b2 * (g_t * g_t)
            t_arr -= np.float32(cfg.lr_target_inches / bc1) * mt / (np.sqrt(vt * inv_bc2) + eps)

            mr = b1 * mr + om_b1 * g_r
            vr = b2 * vr + om_b2 * (g_r * g_r)
            r_arr -= np.float32(cfg.lr_roll_rad / bc1) * mr / (np.sqrt(vr * inv_bc2) + eps)

            mf = b1 * mf + om_b1 * g_f
            vf = b2 * vf + om_b2 * (g_f * g_f)
            f_arr -= np.float32(cfg.lr_fov_rad / bc1) * mf / (np.sqrt(vf * inv_bc2) + eps)

            np.clip(f_arr, f_min, f_max, out=f_arr)
            np.minimum(c_arr[:, 2], min_h, out=c_arr[:, 2])

    center_full = np.broadcast_to(c_arr, (k, 3)) if share_center else c_arr
    roll_full = np.broadcast_to(r_arr, (k,)) if share_roll else r_arr

    if pack is not None:
        medians, p90s, per_feature, npts = _chunk_residual_stats_fast(
            center_full, t_arr, roll_full, f_arr, pack
        )
    else:
        medians = np.full(k, float("nan"))
        p90s = np.full(k, float("nan"))
        per_feature = [{} for _ in range(k)]
        npts = np.zeros(k, dtype=int)

    h_np_all = _homography_batched_np(
        center_full, t_arr, roll_full, f_arr, frames[0].width, frames[0].height
    )
    solutions: list[FrameSolution] = []
    for i, fr in enumerate(frames):
        h_np = h_np_all[i]
        h_inv = np.linalg.inv(h_np)
        h_inv = h_inv / h_inv[2, 2]
        median = float(medians[i])
        prior_dev = _prior_deviation_px(h_np, fr.prior_homography, fr.width, fr.height)
        conf = 1.0 / (1.0 + median / _CONFIDENCE_SCALE_PX) if math.isfinite(median) else 0.0
        solutions.append(
            FrameSolution(
                center_inches=(float(center_full[i, 0]), float(center_full[i, 1]), float(center_full[i, 2])),
                target_xy_inches=(float(t_arr[i, 0]), float(t_arr[i, 1])),
                roll_deg=float(math.degrees(float(roll_full[i]))),
                fov_deg=float(math.degrees(float(f_arr[i]))),
                homography_rink_to_image=h_np,
                homography_image_to_rink=h_inv,
                median_residual_px=median,
                p90_residual_px=float(p90s[i]),
                per_feature_median_px=per_feature[i],
                num_primitive_points=int(npts[i]),
                camera_confidence=conf,
                prior_deviation_px=prior_dev,
                clip_id=fr.clip_id,
                frame_index=fr.frame_index,
                video_time_sec=fr.video_time_sec,
            )
        )
    centers = [tuple(float(v) for v in row) for row in c_arr]
    return solutions, centers


def _solve_packed(
    frames: list[FrameInput],
    center_inits: list[tuple[float, float, float]],
    per_inits: list[_PerFrameInit],
    cfg: SamCameraSolverConfig,
    *,
    need_coarse: bool,
    share_center: bool = False,
    share_roll: bool = False,
    center_prior_weight: float | None = None,
    fast: bool | None = None,
) -> tuple[list[FrameSolution], list[tuple[float, float, float]]]:
    """The one packed optimizer behind every batched solve mode.

    Four leaf tensors -- center rows ``[C, 3]``, targets ``[K, 2]``, roll rows
    ``[R]``, fovs ``[K]`` (C/R are 1 when shared, K otherwise) -- in the SAME
    four Adam parameter groups and learning rates as the sequential
    ``solver._optimize``, so the optimizer semantics (including epsilon) are
    identical; only the loss evaluation is vectorized across frames.
    """
    if not frames:
        return [], []
    device = torch.device(cfg.device)
    if fast_sam_camera_enabled(fast) and device.type == "cpu":
        return _solve_packed_fast(
            frames,
            center_inits,
            per_inits,
            cfg,
            need_coarse=need_coarse,
            share_center=share_center,
            share_roll=share_roll,
            center_prior_weight=center_prior_weight,
        )
    k = len(frames)
    pack = build_chunk_pack(frames, cfg.feature_weights, fine=True)
    if pack is not None:
        pack = pack.to(device)
    pack_coarse = None
    if need_coarse and pack is not None:
        pack_coarse = build_chunk_pack(frames, cfg.feature_weights, fine=False).to(device)
    dtype = torch.float32

    c_rows = 1 if share_center else k
    r_rows = 1 if share_roll else k
    if len(center_inits) != c_rows:
        raise ValueError(f"expected {c_rows} center init row(s), got {len(center_inits)}")
    roll_inits = [pi[1] for pi in per_inits]
    if share_roll:
        roll_inits = [float(np.median(roll_inits))]

    center_rows_t = torch.tensor([list(c) for c in center_inits], dtype=dtype, device=device, requires_grad=True)
    target_t = torch.tensor([[pi[0][0], pi[0][1]] for pi in per_inits], dtype=dtype, device=device, requires_grad=True)
    roll_t = torch.tensor(roll_inits, dtype=dtype, device=device, requires_grad=True)
    fov_t = torch.tensor([pi[2] for pi in per_inits], dtype=dtype, device=device, requires_grad=True)
    optimizer = torch.optim.Adam(
        [
            {"params": [center_rows_t], "lr": cfg.lr_center_inches},
            {"params": [target_t], "lr": cfg.lr_target_inches},
            {"params": [roll_t], "lr": cfg.lr_roll_rad},
            {"params": [fov_t], "lr": cfg.lr_fov_rad},
        ]
    )

    center_prior = center_rows_t.detach().clone()
    target_prior = torch.tensor([list(fr.init_target_xy) for fr in frames], dtype=dtype, device=device)
    fov_prior = torch.tensor([math.radians(fr.init_fov_deg) for fr in frames], dtype=dtype, device=device)
    fov_min, fov_max = math.radians(cfg.fov_min_deg), math.radians(cfg.fov_max_deg)
    w_center = cfg.single_frame_center_prior_weight if center_prior_weight is None else center_prior_weight

    def _views():
        center = center_rows_t.expand(k, 3) if share_center else center_rows_t
        roll = roll_t.expand(k) if share_roll else roll_t
        return center, roll

    for tau in cfg.tau_schedule:
        # Hybrid targeting, same rule as the sequential solver: wide filled-mask
        # fields for the coarse stages, centerline/centroid fields once tau is fine.
        stage_pack = pack if (tau <= cfg.fine_tau_switch_px or pack_coarse is None) else pack_coarse
        for _ in range(cfg.iters_per_stage):
            optimizer.zero_grad(set_to_none=True)
            center, roll = _views()
            loss = (
                (
                    _chunk_data_loss(center, target_t, roll, fov_t, stage_pack, tau)
                    if pack is not None
                    else center_rows_t.sum() * 0.0 + target_t.sum() * 0.0 + roll_t.sum() * 0.0 + fov_t.sum() * 0.0
                )
                + cfg.target_prior_weight * (((target_t - target_prior) / cfg.target_prior_scale_inches) ** 2).sum()
                + cfg.fov_prior_weight * (((fov_t - fov_prior) / fov_prior) ** 2).sum()
                + cfg.fov_bound_weight
                * (torch.relu(fov_min - fov_t) ** 2 + torch.relu(fov_t - fov_max) ** 2).sum()
                + cfg.roll_prior_weight * ((roll_t / cfg.roll_prior_scale_rad) ** 2).sum()
                + w_center * (((center_rows_t - center_prior) / cfg.center_prior_scale_inches) ** 2).sum()
            )
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                fov_t.clamp_(fov_min, fov_max)
                center_rows_t[:, 2].clamp_(max=-cfg.min_height_inches)

    with torch.no_grad():
        center, roll = _views()
        target = target_t
        fov = fov_t
        _center_rows = center_rows_t
        if pack is not None:
            medians, p90s, per_feature, npts = _chunk_residual_stats(center, target, roll, fov, pack)
        else:
            medians = np.full(k, float("nan"))
            p90s = np.full(k, float("nan"))
            per_feature = [{} for _ in range(k)]
            npts = np.zeros(k, dtype=int)
        h_all = _homography_batched(center, target, roll, fov, frames[0].width, frames[0].height)
        h_np_all = h_all.cpu().numpy().astype(np.float64)
        center_np = center.cpu().numpy()
        target_np = target.cpu().numpy()
        roll_np = roll.cpu().numpy() if roll.dim() else np.full(k, float(roll))
        fov_np = fov.cpu().numpy()
        center_rows_np = _center_rows.cpu().numpy()

    solutions: list[FrameSolution] = []
    for i, fr in enumerate(frames):
        h_np = h_np_all[i]
        h_inv = np.linalg.inv(h_np)
        h_inv = h_inv / h_inv[2, 2]
        median = float(medians[i])
        prior_dev = _prior_deviation_px(h_np, fr.prior_homography, fr.width, fr.height)
        conf = 1.0 / (1.0 + median / _CONFIDENCE_SCALE_PX) if math.isfinite(median) else 0.0
        solutions.append(
            FrameSolution(
                center_inches=(float(center_np[i, 0]), float(center_np[i, 1]), float(center_np[i, 2])),
                target_xy_inches=(float(target_np[i, 0]), float(target_np[i, 1])),
                roll_deg=float(math.degrees(roll_np[i])),
                fov_deg=float(math.degrees(fov_np[i])),
                homography_rink_to_image=h_np,
                homography_image_to_rink=h_inv,
                median_residual_px=median,
                p90_residual_px=float(p90s[i]),
                per_feature_median_px=per_feature[i],
                num_primitive_points=int(npts[i]),
                camera_confidence=conf,
                prior_deviation_px=prior_dev,
                clip_id=fr.clip_id,
                frame_index=fr.frame_index,
                video_time_sec=fr.video_time_sec,
            )
        )
    centers = [tuple(float(v) for v in row) for row in center_rows_np]
    return solutions, centers
