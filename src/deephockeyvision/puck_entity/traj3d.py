"""Unified 30 Hz 3D airborne and continuous puck trajectory refiner (PuckTrajNet3D).

Operates on uniform-30 Hz sequences over calibrated pinhole camera rays,
30 Hz re-tracked puck trajectories, top-3 raw pre-lifted candidates with
3D ray-to-grid and ray-to-stick intersections, 30 Hz interpolated 2D+Time
puck-density maps, and top-3 player trajectories with stick and event cues.

For arbitrarily long full-game live-play segments (longer than 16 s / 480
frames at 30 Hz), ``infer_traj3d_tiled`` automatically partitions the sequence
into overlapping 16.0 s windows (480 frames, 240-frame stride, 120-frame
left/right context margins) so temporal attention stays strictly within the
trained positional range and O(L) memory footprint.
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from deephockeyvision.puck_entity.airborne_3d import (
    AIRBORNE_FEAT_DIM,
    DEFAULT_PRELIFT_H_IN,
    FREE_GRID_CELL_IN,
    FREE_GRID_H,
    FREE_GRID_W,
    RINK_CORNER_R_IN,
    RINK_L_IN,
    RINK_W_IN,
    extract_airborne_features_30hz,
)
from deephockeyvision.puck_entity.unified_xy import (
    GOAL_CAGE_DEPTH_IN,
    GOAL_LINE_LEFT_X,
    GOAL_LINE_RIGHT_X,
    GOAL_POST_Y_HI,
    GOAL_POST_Y_LO,
)
from deephockeyvision.tracking.puck_track import PuckCandidateObs, PuckTrackFrame, PuckTrackResult

TRAJ3D_FEAT_DIM = AIRBORNE_FEAT_DIM + 16 + 30 + 30 + 2  # = 120
TRAJ3D_TILE_FRAMES = 480    # 16.0 s at 30 Hz (matches 16 s EntityPuck training window)
TRAJ3D_TILE_STRIDE = 240    # 8.0 s step (interior 8.0 s kept well contextualized)
TRAJ3D_TILE_MARGIN = 120    # 4.0 s left/right context margin
DEFAULT_TRAJ3D_SIL_TAU = 0.70
# Cutaway & supersonic silent-recovery teleport guard.
# Promoted default True (guard_cutaways=False / cutaway_guard=False rolls back bit-identically).
DEFAULT_TRAJ3D_CUTAWAY_GUARD: bool = True
DEFAULT_TRAJ3D_MAX_SIL_SPEED_IN_S: float = 2500.0
DEFAULT_TRAJ3D_SIL_STEP_SLACK_IN: float = 36.0
DEFAULT_TRAJ3D_SIL_ANCHOR_DT_S: float = 0.50
DEFAULT_TRAJ3D_NB_10HZ_TOL_S: float = 0.055

# Emitted Traj3D rounded-rink ray-exit wall-clamp & track-endpoint height-spike guard.
# Promoted default True (2026-12-15, Tier A); set HOCKEYVISION_TRAJ3D_EMITTED_GUARD=0 or
# traj3d_emitted_guard=False to roll back bit-identically.
DEFAULT_TRAJ3D_EMITTED_GUARD: bool = True
DEFAULT_TRAJ3D_WALL_OVERSHOOT_IN: float = 24.0
DEFAULT_TRAJ3D_WALL_P24_MAX: float = 0.80
DEFAULT_TRAJ3D_WALL_TAIL_DH_MIN: float = 24.0
DEFAULT_TRAJ3D_WALL_TAIL_P24_MAX: float = 0.80
DEFAULT_TRAJ3D_WALL_TAIL_RADIUS: int = 8
DEFAULT_TRAJ3D_EP_MAX_RUN: int = 3
DEFAULT_TRAJ3D_EP_MIN_DH_IN: float = 15.0
DEFAULT_TRAJ3D_EP_MARGIN: int = 2
DEFAULT_TRAJ3D_EP_P24_MAX: float = 0.85
DEFAULT_TRAJ3D_EP_MIN_JMP_EXCESS_IN: float = 25.0
DEFAULT_TRAJ3D_EP_MIN_DDH_IN: float = 8.0

# Emitted Traj3D goal-cage ray-exit height guard.
# Promoted default True (2026-12-16, Tier A); set HOCKEYVISION_TRAJ3D_GOAL_CAGE_GUARD=0 or
# traj3d_goal_cage_guard=False to roll back bit-identically.
DEFAULT_TRAJ3D_GOAL_CAGE_GUARD: bool = True
GOAL_CROSSBAR_H_IN: float = 48.0
DEFAULT_TRAJ3D_CAGE_MIN_CHORD_IN: float = 6.0
DEFAULT_TRAJ3D_CAGE_P24_MAX: float = 0.85
DEFAULT_TRAJ3D_CAGE_TAIL_RADIUS: int = 4
DEFAULT_TRAJ3D_CAGE_TAIL_DH_MIN: float = 20.0
DEFAULT_TRAJ3D_RINK_MARGIN_IN: float = 0.5


def traj3d_emitted_guard_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether the Traj3D emitted wall-overshoot & endpoint dh-spike guard is enabled."""
    if explicit is not None:
        return bool(explicit)
    env = os.environ.get("HOCKEYVISION_TRAJ3D_EMITTED_GUARD")
    if env is not None and env.strip() != "":
        return env.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_TRAJ3D_EMITTED_GUARD)


def traj3d_goal_cage_guard_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether the Traj3D emitted goal-cage ray-exit height guard is enabled."""
    if explicit is not None:
        return bool(explicit)
    env = os.environ.get("HOCKEYVISION_TRAJ3D_GOAL_CAGE_GUARD")
    if env is not None and env.strip() != "":
        return env.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_TRAJ3D_GOAL_CAGE_GUARD)


def ray_goal_cage_intersection(
    x0: float,
    y0: float,
    vx: float,
    vy: float,
    *,
    h0: float = DEFAULT_PRELIFT_H_IN,
    h_max: float = GOAL_CROSSBAR_H_IN,
) -> tuple[str | None, float, float, float]:
    """Intersect 3D pinhole ray ``P(h) = (x0 + (h-h0)*vx, y0 + (h-h0)*vy, h)`` with NHL goal cages.

    Uses the exact unpadded regulation NHL goal-cage footprint from ``unified_xy.py``
    (``[88, 132]`` left, ``[2268, 2312]`` right, ``y in [474, 546]``, ``h in [0, 48]`` in).

    Returns ``(side, h_enter_in, h_exit_in, chord_3d_in)`` or ``(None, 0.0, 0.0, 0.0)``.
    """
    cages = (
        ("left", GOAL_LINE_LEFT_X - GOAL_CAGE_DEPTH_IN, GOAL_LINE_LEFT_X),
        ("right", GOAL_LINE_RIGHT_X, GOAL_LINE_RIGHT_X + GOAL_CAGE_DEPTH_IN),
    )
    for side, x_lo, x_hi in cages:
        t_lo = -h0
        t_hi = h_max - h0
        if abs(vx) < 1e-9:
            if not (x_lo <= x0 <= x_hi):
                continue
        else:
            tx1 = (x_lo - x0) / vx
            tx2 = (x_hi - x0) / vx
            if tx1 > tx2:
                tx1, tx2 = tx2, tx1
            t_lo = max(t_lo, tx1)
            t_hi = min(t_hi, tx2)
        if t_lo > t_hi:
            continue
        if abs(vy) < 1e-9:
            if not (GOAL_POST_Y_LO <= y0 <= GOAL_POST_Y_HI):
                continue
        else:
            ty1 = (GOAL_POST_Y_LO - y0) / vy
            ty2 = (GOAL_POST_Y_HI - y0) / vy
            if ty1 > ty2:
                ty1, ty2 = ty2, ty1
            t_lo = max(t_lo, ty1)
            t_hi = min(t_hi, ty2)
        if t_lo <= t_hi:
            dt = t_hi - t_lo
            chord_3d = math.sqrt((vx * dt) ** 2 + (vy * dt) ** 2 + dt * dt)
            return side, float(h0 + t_lo), float(h0 + t_hi), float(chord_3d)
    return None, 0.0, 0.0, 0.0


def guard_traj3d_goal_cage_outputs(
    feat_pack: Mapping[str, np.ndarray],
    traj_out: Mapping[str, np.ndarray],
    *,
    crossbar_h_in: float = GOAL_CROSSBAR_H_IN,
    min_chord_in: float = DEFAULT_TRAJ3D_CAGE_MIN_CHORD_IN,
    p24_max: float = DEFAULT_TRAJ3D_CAGE_P24_MAX,
    tail_radius: int = DEFAULT_TRAJ3D_CAGE_TAIL_RADIUS,
    tail_dh_min: float = DEFAULT_TRAJ3D_CAGE_TAIL_DH_MIN,
    prelift_h_in: float = DEFAULT_PRELIFT_H_IN,
) -> dict[str, np.ndarray]:
    """Clamp emitted ``PuckTrajNet3D`` height hallucinations that exit an NHL goal cage above the crossbar.

    When a puck sits in the goal netting, its 2D ground-plane projection lies inside or behind
    the goal cage, and its 3D pinhole ray pierces the physical NHL goal cage
    (``72 in`` wide x ``44 in`` deep x ``48 in`` high). If ``PuckTrajNet3D`` predicts an
    unphysical ``h = prelift_h + dh > 48 in`` along that ray (with ``p_le24 < p24_max`` and a
    substantial ray chord inside the cage), the projected puck shoots 15-25 ft out of the net
    onto empty slot ice. Clamping ``h`` back to the midpoint of the ray's intersection with the
    cage interior keeps the puck physically inside the net while leaving bar-down / crossbar
    shots (``h <= 48 in``) and high open-ice shots outside the cage completely untouched.
    """
    valid = feat_pack["valid"]
    n_len = int(len(valid))
    if n_len == 0:
        return dict(traj_out)

    p0 = feat_pack["p0_xy"]
    ray_dir = feat_pack.get("ray_dir")
    if ray_dir is None:
        return dict(traj_out)
    fl_in = traj_out["full_xy"]
    em3_in = traj_out["em_3d_xy"]
    dh_in = traj_out["dh"]
    p24 = traj_out["p_le24"]

    cage_core = np.zeros((n_len,), dtype=bool)
    cage_hit = np.zeros((n_len,), dtype=bool)
    cage_h_mid = np.zeros((n_len,), dtype=np.float32)
    cage_h_ext = np.zeros((n_len,), dtype=np.float32)

    for k in range(n_len):
        if not bool(valid[k]):
            continue
        vx = float(ray_dir[k, 0])
        vy = float(ray_dir[k, 1])
        if abs(vx) < 1e-9 and abs(vy) < 1e-9:
            continue
        side, h_ent, h_ext, chord = ray_goal_cage_intersection(
            float(p0[k, 0]),
            float(p0[k, 1]),
            vx,
            vy,
            h0=prelift_h_in,
            h_max=crossbar_h_in,
        )
        if side is None or chord < min_chord_in:
            continue
        cage_hit[k] = True
        cage_h_mid[k] = 0.5 * (h_ent + h_ext)
        cage_h_ext[k] = h_ext
        h_abs = prelift_h_in + float(dh_in[k])
        if h_abs > crossbar_h_in and float(p24[k]) < p24_max:
            cage_core[k] = True

    if not bool(cage_core.any()):
        return dict(traj_out)

    clamp_mask = cage_core.copy()
    if tail_radius > 0:
        for k in np.flatnonzero(cage_core):
            ki = int(k)
            for step in (-1, 1):
                for d_idx in range(1, tail_radius + 1):
                    j = ki + step * d_idx
                    if not (0 <= j < n_len) or not bool(valid[j]):
                        break
                    if not bool(cage_hit[j]) or float(dh_in[j]) < tail_dh_min:
                        break
                    if clamp_mask[j] or float(p24[j]) >= p24_max:
                        continue
                    h_abs_j = prelift_h_in + float(dh_in[j])
                    if h_abs_j > float(cage_h_ext[j]) + 6.0:
                        clamp_mask[j] = True

    fl = fl_in.astype(np.float32, copy=True)
    em3 = em3_in.astype(np.float32, copy=True)
    dh = dh_in.astype(np.float32, copy=True)
    for k in np.flatnonzero(clamp_mask):
        ki = int(k)
        dh_new = max(0.0, float(cage_h_mid[ki]) - prelift_h_in)
        px = float(np.clip(float(p0[ki, 0]) + dh_new * float(ray_dir[ki, 0]), 0.0, RINK_L_IN))
        py = float(np.clip(float(p0[ki, 1]) + dh_new * float(ray_dir[ki, 1]), 0.0, RINK_W_IN))
        fl[ki, 0] = px
        fl[ki, 1] = py
        em3[ki, 0] = px
        em3[ki, 1] = py
        dh[ki] = dh_new

    out = dict(traj_out)
    out["full_xy"] = fl
    out["em_3d_xy"] = em3
    out["dh"] = dh
    return out


def rink_signed_dist_out(x_in: float, y_in: float) -> float:
    """Signed distance (in) outside the 2400x1020 rounded-corner (R=336 in) NHL rink boundary.

    Returns ``<= 0.0`` inside or on the boards, and ``> 0.0`` outside the physical boards.
    """
    r = RINK_CORNER_R_IN
    dx = max(0.0, r - x_in, x_in - (RINK_L_IN - r))
    dy = max(0.0, r - y_in, y_in - (RINK_W_IN - r))
    if dx > 0.0 and dy > 0.0:
        return math.hypot(dx, dy) - r
    return max(-x_in, x_in - RINK_L_IN, -y_in, y_in - RINK_W_IN)


def project_xy_to_rounded_rink_np(
    xy: np.ndarray,
    *,
    margin_in: float = DEFAULT_TRAJ3D_RINK_MARGIN_IN,
) -> np.ndarray:
    """Exact Euclidean projection of ``(..., 2)`` rink coordinates onto the rounded NHL rink interior.

    A rounded rectangle ``[0, 2400] x [0, 1020]`` with corner radius ``R = 336 in`` is the
    Minkowski sum of the inner core ``[R, L-R] x [R, W-R]`` and the disk of radius ``R``.
    Clamping radially to ``R_eff = R - margin_in`` keeps every finite point strictly inside
    the physical boards (including all four corner arcs) while leaving interior points untouched.
    """
    arr = np.asarray(xy, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()
    r = float(RINK_CORNER_R_IN)
    r_eff = max(1.0, r - float(margin_in))
    x = arr[..., 0]
    y = arr[..., 1]
    finite = np.isfinite(x) & np.isfinite(y)
    cx = np.clip(x, r, float(RINK_L_IN) - r)
    cy = np.clip(y, r, float(RINK_W_IN) - r)
    dx = x - cx
    dy = y - cy
    dist = np.hypot(dx, dy)
    scale = np.where(dist > r_eff, r_eff / np.maximum(dist, 1e-6), 1.0).astype(np.float32)
    px = np.where(finite, cx + dx * scale, x).astype(np.float32)
    py = np.where(finite, cy + dy * scale, y).astype(np.float32)
    return np.stack([px, py], axis=-1)


def guard_traj3d_emitted_outputs(
    feat_pack: Mapping[str, np.ndarray],
    traj_out: Mapping[str, np.ndarray],
    *,
    wall_overshoot_in: float = DEFAULT_TRAJ3D_WALL_OVERSHOOT_IN,
    wall_p24_max: float = DEFAULT_TRAJ3D_WALL_P24_MAX,
    wall_tail_dh_min: float = DEFAULT_TRAJ3D_WALL_TAIL_DH_MIN,
    wall_tail_p24_max: float = DEFAULT_TRAJ3D_WALL_TAIL_P24_MAX,
    wall_tail_radius: int = DEFAULT_TRAJ3D_WALL_TAIL_RADIUS,
    endpoint_max_run: int = DEFAULT_TRAJ3D_EP_MAX_RUN,
    endpoint_min_dh_in: float = DEFAULT_TRAJ3D_EP_MIN_DH_IN,
    endpoint_margin: int = DEFAULT_TRAJ3D_EP_MARGIN,
    endpoint_p24_max: float = DEFAULT_TRAJ3D_EP_P24_MAX,
    endpoint_min_jmp_excess_in: float = DEFAULT_TRAJ3D_EP_MIN_JMP_EXCESS_IN,
    endpoint_min_ddh_in: float = DEFAULT_TRAJ3D_EP_MIN_DDH_IN,
) -> dict[str, np.ndarray]:
    """Guard emitted 30 Hz ``PuckTrajNet3D`` coordinates against two physical artifacts:

    1. **Out-of-rink ray-exit wall-clamps:** when an interior 30 Hz detection ``p0_xy``
       is ray-lifted ``> wall_overshoot_in`` outside the rounded NHL rink boundary with
       ``p_le24 < wall_p24_max`` (and contiguous near-wall tails of the same high-``dh``
       run), revert to ``p0_xy`` (``dh = 0``) instead of clamping onto the boards.
    2. **Track-endpoint unphysical ``dh`` spikes:** when a short ``<= endpoint_max_run``
       height run (``dh >= endpoint_min_dh_in``) within ``endpoint_margin`` frames of a
       silent transition injects an unphysical 1-frame step jump relative to ``p0_xy``
       (``step_full - step_p0 >= endpoint_min_jmp_excess_in`` and
       ``|delta_dh| >= endpoint_min_ddh_in``), revert frames with ``p_le24 < endpoint_p24_max``
       to ``p0_xy``. Smooth airborne descents at endpoints remain untouched.
    """
    valid = feat_pack["valid"]
    n_len = int(len(valid))
    if n_len == 0:
        return dict(traj_out)

    p0 = feat_pack["p0_xy"]
    fl_in = traj_out["full_xy"]
    em3_in = traj_out["em_3d_xy"]
    dh_in = traj_out["dh"]
    p24 = traj_out["p_le24"]

    p0_in = np.zeros((n_len,), dtype=bool)
    out_dist = np.zeros((n_len,), dtype=np.float32)
    wall_core = np.zeros((n_len,), dtype=bool)
    for k in range(n_len):
        if not bool(valid[k]):
            continue
        p0_in[k] = rink_signed_dist_out(float(p0[k, 0]), float(p0[k, 1])) <= -4.0
        out_dist[k] = rink_signed_dist_out(float(em3_in[k, 0]), float(em3_in[k, 1]))
        if p0_in[k] and out_dist[k] > wall_overshoot_in and float(p24[k]) < wall_p24_max:
            wall_core[k] = True

    wall_veto = wall_core.copy()
    if bool(wall_core.any()) and wall_tail_radius > 0:
        for k in np.flatnonzero(wall_core):
            ki = int(k)
            for step in (-1, 1):
                for d_idx in range(1, wall_tail_radius + 1):
                    j = ki + step * d_idx
                    if not (0 <= j < n_len):
                        break
                    if not bool(valid[j]) or float(dh_in[j]) < wall_tail_dh_min:
                        break
                    if wall_veto[j] or not bool(p0_in[j]) or float(p24[j]) >= wall_tail_p24_max:
                        continue
                    near_wall = (
                        out_dist[j] > -12.0
                        or float(fl_in[j, 1]) >= (RINK_W_IN - 5.0)
                        or float(fl_in[j, 1]) <= 5.0
                        or float(fl_in[j, 0]) <= 5.0
                        or float(fl_in[j, 0]) >= (RINK_L_IN - 5.0)
                    )
                    if near_wall:
                        wall_veto[j] = True

    ep_veto = np.zeros((n_len,), dtype=bool)
    if endpoint_max_run > 0:
        dist_to_end = np.full((n_len,), 999, dtype=np.int32)
        d_l = 0
        for k in range(n_len):
            if bool(valid[k]):
                if d_l < dist_to_end[k]:
                    dist_to_end[k] = d_l
                d_l += 1
            else:
                d_l = 0
        d_r = 0
        for k in range(n_len - 1, -1, -1):
            if bool(valid[k]):
                if d_r < dist_to_end[k]:
                    dist_to_end[k] = d_r
                d_r += 1
            else:
                d_r = 0

        rs = -1
        for k in range(n_len + 1):
            if k < n_len and bool(valid[k]) and float(dh_in[k]) >= endpoint_min_dh_in:
                if rs < 0:
                    rs = k
            else:
                if rs >= 0:
                    re = k
                    rlen = re - rs
                    if rlen <= endpoint_max_run and int(dist_to_end[rs:re].min()) <= endpoint_margin:
                        max_jmp_ex = 0.0
                        max_ddh = 0.0
                        for j in range(rs, re):
                            for nb in (j - 1, j + 1):
                                if 0 <= nb < n_len and bool(valid[nb]):
                                    nb_jmp = math.hypot(
                                        float(fl_in[j, 0] - fl_in[nb, 0]),
                                        float(fl_in[j, 1] - fl_in[nb, 1]),
                                    )
                                    p0_jmp = math.hypot(
                                        float(p0[j, 0] - p0[nb, 0]),
                                        float(p0[j, 1] - p0[nb, 1]),
                                    )
                                    ex = nb_jmp - p0_jmp
                                    if ex > max_jmp_ex:
                                        max_jmp_ex = ex
                                    ddh = abs(float(dh_in[j]) - float(dh_in[nb]))
                                    if ddh > max_ddh:
                                        max_ddh = ddh
                        if max_jmp_ex >= endpoint_min_jmp_excess_in and max_ddh >= endpoint_min_ddh_in:
                            for j in range(rs, re):
                                if float(p24[j]) < endpoint_p24_max:
                                    ep_veto[j] = True
                    rs = -1

    veto = wall_veto | ep_veto
    if not bool(veto.any()):
        return dict(traj_out)

    fl = fl_in.astype(np.float32, copy=True)
    em3 = em3_in.astype(np.float32, copy=True)
    dh = dh_in.astype(np.float32, copy=True)
    for k in np.flatnonzero(veto):
        ki = int(k)
        px = float(np.clip(float(p0[ki, 0]), 0.0, RINK_L_IN))
        py = float(np.clip(float(p0[ki, 1]), 0.0, RINK_W_IN))
        fl[ki, 0] = px
        fl[ki, 1] = py
        em3[ki, 0] = px
        em3[ki, 1] = py
        dh[ki] = 0.0

    out = dict(traj_out)
    out["full_xy"] = fl
    out["em_3d_xy"] = em3
    out["dh"] = dh
    return out


@dataclass(frozen=True)
class Traj3DModelConfig:
    in_dim: int = TRAJ3D_FEAT_DIM
    hidden: int = 160
    n_heads: int = 4
    n_attn_layers: int = 2
    dropout: float = 0.15
    max_dh_in: float = 78.0
    max_res_xy_in: float = 360.0
    prelift_h_in: float = DEFAULT_PRELIFT_H_IN

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ray_closest_point(
    x0: float,
    y0: float,
    tx: float,
    ty: float,
    cx: float,
    cy: float,
    h_cam: float,
    h_min: float = 0.0,
    h_max: float = 84.0,
) -> tuple[float, float, float, float]:
    """Return ``(d_perp, h_clamped, px, py)`` along camera ray ``P(h)`` closest to ``(tx, ty)``."""
    vx, vy = cx - x0, cy - y0
    v2 = vx * vx + vy * vy
    if v2 < 1e-6 or h_cam < 10.0:
        return math.hypot(x0 - tx, y0 - ty), 0.0, x0, y0
    h_raw = (((tx - x0) * vx + (ty - y0) * vy) / v2) * h_cam
    h_cl = max(h_min, min(h_max, h_raw))
    a = h_cl / h_cam
    px = x0 + a * vx
    py = y0 + a * vy
    return math.hypot(px - tx, py - ty), h_cl, px, py


def extract_traj3d_features_30hz(
    res: PuckTrackResult,
    lifted_cpf: Sequence[tuple[int, float, Sequence[PuckCandidateObs]]],
    cam_by_fi: Mapping[int, tuple[float, float, float]],
    vt_10hz: np.ndarray,
    fg_10hz: np.ndarray,
    own_10hz: np.ndarray | None = None,
    stick_10hz: np.ndarray | None = None,
    pxy_10hz: np.ndarray | None = None,
    pres_10hz: np.ndarray | None = None,
    *,
    rel_10hz: np.ndarray | None = None,
    rec_10hz: np.ndarray | None = None,
    ctrl_10hz: np.ndarray | None = None,
    sticks_per_frame_10hz: Sequence[Sequence[tuple[float, float, float]]] | None = None,
    players_per_frame_10hz: Sequence[Sequence[tuple[Any, ...]]] | None = None,
    p_free_10hz: np.ndarray | None = None,
    prelift_h: float = DEFAULT_PRELIFT_H_IN,
) -> dict[str, np.ndarray]:
    """Build uniform-30 Hz feature tensor ``(L, 120)`` and exact ray/anchor arrays.

    Supports either fixed-slot 10 Hz arrays (clip mode) or per-frame player lists
    ``players_per_frame_10hz`` (tiled full-game segment mode where each entry is
    either a 10-tuple ``(track_id, own_prob, px, py, sx, sy, vx, vy, rel_prob, rec_prob)``
    for exact cross-frame interpolation or a 9-tuple without ``track_id``).
    """
    frame_times = [(int(fi), float(tv)) for fi, tv, _ in lifted_cpf]
    base = extract_airborne_features_30hz(
        frame_times=frame_times,
        track_frames=res.frames,
        camera_centers_by_fi=cam_by_fi,
        video_times_10hz=vt_10hz,
        free_grid_probs=fg_10hz,
        own_probs=own_10hz,
        stick_off=stick_10hz,
        player_xy=pxy_10hz,
        player_present=pres_10hz,
        sticks_per_frame_10hz=sticks_per_frame_10hz,
        prelift_h=prelift_h,
    )
    f42 = base["feats"]
    L = f42.shape[0]
    fis = base["fi"]
    ts_30 = np.asarray([tv for _fi, tv in frame_times], dtype=np.float32)
    em_valid = base["em_mask"]
    p0_xy = np.stack([base["x0"], base["y0"]], axis=-1).astype(np.float32)
    rx = base["rx"].astype(np.float32)
    ry = base["ry"].astype(np.float32)
    hc_eff = base["hc_eff"].astype(np.float32)
    if L == 0:
        return {
            **base,
            "frame_indices": fis,
            "t_sec": ts_30,
            "valid": em_valid,
            "p0_xy": p0_xy,
            "feats": np.zeros((0, TRAJ3D_FEAT_DIM), dtype=np.float32),
            "base_xy": np.zeros((0, 2), dtype=np.float32),
            "ray_dir": np.zeros((0, 2), dtype=np.float32),
        }

    cpf_by_fi = {int(fi): (float(tv), cands) for fi, tv, cands in lifted_cpf}
    fmap = {int(f.frame_index): f for f in res.frames}

    denom_h = np.maximum(hc_eff, 30.0)
    ray_dir = np.where(
        em_valid[:, None] & (hc_eff[:, None] > 10.0),
        np.stack([rx / denom_h, ry / denom_h], axis=-1),
        0.0,
    ).astype(np.float32)

    T10 = len(vt_10hz)
    xs_c = (np.arange(FREE_GRID_W, dtype=np.float32) + 0.5) * FREE_GRID_CELL_IN
    ys_c = (np.arange(FREE_GRID_H, dtype=np.float32) + 0.5) * FREE_GRID_CELL_IN
    fg_sub_10 = np.zeros((T10, 2), dtype=np.float32)
    fg_exp_10 = np.zeros((T10, 2), dtype=np.float32)
    fg_std_10 = np.zeros((T10, 2), dtype=np.float32)
    fg_pk_10 = np.zeros((T10,), dtype=np.float32)
    fg_ent_10 = np.zeros((T10,), dtype=np.float32)
    for t in range(T10):
        g = fg_10hz[t].astype(np.float32)
        s = float(g.sum())
        if s > 1e-12:
            g = g / s
        flat = g.reshape(-1)
        idx = int(np.argmax(flat))
        iy, ix = idx // FREE_GRID_W, idx % FREE_GRID_W
        fg_pk_10[t] = float(flat[idx])
        fg_ent_10[t] = float(-(flat * np.log(np.clip(flat, 1e-12, 1.0))).sum())
        y0, y1 = max(0, iy - 1), min(FREE_GRID_H, iy + 2)
        x0, x1 = max(0, ix - 1), min(FREE_GRID_W, ix + 2)
        patch = g[y0:y1, x0:x1]
        ps = float(patch.sum())
        if ps > 1e-12:
            fg_sub_10[t, 0] = float((patch * xs_c[None, x0:x1]).sum() / ps)
            fg_sub_10[t, 1] = float((patch * ys_c[y0:y1, None]).sum() / ps)
        else:
            fg_sub_10[t, 0] = float(xs_c[ix])
            fg_sub_10[t, 1] = float(ys_c[iy])
        px_m = g.sum(axis=0)
        py_m = g.sum(axis=1)
        ex = float((px_m * xs_c).sum())
        ey = float((py_m * ys_c).sum())
        fg_exp_10[t, 0] = ex
        fg_exp_10[t, 1] = ey
        fg_std_10[t, 0] = math.sqrt(max(0.0, float((px_m * (xs_c - ex) ** 2).sum())))
        fg_std_10[t, 1] = math.sqrt(max(0.0, float((py_m * (ys_c - ey) ** 2).sum())))

    use_slot_arrays = (
        players_per_frame_10hz is None
        and own_10hz is not None
        and stick_10hz is not None
        and pxy_10hz is not None
        and pres_10hz is not None
    )
    K = int(pxy_10hz.shape[1]) if use_slot_arrays and pxy_10hz is not None else 0
    pvx_10 = np.zeros((T10, K), dtype=np.float32) if use_slot_arrays else None
    pvy_10 = np.zeros((T10, K), dtype=np.float32) if use_slot_arrays else None
    if use_slot_arrays and pxy_10hz is not None and pres_10hz is not None and pvx_10 is not None and pvy_10 is not None:
        for t in range(T10):
            t0 = max(0, t - 1)
            t1 = min(T10 - 1, t + 1)
            dt = max(0.05, float(vt_10hz[t1] - vt_10hz[t0]))
            ok = pres_10hz[t0] & pres_10hz[t1]
            pvx_10[t] = np.where(ok, (pxy_10hz[t1, :, 0] - pxy_10hz[t0, :, 0]) / dt, 0.0)
            pvy_10[t] = np.where(ok, (pxy_10hz[t1, :, 1] - pxy_10hz[t0, :, 1]) / dt, 0.0)

    dt_prev = np.full((L,), 2.0, dtype=np.float32)
    dt_next = np.full((L,), 2.0, dtype=np.float32)
    last_t = -1e9
    for i in range(L):
        if em_valid[i]:
            last_t = float(ts_30[i])
            dt_prev[i] = 0.0
        elif last_t > -1e8:
            dt_prev[i] = min(2.0, float(ts_30[i]) - last_t)
    next_t = 1e9
    for i in range(L - 1, -1, -1):
        if em_valid[i]:
            next_t = float(ts_30[i])
            dt_next[i] = 0.0
        elif next_t < 1e8:
            dt_next[i] = min(2.0, next_t - float(ts_30[i]))

    pos_30 = np.interp(ts_30, vt_10hz, np.arange(T10, dtype=np.float64)) if T10 > 0 else np.zeros(L)
    fg_sub_30 = np.zeros((L, 2), dtype=np.float32)
    fg_exp_30 = np.zeros((L, 2), dtype=np.float32)
    fg_std_30 = np.zeros((L, 2), dtype=np.float32)
    fg_pk_30 = np.zeros((L,), dtype=np.float32)
    fg_ent_30 = np.zeros((L,), dtype=np.float32)
    i0_arr = np.zeros((L,), dtype=np.int64)
    i1_arr = np.zeros((L,), dtype=np.int64)
    u_arr = np.zeros((L,), dtype=np.float32)
    if T10 > 0:
        i0_arr = np.clip(np.floor(pos_30).astype(np.int64), 0, T10 - 1)
        i1_arr = np.clip(i0_arr + 1, 0, T10 - 1)
        u_arr = np.clip(pos_30 - i0_arr, 0.0, 1.0).astype(np.float32)
        u2 = u_arr[:, None]
        fg_sub_30 = (1.0 - u2) * fg_sub_10[i0_arr] + u2 * fg_sub_10[i1_arr]
        fg_exp_30 = (1.0 - u2) * fg_exp_10[i0_arr] + u2 * fg_exp_10[i1_arr]
        fg_std_30 = (1.0 - u2) * fg_std_10[i0_arr] + u2 * fg_std_10[i1_arr]
        fg_pk_30 = (1.0 - u_arr) * fg_pk_10[i0_arr] + u_arr * fg_pk_10[i1_arr]
        fg_ent_30 = (1.0 - u_arr) * fg_ent_10[i0_arr] + u_arr * fg_ent_10[i1_arr]

    fg_vel_30 = np.zeros((L, 2), dtype=np.float32)
    if L >= 3:
        dt_c = np.maximum(ts_30[2:] - ts_30[:-2], 0.02)[:, None]
        fg_vel_30[1:-1] = np.clip((fg_sub_30[2:] - fg_sub_30[:-2]) / dt_c, -2400.0, 2400.0)

    feats = np.zeros((L, TRAJ3D_FEAT_DIM), dtype=np.float32)
    feats[:, :AIRBORNE_FEAT_DIM] = f42
    base_xy = np.zeros((L, 2), dtype=np.float32)

    for i in range(L):
        fi = int(fis[i])
        f_tr = fmap.get(fi)
        is_em = bool(em_valid[i])
        is_coast = 1.0 if (is_em and f_tr is not None and f_tr.state == "coasted") else 0.0
        em_sig = float(f_tr.sigma_in) if (is_em and f_tr is not None and f_tr.sigma_in is not None) else 60.0

        i0 = int(i0_arr[i])
        i1 = int(i1_arr[i])
        u = float(u_arr[i])

        top_players: list[tuple[float, float, float, float, float, float, float, float, float]] = []
        p_free = 1.0
        if T10 > 0 and use_slot_arrays and own_10hz is not None and pxy_10hz is not None and stick_10hz is not None and pres_10hz is not None and pvx_10 is not None and pvy_10 is not None:
            own_i = (1.0 - u) * own_10hz[i0] + u * own_10hz[i1]
            p_free = float(own_i[0])
            ctrl_i = (1.0 - u) * ctrl_10hz[i0] + u * ctrl_10hz[i1] if ctrl_10hz is not None else own_i
            rel_i = (1.0 - u) * rel_10hz[i0] + u * rel_10hz[i1] if rel_10hz is not None else np.zeros(K, dtype=np.float32)
            rec_i = (1.0 - u) * rec_10hz[i0] + u * rec_10hz[i1] if rec_10hz is not None else np.zeros(K, dtype=np.float32)
            for s_k in np.argsort(-own_i[1:]):
                k = int(s_k)
                p0_ok = bool(pres_10hz[i0, k])
                p1_ok = bool(pres_10hz[i1, k])
                if not (p0_ok or p1_ok):
                    continue
                if p0_ok and p1_ok:
                    px = (1.0 - u) * float(pxy_10hz[i0, k, 0]) + u * float(pxy_10hz[i1, k, 0])
                    py = (1.0 - u) * float(pxy_10hz[i0, k, 1]) + u * float(pxy_10hz[i1, k, 1])
                    sx = px + (1.0 - u) * float(stick_10hz[i0, k, 0]) + u * float(stick_10hz[i1, k, 0])
                    sy = py + (1.0 - u) * float(stick_10hz[i0, k, 1]) + u * float(stick_10hz[i1, k, 1])
                    vx = (1.0 - u) * float(pvx_10[i0, k]) + u * float(pvx_10[i1, k])
                    vy = (1.0 - u) * float(pvy_10[i0, k]) + u * float(pvy_10[i1, k])
                else:
                    idx_ok = i0 if p0_ok else i1
                    px = float(pxy_10hz[idx_ok, k, 0])
                    py = float(pxy_10hz[idx_ok, k, 1])
                    sx = px + float(stick_10hz[idx_ok, k, 0])
                    sy = py + float(stick_10hz[idx_ok, k, 1])
                    vx = float(pvx_10[idx_ok, k])
                    vy = float(pvy_10[idx_ok, k])
                top_players.append((
                    float(own_i[1 + k]),
                    px, py, sx, sy,
                    math.hypot(vx, vy),
                    float(ctrl_i[1 + k]),
                    float(rel_i[k]),
                    float(rec_i[k]),
                ))
                if len(top_players) >= 3:
                    break
        elif T10 > 0 and players_per_frame_10hz is not None:
            p0_list = players_per_frame_10hz[i0]
            p1_list = players_per_frame_10hz[i1]
            has_tid = (
                (len(p0_list) > 0 and len(p0_list[0]) >= 10)
                or (len(p1_list) > 0 and len(p1_list[0]) >= 10)
            )
            if p_free_10hz is not None:
                p_free = float((1.0 - u) * p_free_10hz[i0] + u * p_free_10hz[i1])
            if has_tid:
                m0 = {item[0]: item[1:] for item in p0_list}
                m1 = {item[0]: item[1:] for item in p1_list}
                all_tids = set(m0.keys()) | set(m1.keys())
                interp_players: list[tuple[float, float, float, float, float, float, float, float, float]] = []
                for tid in all_tids:
                    a0 = m0.get(tid)
                    a1 = m1.get(tid)
                    own_v = (1.0 - u) * (float(a0[0]) if a0 is not None else 0.0) + u * (float(a1[0]) if a1 is not None else 0.0)
                    rel_v = (1.0 - u) * (float(a0[7]) if a0 is not None else 0.0) + u * (float(a1[7]) if a1 is not None else 0.0)
                    rec_v = (1.0 - u) * (float(a0[8]) if a0 is not None else 0.0) + u * (float(a1[8]) if a1 is not None else 0.0)
                    if a0 is not None and a1 is not None:
                        px = (1.0 - u) * float(a0[1]) + u * float(a1[1])
                        py = (1.0 - u) * float(a0[2]) + u * float(a1[2])
                        sx = (1.0 - u) * float(a0[3]) + u * float(a1[3])
                        sy = (1.0 - u) * float(a0[4]) + u * float(a1[4])
                        vx = (1.0 - u) * float(a0[5]) + u * float(a1[5])
                        vy = (1.0 - u) * float(a0[6]) + u * float(a1[6])
                    else:
                        a = a0 if a0 is not None else a1
                        assert a is not None
                        px, py, sx, sy, vx, vy = float(a[1]), float(a[2]), float(a[3]), float(a[4]), float(a[5]), float(a[6])
                    interp_players.append((own_v, px, py, sx, sy, math.hypot(vx, vy), own_v, rel_v, rec_v))
                interp_players.sort(key=lambda item: -item[0])
                top_players = interp_players[:3]
                if p_free_10hz is None:
                    p_free = max(0.0, 1.0 - sum(item[0] for item in interp_players))
            else:
                k_near = i0 if u < 0.5 else i1
                dt_near = float(ts_30[i] - vt_10hz[k_near])
                plist = sorted(players_per_frame_10hz[k_near], key=lambda item: -item[0])[:3]
                if p_free_10hz is None:
                    p_free = max(0.0, 1.0 - sum(float(item[0]) for item in players_per_frame_10hz[k_near]))
                for own_v, px, py, sx, sy, vx, vy, rel_v, rec_v in plist:
                    px_a = float(np.clip(px + vx * dt_near, 0.0, RINK_L_IN))
                    py_a = float(np.clip(py + vy * dt_near, 0.0, RINK_W_IN))
                    sx_a = float(np.clip(sx + vx * dt_near, 0.0, RINK_L_IN))
                    sy_a = float(np.clip(sy + vy * dt_near, 0.0, RINK_W_IN))
                    top_players.append((
                        float(own_v),
                        px_a, py_a, sx_a, sy_a,
                        math.hypot(float(vx), float(vy)),
                        float(own_v),
                        float(rel_v),
                        float(rec_v),
                    ))

        fx, fy = float(fg_sub_30[i, 0]), float(fg_sub_30[i, 1])
        if is_em:
            bx, by = float(p0_xy[i, 0]), float(p0_xy[i, 1])
        elif top_players and top_players[0][0] >= 0.35:
            w_stk = min(0.75, max(0.0, (top_players[0][0] - 0.25) / 0.65))
            bx = w_stk * top_players[0][3] + (1.0 - w_stk) * fx
            by = w_stk * top_players[0][4] + (1.0 - w_stk) * fy
        else:
            bx, by = fx, fy
        base_xy[i, 0] = bx
        base_xy[i, 1] = by

        o = AIRBORNE_FEAT_DIM
        feats[i, o + 0] = (fx - bx) / 240.0
        feats[i, o + 1] = (fy - by) / 240.0
        feats[i, o + 2] = (float(fg_exp_30[i, 0]) - bx) / 240.0
        feats[i, o + 3] = (float(fg_exp_30[i, 1]) - by) / 240.0
        feats[i, o + 4] = min(float(fg_std_30[i, 0]) / 300.0, 4.0)
        feats[i, o + 5] = min(float(fg_std_30[i, 1]) / 300.0, 4.0)
        feats[i, o + 6] = min(float(fg_pk_30[i]) * 10.0, 5.0)
        feats[i, o + 7] = float(fg_ent_30[i]) / 8.0
        feats[i, o + 8] = float(fg_vel_30[i, 0]) / 1200.0
        feats[i, o + 9] = float(fg_vel_30[i, 1]) / 1200.0
        feats[i, o + 10] = 1.0 if is_em else 0.0
        feats[i, o + 11] = is_coast
        feats[i, o + 12] = min(em_sig / 60.0, 3.0)
        feats[i, o + 13] = float(dt_prev[i]) / 2.0
        feats[i, o + 14] = float(dt_next[i]) / 2.0
        feats[i, o + 15] = p_free

        o3 = o + 16
        cam_c = cam_by_fi.get(fi)
        cands_i = cpf_by_fi[fi][1] if fi in cpf_by_fi else ()
        stk1_x = top_players[0][3] if top_players else fx
        stk1_y = top_players[0][4] if top_players else fy
        c_written = 0
        for c in cands_i:
            if c.score < 0.02:
                continue
            cx_i, cy_i = float(c.x_in), float(c.y_in)
            if cam_c is not None and cam_c[2] > 10.0:
                d_fg, h_fg, rxf, ryf = _ray_closest_point(cx_i, cy_i, fx, fy, cam_c[0], cam_c[1], cam_c[2], 0.0, 84.0)
                d_st, _, _, _ = _ray_closest_point(cx_i, cy_i, stk1_x, stk1_y, cam_c[0], cam_c[1], cam_c[2], 0.0, 84.0)
            else:
                d_fg, h_fg, rxf, ryf = math.hypot(cx_i - fx, cy_i - fy), 0.0, cx_i, cy_i
                d_st = math.hypot(cx_i - stk1_x, cy_i - stk1_y)
            co = o3 + c_written * 10
            feats[i, co + 0] = 1.0
            feats[i, co + 1] = float(c.score)
            feats[i, co + 2] = math.log(float(c.score) + 1e-3) / 4.0
            feats[i, co + 3] = max(-4.0, min(4.0, (cx_i - bx) / 240.0))
            feats[i, co + 4] = max(-4.0, min(4.0, (cy_i - by) / 240.0))
            feats[i, co + 5] = min(d_fg / 120.0, 5.0)
            feats[i, co + 6] = h_fg / 60.0
            feats[i, co + 7] = max(-4.0, min(4.0, (rxf - bx) / 240.0))
            feats[i, co + 8] = max(-4.0, min(4.0, (ryf - by) / 240.0))
            feats[i, co + 9] = min(d_st / 120.0, 5.0)
            c_written += 1
            if c_written >= 3:
                break

        o4 = o3 + 30
        for pi_idx, tp in enumerate(top_players):
            own_v, px, py, sx, sy, spd_p, ctrl_v, rel_v, rec_v = tp
            po = o4 + pi_idx * 10
            feats[i, po + 0] = 1.0
            feats[i, po + 1] = own_v
            feats[i, po + 2] = ctrl_v
            feats[i, po + 3] = rel_v
            feats[i, po + 4] = rec_v
            feats[i, po + 5] = max(-4.0, min(4.0, (sx - bx) / 240.0))
            feats[i, po + 6] = max(-4.0, min(4.0, (sy - by) / 240.0))
            feats[i, po + 7] = max(-4.0, min(4.0, (px - bx) / 240.0))
            feats[i, po + 8] = max(-4.0, min(4.0, (py - by) / 240.0))
            feats[i, po + 9] = min(spd_p / 600.0, 3.0)

        o5 = o4 + 30
        feats[i, o5 + 0] = bx / RINK_L_IN
        feats[i, o5 + 1] = by / RINK_W_IN

    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return {
        **base,
        "frame_indices": fis,
        "t_sec": ts_30,
        "valid": em_valid,
        "p0_xy": p0_xy,
        "feats": feats,
        "base_xy": base_xy,
        "ray_dir": ray_dir,
    }


class _DilatedResBlock(nn.Module):
    def __init__(self, hidden: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.conv1 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=dilation, dilation=dilation)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x).transpose(1, 2)
        h = F.gelu(self.conv1(h))
        h = self.drop(h)
        h = self.conv2(h).transpose(1, 2)
        return x + self.drop(h)


class _TemporalAttnBlock(nn.Module):
    def __init__(self, hidden: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.attn = nn.MultiheadAttention(hidden, n_heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, 3 * hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(3 * hidden, hidden),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm1(x)
        a_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop(a_out)
        x = x + self.ffn(self.norm2(x))
        return x


class PuckTrajNet3D(nn.Module):
    """Unified 30 Hz 3D airborne height and continuous full-rink trajectory refiner."""

    def __init__(self, cfg: Traj3DModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or Traj3DModelConfig()
        H = self.cfg.hidden
        self.in_proj = nn.Sequential(
            nn.Linear(self.cfg.in_dim, H),
            nn.LayerNorm(H),
            nn.GELU(),
        )
        self.pre_blocks = nn.ModuleList(
            [_DilatedResBlock(H, d, self.cfg.dropout) for d in (1, 2, 4, 8, 16)]
        )
        self.attn_blocks = nn.ModuleList(
            [_TemporalAttnBlock(H, self.cfg.n_heads, self.cfg.dropout) for _ in range(self.cfg.n_attn_layers)]
        )
        self.post_blocks = nn.ModuleList(
            [_DilatedResBlock(H, d, self.cfg.dropout) for d in (1, 2)]
        )
        self.out_norm = nn.LayerNorm(H)

        self.head_dh = nn.Sequential(
            nn.Linear(H, H // 2),
            nn.GELU(),
            nn.Linear(H // 2, 1),
        )
        nn.init.constant_(self.head_dh[-1].bias, -2.5)

        self.head_full = nn.Sequential(
            nn.Linear(H + 2, H // 2),
            nn.GELU(),
            nn.Linear(H // 2, 4),
        )
        nn.init.zeros_(self.head_full[-1].weight)
        nn.init.zeros_(self.head_full[-1].bias)

    @staticmethod
    def _sin_pe(L: int, H: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pos = torch.arange(L, device=device, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, H, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / H))
        pe = torch.zeros((L, H), device=device, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: (H // 2)])
        return pe.unsqueeze(0).to(dtype)

    def forward(
        self,
        feats: torch.Tensor,
        base_xy: torch.Tensor,
        p0_xy: torch.Tensor,
        ray_dir: torch.Tensor,
        em_valid: torch.Tensor,
        seq_mask: torch.Tensor | None = None,
        *,
        ray_sign: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        B, L, _ = feats.shape
        x = self.in_proj(feats)
        for blk in self.pre_blocks:
            x = blk(x)
        x = x + self._sin_pe(L, x.shape[-1], x.device, x.dtype)
        kpm = (~seq_mask) if seq_mask is not None else None
        for ablk in self.attn_blocks:
            x = ablk(x, key_padding_mask=kpm)
        for blk in self.post_blocks:
            x = blk(x)
        h = self.out_norm(x)

        dh_raw = self.head_dh(h).squeeze(-1)
        dh = F.softplus(dh_raw).clamp(max=self.cfg.max_dh_in) * em_valid.to(h.dtype)
        em_3d_xy = p0_xy + (ray_sign * dh).unsqueeze(-1) * ray_dir

        anchor_xy = torch.where(em_valid.unsqueeze(-1), em_3d_xy.detach(), base_xy)
        h2_in = torch.cat([h, (dh / 60.0).unsqueeze(-1), em_valid.to(h.dtype).unsqueeze(-1)], dim=-1)
        raw4 = self.head_full(h2_in)
        res_xy = torch.tanh(raw4[..., :2]) * self.cfg.max_res_xy_in
        em_res_xy = torch.tanh(raw4[..., :2]) * 36.0
        full_xy = anchor_xy + torch.where(em_valid.unsqueeze(-1), em_res_xy, res_xy)
        full_xy = torch.stack(
            [full_xy[..., 0].clamp(0.0, RINK_L_IN), full_xy[..., 1].clamp(0.0, RINK_W_IN)],
            dim=-1,
        )
        log_sigma = raw4[..., 2].clamp(math.log(4.0), math.log(300.0))
        p_le24_logit = raw4[..., 3]
        return {
            "dh": dh,
            "em_3d_xy": em_3d_xy,
            "full_xy": full_xy,
            "log_sigma": log_sigma,
            "p_le24_logit": p_le24_logit,
        }


def load_traj3d_models(
    checkpoints: Sequence[Path],
    device: str | torch.device = "cpu",
) -> list[PuckTrajNet3D]:
    """Load one or more ``PuckTrajNet3D`` inference checkpoints."""
    from deephockeyvision.model_io import load_checkpoint

    dev = torch.device(device)
    models: list[PuckTrajNet3D] = []
    for p in checkpoints:
        raw = load_checkpoint(p, map_location=dev)
        cfg = Traj3DModelConfig(**raw["config"])
        m = PuckTrajNet3D(cfg).to(dev)
        m.load_state_dict(raw["state_dict"], strict=True)
        m.eval()
        models.append(m)
    return models


@torch.no_grad()
def infer_traj3d_tiled(
    models: Sequence[PuckTrajNet3D],
    feat_pack: Mapping[str, np.ndarray],
    device: torch.device,
    *,
    tile_frames: int = TRAJ3D_TILE_FRAMES,
    tile_stride: int = TRAJ3D_TILE_STRIDE,
    tile_margin: int = TRAJ3D_TILE_MARGIN,
    rounded_rink_project: bool = False,
) -> dict[str, np.ndarray]:
    """Run ``PuckTrajNet3D`` over an arbitrarily long 30 Hz sequence with overlapping 16 s tiles.

    Sequences with ``L <= tile_frames`` run in a single pass with zero tiling overhead.
    Longer full-game segments partition into ``tile_frames`` windows stepped by
    ``tile_stride``, keeping interior predictions strictly inside trained positional
    range with O(L) memory.
    """
    feats = feat_pack["feats"]
    L = int(feats.shape[0])
    if L == 0 or not models:
        return {
            "dh": np.zeros((L,), dtype=np.float32),
            "em_3d_xy": feat_pack["p0_xy"].astype(np.float32, copy=True),
            "full_xy": feat_pack["base_xy"].astype(np.float32, copy=True),
            "sigma": np.full((L,), 60.0, dtype=np.float32),
            "p_le24": np.zeros((L,), dtype=np.float32),
        }

    tiles: list[tuple[int, int, int, int]] = []  # (w_lo, w_hi, k_lo, k_hi)
    if L <= tile_frames:
        tiles.append((0, L, 0, L))
    else:
        s = 0
        while s < L:
            e = min(L, s + tile_frames)
            if e - s < 60 and tiles:
                break
            k_lo = 0 if s == 0 else s + tile_margin
            k_hi = L if e == L else s + tile_margin + tile_stride
            tiles.append((s, e, k_lo, min(e, k_hi)))
            if e == L:
                break
            s += tile_stride
        if tiles[-1][3] < L:
            last_s = max(0, L - tile_frames)
            tiles.append((last_s, L, tiles[-1][3], L))

    dh_out = np.zeros((L,), dtype=np.float32)
    em_out = np.zeros((L, 2), dtype=np.float32)
    full_out = np.zeros((L, 2), dtype=np.float32)
    sig_out = np.zeros((L,), dtype=np.float32)
    p24_out = np.zeros((L,), dtype=np.float32)

    from deephockeyvision.puck_entity.features import select_ep_amp

    amp_spec = select_ep_amp(device)

    for w_lo, w_hi, k_lo, k_hi in tiles:
        wl = w_hi - w_lo
        f_t = torch.from_numpy(np.ascontiguousarray(feats[w_lo:w_hi], dtype=np.float32)).unsqueeze(0).to(device)
        b_t = torch.from_numpy(np.ascontiguousarray(feat_pack["base_xy"][w_lo:w_hi], dtype=np.float32)).unsqueeze(0).to(device)
        p_t = torch.from_numpy(np.ascontiguousarray(feat_pack["p0_xy"][w_lo:w_hi], dtype=np.float32)).unsqueeze(0).to(device)
        r_t = torch.from_numpy(np.ascontiguousarray(feat_pack["ray_dir"][w_lo:w_hi], dtype=np.float32)).unsqueeze(0).to(device)
        e_t = torch.from_numpy(np.ascontiguousarray(feat_pack["valid"][w_lo:w_hi], dtype=bool)).unsqueeze(0).to(device)
        m_t = torch.ones((1, wl), dtype=torch.bool, device=device)

        dh_s = em_s = fl_s = sg_s = p24_s = None
        for m in models:
            if amp_spec is not None:
                with torch.amp.autocast(amp_spec[0], dtype=amp_spec[1]):
                    o = m(f_t, b_t, p_t, r_t, e_t, m_t)
            else:
                o = m(f_t, b_t, p_t, r_t, e_t, m_t)
            dh = o["dh"][0].float()
            em = o["em_3d_xy"][0].float()
            fl = o["full_xy"][0].float()
            sg = torch.exp(o["log_sigma"][0].float())
            p24 = torch.sigmoid(o["p_le24_logit"][0].float())
            dh_s = dh if dh_s is None else (dh_s + dh)
            em_s = em if em_s is None else (em_s + em)
            fl_s = fl if fl_s is None else (fl_s + fl)
            sg_s = sg if sg_s is None else (sg_s + sg)
            p24_s = p24 if p24_s is None else (p24_s + p24)

        inv = 1.0 / float(len(models))
        l0 = k_lo - w_lo
        l1 = k_hi - w_lo
        dh_out[k_lo:k_hi] = (dh_s[l0:l1] * inv).cpu().numpy()
        em_out[k_lo:k_hi] = (em_s[l0:l1] * inv).cpu().numpy()
        full_out[k_lo:k_hi] = (fl_s[l0:l1] * inv).cpu().numpy()
        sig_out[k_lo:k_hi] = (sg_s[l0:l1] * inv).cpu().numpy()
        p24_out[k_lo:k_hi] = (p24_s[l0:l1] * inv).cpu().numpy()

    if rounded_rink_project:
        full_out = project_xy_to_rounded_rink_np(full_out)

    return {
        "dh": dh_out,
        "em_3d_xy": em_out,
        "full_xy": full_out,
        "sigma": sig_out,
        "p_le24": p24_out,
    }


def _nearest_nb_10hz_mask(
    ts_30hz: np.ndarray,
    video_times_10hz: np.ndarray | None,
    non_broadcast_10hz: np.ndarray | None,
    tol_s: float,
) -> np.ndarray:
    """Return bool mask of 30 Hz frames whose nearest 10 Hz sample (within ``tol_s``) is non_broadcast."""
    n_len = int(len(ts_30hz))
    out = np.zeros((n_len,), dtype=bool)
    if (
        n_len == 0
        or video_times_10hz is None
        or non_broadcast_10hz is None
        or len(video_times_10hz) == 0
        or len(non_broadcast_10hz) == 0
    ):
        return out
    vt = np.asarray(video_times_10hz, dtype=np.float64)
    nb = np.asarray(non_broadcast_10hz, dtype=bool)
    m = min(len(vt), len(nb))
    vt = vt[:m]
    nb = nb[:m]
    if not bool(nb.any()):
        return out
    t30 = np.asarray(ts_30hz, dtype=np.float64)
    pos = np.searchsorted(vt, t30)
    idx_hi = np.clip(pos, 0, m - 1)
    idx_lo = np.clip(pos - 1, 0, m - 1)
    d_hi = np.abs(vt[idx_hi] - t30)
    d_lo = np.abs(vt[idx_lo] - t30)
    use_hi = d_hi < d_lo
    idx = np.where(use_hi, idx_hi, idx_lo)
    dist = np.where(use_hi, d_hi, d_lo)
    out[:] = (dist <= float(tol_s)) & nb[idx]
    return out


def compute_traj3d_guard_masks(
    res: PuckTrackResult,
    feat_pack: Mapping[str, np.ndarray],
    traj_out: Mapping[str, np.ndarray],
    *,
    sil_tau: float = DEFAULT_TRAJ3D_SIL_TAU,
    blocked_frame_indices: Iterable[int] | None = None,
    non_broadcast_10hz: np.ndarray | None = None,
    video_times_10hz: np.ndarray | None = None,
    validity: Any | None = None,
    max_sil_speed_in_s: float = DEFAULT_TRAJ3D_MAX_SIL_SPEED_IN_S,
    sil_step_slack_in: float = DEFAULT_TRAJ3D_SIL_STEP_SLACK_IN,
    anchor_max_dt_s: float = DEFAULT_TRAJ3D_SIL_ANCHOR_DT_S,
    nb_10hz_tol_s: float = DEFAULT_TRAJ3D_NB_10HZ_TOL_S,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(blocked_em, blocked_sil, vetoed_sil)`` boolean masks over the 30 Hz grid.

    - ``blocked_em``: 30 Hz frames blocked by ``blocked_frame_indices``, ``CameraValidity``
      at native frame/time resolution, or (when ``validity is None``) nearest 10 Hz
      ``non_broadcast_10hz`` within ``nb_10hz_tol_s``.
    - ``blocked_sil``: ``blocked_em`` OR nearest 10 Hz ``non_broadcast_10hz`` within
      ``nb_10hz_tol_s`` (so synthetic ``seg=None`` frames never land on a non-broadcast
      10 Hz slot).
    - ``vetoed_sil``: non-blocked ``seg=None`` silent-recovery candidates whose position
      requires a physically impossible step (``> sil_step_slack_in + max_sil_speed_in_s * dt``)
      relative to neighboring emitted anchors or consecutive silent-recovery frames.
    """
    fis = feat_pack["frame_indices"]
    ts = feat_pack["t_sec"]
    em_v = feat_pack["valid"]
    full_xy = traj_out["full_xy"]
    p24 = traj_out["p_le24"]
    n_len = int(len(fis))
    if n_len == 0:
        empty = np.zeros((0,), dtype=bool)
        return empty, empty.copy(), empty.copy()

    blocked_set = {int(x) for x in blocked_frame_indices} if blocked_frame_indices is not None else set()
    near_nb = _nearest_nb_10hz_mask(ts, video_times_10hz, non_broadcast_10hz, nb_10hz_tol_s)

    blocked_em = np.zeros((n_len,), dtype=bool)
    val_has_blk = False
    if validity is not None:
        idx_f = getattr(validity, "index_flags", None)
        t_f = getattr(validity, "time_flags", None)
        val_has_blk = (idx_f is None or any(idx_f)) or (t_f is None or any(t_f))
    if blocked_set or val_has_blk:
        for k in range(n_len):
            fi = int(fis[k])
            if fi in blocked_set:
                blocked_em[k] = True
                continue
            if val_has_blk:
                if validity.blocked_at_frame(fi) or validity.blocked_at_time(float(ts[k])):
                    blocked_em[k] = True
    if validity is None:
        blocked_em |= near_nb

    blocked_sil = blocked_em | near_nb

    fmap = {int(f.frame_index) for f in res.frames}
    is_em = np.zeros((n_len,), dtype=bool)
    cand_sil = np.zeros((n_len,), dtype=bool)
    for k in range(n_len):
        if bool(em_v[k]) and int(fis[k]) in fmap:
            if not bool(blocked_em[k]):
                is_em[k] = True
        elif (not bool(em_v[k])) and float(p24[k]) >= sil_tau and not bool(blocked_sil[k]):
            cand_sil[k] = True

    vetoed_sil = np.zeros((n_len,), dtype=bool)
    if not bool(cand_sil.any()):
        return blocked_em, blocked_sil, vetoed_sil

    slack = float(sil_step_slack_in)
    max_spd = float(max_sil_speed_in_s)
    max_dt = float(anchor_max_dt_s)

    def _too_fast(a: int, b: int) -> bool:
        dt = abs(float(ts[b]) - float(ts[a]))
        if dt <= 1e-6 or dt > max_dt:
            return False
        d = math.hypot(
            float(full_xy[b, 0] - full_xy[a, 0]),
            float(full_xy[b, 1] - full_xy[a, 1]),
        )
        return d > (slack + max_spd * dt)

    # Pass 1: Bidirectional reachability against nearest flanking emitted anchors
    # (never bridge across a blocked_em cutaway frame).
    last_em = -1
    for k in range(n_len):
        if bool(blocked_em[k]):
            last_em = -1
            continue
        if bool(is_em[k]):
            last_em = k
        elif bool(cand_sil[k]) and last_em >= 0 and _too_fast(last_em, k):
            vetoed_sil[k] = True

    next_em = -1
    for k in range(n_len - 1, -1, -1):
        if bool(blocked_em[k]):
            next_em = -1
            continue
        if bool(is_em[k]):
            next_em = k
        elif bool(cand_sil[k]) and not bool(vetoed_sil[k]) and next_em >= 0 and _too_fast(k, next_em):
            vetoed_sil[k] = True

    # Pass 2: Consecutive silent-to-silent supersonic step veto (converges in 1-2 sweeps).
    for _ in range(4):
        changed = False
        active_idx = [
            k for k in range(n_len)
            if bool(is_em[k]) or (bool(cand_sil[k]) and not bool(vetoed_sil[k]))
        ]
        # Build prefix count of blocked_em to skip checks across cutaway gaps
        blk_pref = np.cumsum(blocked_em.astype(np.int32))
        m_act = len(active_idx)
        for j in range(m_act - 1):
            a = active_idx[j]
            b = active_idx[j + 1]
            if int(blk_pref[b] - blk_pref[a]) > 0:
                continue
            if not _too_fast(a, b):
                continue
            a_em = bool(is_em[a])
            b_em = bool(is_em[b])
            if a_em and not b_em:
                vetoed_sil[b] = True
                changed = True
            elif b_em and not a_em:
                vetoed_sil[a] = True
                changed = True
            elif (not a_em) and (not b_em):
                # Both are silent: veto whichever side disagrees with its outer neighbor (or both).
                a_ok_outer = (
                    j > 0
                    and int(blk_pref[a] - blk_pref[active_idx[j - 1]]) == 0
                    and not _too_fast(active_idx[j - 1], a)
                )
                b_ok_outer = (
                    j + 2 < m_act
                    and int(blk_pref[active_idx[j + 2]] - blk_pref[b]) == 0
                    and not _too_fast(b, active_idx[j + 2])
                )
                if a_ok_outer and not b_ok_outer:
                    vetoed_sil[b] = True
                elif b_ok_outer and not a_ok_outer:
                    vetoed_sil[a] = True
                else:
                    vetoed_sil[a] = True
                    vetoed_sil[b] = True
                changed = True
        if not changed:
            break

    return blocked_em, blocked_sil, vetoed_sil


def apply_traj3d_to_retrack(
    res: PuckTrackResult,
    feat_pack: Mapping[str, np.ndarray],
    traj_out: Mapping[str, np.ndarray],
    *,
    sil_tau: float = DEFAULT_TRAJ3D_SIL_TAU,
    blocked_frame_indices: Iterable[int] | None = None,
    non_broadcast_10hz: np.ndarray | None = None,
    video_times_10hz: np.ndarray | None = None,
    validity: Any | None = None,
    guard_cutaways: bool = DEFAULT_TRAJ3D_CUTAWAY_GUARD,
    max_sil_speed_in_s: float = DEFAULT_TRAJ3D_MAX_SIL_SPEED_IN_S,
    sil_step_slack_in: float = DEFAULT_TRAJ3D_SIL_STEP_SLACK_IN,
    anchor_max_dt_s: float = DEFAULT_TRAJ3D_SIL_ANCHOR_DT_S,
    nb_10hz_tol_s: float = DEFAULT_TRAJ3D_NB_10HZ_TOL_S,
    guard_masks: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> PuckTrackResult:
    """Update ``PuckTrackResult`` with ``PuckTrajNet3D`` emitted coordinates and selective silent recovery."""
    fmap = {int(f.frame_index): f for f in res.frames}
    fis = feat_pack["frame_indices"]
    ts = feat_pack["t_sec"]
    em_v = feat_pack["valid"]
    full_xy = traj_out["full_xy"]
    sig = traj_out["sigma"]
    p24 = traj_out["p_le24"]

    n_len = len(fis)
    if guard_cutaways:
        if guard_masks is not None:
            blocked_em, blocked_sil, vetoed_sil = guard_masks
        else:
            blocked_em, blocked_sil, vetoed_sil = compute_traj3d_guard_masks(
                res,
                feat_pack,
                traj_out,
                sil_tau=sil_tau,
                blocked_frame_indices=blocked_frame_indices,
                non_broadcast_10hz=non_broadcast_10hz,
                video_times_10hz=video_times_10hz,
                validity=validity,
                max_sil_speed_in_s=max_sil_speed_in_s,
                sil_step_slack_in=sil_step_slack_in,
                anchor_max_dt_s=anchor_max_dt_s,
                nb_10hz_tol_s=nb_10hz_tol_s,
            )
        keep_mask = np.zeros((n_len,), dtype=bool)
        for k in range(n_len):
            fi = int(fis[k])
            if bool(em_v[k]) and (fi in fmap):
                if not bool(blocked_em[k]):
                    keep_mask[k] = True
            elif (not bool(em_v[k])) and float(p24[k]) >= sil_tau:
                if (not bool(blocked_sil[k])) and (not bool(vetoed_sil[k])):
                    keep_mask[k] = True

        bad_vel = blocked_sil | vetoed_sil
        new_frames: list[PuckTrackFrame] = []
        for k in range(n_len):
            if not bool(keep_mask[k]):
                continue
            fi = int(fis[k])
            tv = float(ts[k])
            f_old = fmap.get(fi)
            if bool(em_v[k]) and f_old is not None:
                new_frames.append(replace(
                    f_old,
                    x_in=float(full_xy[k, 0]),
                    y_in=float(full_xy[k, 1]),
                    sigma_in=min(float(f_old.sigma_in), float(sig[k])),
                ))
            else:
                k0 = (k - 1) if (k > 0 and not bool(bad_vel[k - 1])) else k
                k1 = (k + 1) if (k + 1 < n_len and not bool(bad_vel[k + 1])) else k
                if k1 > k0:
                    dt = max(1e-3, float(ts[k1] - ts[k0]))
                    vx = float(full_xy[k1, 0] - full_xy[k0, 0]) / dt
                    vy = float(full_xy[k1, 1] - full_xy[k0, 1]) / dt
                else:
                    vx = 0.0
                    vy = 0.0
                new_frames.append(PuckTrackFrame(
                    frame_index=fi,
                    t_sec=tv,
                    x_in=float(full_xy[k, 0]),
                    y_in=float(full_xy[k, 1]),
                    vx_in_s=vx,
                    vy_in_s=vy,
                    sigma_in=float(sig[k]),
                    state="coasted",
                    score=float(p24[k]),
                ))
        return replace(res, frames=new_frames)

    new_frames = []
    for k in range(n_len):
        fi = int(fis[k])
        tv = float(ts[k])
        f_old = fmap.get(fi)
        if bool(em_v[k]) and f_old is not None:
            new_frames.append(replace(
                f_old,
                x_in=float(full_xy[k, 0]),
                y_in=float(full_xy[k, 1]),
                sigma_in=min(float(f_old.sigma_in), float(sig[k])),
            ))
        elif (not bool(em_v[k])) and float(p24[k]) >= sil_tau:
            k0 = max(0, k - 1)
            k1 = min(n_len - 1, k + 1)
            dt = max(1e-3, float(ts[k1] - ts[k0]))
            vx = float(full_xy[k1, 0] - full_xy[k0, 0]) / dt
            vy = float(full_xy[k1, 1] - full_xy[k0, 1]) / dt
            new_frames.append(PuckTrackFrame(
                frame_index=fi,
                t_sec=tv,
                x_in=float(full_xy[k, 0]),
                y_in=float(full_xy[k, 1]),
                vx_in_s=vx,
                vy_in_s=vy,
                sigma_in=float(sig[k]),
                state="coasted",
                score=float(p24[k]),
            ))
    return replace(res, frames=new_frames)
