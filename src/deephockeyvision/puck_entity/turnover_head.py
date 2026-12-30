"""Detached 30 Hz physics & goalie/crease-aware turnover event refiner (TurnoverRefiner).

Replaces deterministic stint-transition turnover emission (``possession.heuristic._turnovers``)
with a two-stage event-level turnover pipeline sitting cleanly on top of frozen
EntityPuck 7.3.0 representations (``p6`` + ``traj3d_v001`` + ``ctrl_to_v001``) with
**strict zero dilution** on frame-level possession state streams (``frames`` / ``segments``),
30 Hz/10 Hz puck trajectories, ``pre_shot_v001``, and ``all_pass_v002``:

1. **High-recall turnover candidate proposal** (``propose_turnover_candidates``):
   retains 100% of baseline ``_turnovers(segs)`` events (``src_bits & 1``) and adds
   relaxed opposing-team transfers from lower-threshold control/ownership stints
   (``src_bits & 2``) and local ``to_prob`` peaks flanked by opposing team support
   (``src_bits & 4``), deduplicated within ``+-0.5 s`` per ``(from_team, to_team)``
   direction.
2. **Detached ``TurnoverRefiner``** (~300K params, ~0.62 MB fp16/seed at ``d_model=96``):
   operates over a ``[-1.5 s .. +2.5 s]`` 10 Hz sequence anchored on ``t_loss`` plus
   an explicit event summary anchored at both ``t_loss`` and ``t_gain``, fusing:
     - frozen ``ctrl_to_v001`` & ``p6`` probability trajectories (zero raw ``h``
       embeddings to avoid OOF-vs-full-data latent drift);
     - explicit goalie/crease/shot-rebound disambiguators (goalie flags, 30 Hz
       goalie-to-puck proximity, net distance, shot-toward-net velocity, rebound
       bounce cosine, brief goalie-gain flag);
     - continuous 30 Hz ``PuckTrajNet3D`` physics & battle kinematics (stick-to-puck
       distance, co-travel gap, deflection kink cosine, acceleration, airborne
       height ``dh``, visibility ``p_le24``, board proximity, battle density);
     - A-B-A jitter / same-team pass interference & local ``t_loss`` drift cues.
   Outputs calibrated ``logit_to``, bounded timing offset ``dt_offset``, and 3-way
   ``path`` logits (``direct`` / ``via_loose`` / ``via_contested``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from deephockeyvision.possession import config as p_config
from deephockeyvision.possession.heuristic import STEP_S
from deephockeyvision.puck_entity.features import (
    CENTER_Y_IN,
    RINK_L,
    RINK_W,
)
from deephockeyvision.puck_entity.model import (
    FREE_GRID_CELL_IN,
    FREE_GRID_H,
    FREE_GRID_W,
)

GOAL_LEFT_X_IN = 132.0
GOAL_RIGHT_X_IN = 2268.0
GOAL_Y_IN = CENTER_Y_IN  # 510.0 in
CREASE_RADIUS_IN = 72.0

TO_PRE_FRAMES = 15    # -1.5 s before t_loss
TO_POST_FRAMES = 25   # +2.5 s after t_loss
TO_SEQ_LEN = TO_PRE_FRAMES + 1 + TO_POST_FRAMES  # 41 frames at 10 Hz
TO_SEQ_FEAT_DIM = 44
TO_EV_FEAT_DIM = 66
TO_PATH_LABELS: tuple[str, ...] = ("direct", "via_loose", "via_contested")
TO_PATH_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(TO_PATH_LABELS)}

# Indices into x_ev for the ablation masks (probs/goalie vs 30Hz physics)
TO_SEQ_PHYS30_INDICES: tuple[int, ...] = (21, 22, 24, 25, 26, 27, 31, 32, 33, 34, 35, 36)
TO_EV_PHYS30_INDICES: tuple[int, ...] = (
    35, 36, 37, 42, 43,
    45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57,
    63, 64,
)
TO_EV_GOALIE_INDICES: tuple[int, ...] = (32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44)


@dataclass(frozen=True)
class TurnoverProposalConfig:
    """Hyperparameters for Stage-1 high-recall turnover candidate proposal."""

    frame_thresh: float = 0.22
    own_fallback_thresh: float = 0.35
    use_own_blend: float = 0.50
    min_mass: float = 0.25
    min_frames: int = 1
    bridge_gap: int = 2
    use_to_peaks: bool = True
    to_peak_thresh: float = 0.25
    to_peak_radius: int = 3
    dedup_tol_s: float = 0.50
    max_gap_s: float = 8.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TurnoverHeadConfig:
    """Architecture and decoding configuration for TurnoverRefiner."""

    seq_feat_dim: int = TO_SEQ_FEAT_DIM
    ev_feat_dim: int = TO_EV_FEAT_DIM
    pre_frames: int = TO_PRE_FRAMES
    post_frames: int = TO_POST_FRAMES
    d_model: int = 96
    n_heads: int = 4
    n_layers: int = 1
    dropout: float = 0.40
    use_phys_skip: bool = True
    use_dt_refine: bool = True
    max_dt_s: float = 0.80
    tau_baseline: float = 0.45
    tau_relaxed: float = 0.45
    tau_goalie_base: float = 0.45
    tau_goalie_relaxed: float = 0.45
    nms_tol_s: float = 0.90
    nms_any_dir_tol_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_TO_PROP_CFG = TurnoverProposalConfig()
DEFAULT_TO_HEAD_CFG = TurnoverHeadConfig()


def _canonical_key(pid: str | None, slot: int) -> str:
    return str(pid) if pid else f"slot:{slot}"


def _fg_peak_xy_and_prob(fg_probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T, H, W = fg_probs.shape
    flat = fg_probs.reshape(T, H * W)
    idx = np.argmax(flat, axis=-1)
    pk_p = flat[np.arange(T), idx].astype(np.float32)
    py = ((idx // W).astype(np.float32) + 0.5) * FREE_GRID_CELL_IN
    px = ((idx % W).astype(np.float32) + 0.5) * FREE_GRID_CELL_IN
    return np.stack([px, py], axis=-1), pk_p


def _synthesize_30hz_fallback(
    video_times: np.ndarray,
    free_grid_probs: np.ndarray | None,
    puck_xy_10hz: np.ndarray | None,
    puck_state_10hz: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    T = int(len(video_times))
    if T == 0:
        z0 = np.zeros((0,), dtype=np.float32)
        return z0, np.zeros((0,), dtype=bool), np.zeros((0, 2), dtype=np.float32), z0, z0
    if puck_xy_10hz is not None:
        xy = np.asarray(puck_xy_10hz, dtype=np.float32).copy()
        em = (
            (np.asarray(puck_state_10hz) == 1) | (np.asarray(puck_state_10hz) == 2)
            if puck_state_10hz is not None
            else np.isfinite(xy[:, 0])
        )
    else:
        xy = np.full((T, 2), np.nan, dtype=np.float32)
        em = np.zeros((T,), dtype=bool)
    if free_grid_probs is not None:
        fg_xy, fg_p = _fg_peak_xy_and_prob(free_grid_probs)
        bad = ~np.isfinite(xy[:, 0])
        xy[bad] = fg_xy[bad]
        p24 = np.where(em, 0.85, np.clip(fg_p * 4.0, 0.0, 0.80)).astype(np.float32)
    else:
        bad = ~np.isfinite(xy[:, 0])
        xy[bad] = np.array([RINK_L * 0.5, RINK_W * 0.5], dtype=np.float32)
        p24 = np.where(em, 0.85, 0.25).astype(np.float32)
    dh = np.zeros((T,), dtype=np.float32)
    return np.asarray(video_times, dtype=np.float32), em.astype(bool), xy, p24, dh


def _nearest_goal_dist_and_dir(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (dist_to_nearest_goal_in, unit_dx_toward_goal, unit_dy_toward_goal)."""
    dx_l = GOAL_LEFT_X_IN - x
    dx_r = GOAL_RIGHT_X_IN - x
    dy = GOAL_Y_IN - y
    dl = np.hypot(dx_l, dy)
    dr = np.hypot(dx_r, dy)
    use_l = dl <= dr
    d = np.where(use_l, dl, dr)
    dx = np.where(use_l, dx_l, dx_r)
    denom = np.maximum(d, 1.0)
    return d.astype(np.float32), (dx / denom).astype(np.float32), (dy / denom).astype(np.float32)


def _board_dist(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Approximate minimum distance to the rink perimeter boards (in inches)."""
    return np.minimum(
        np.minimum(np.maximum(x, 0.0), np.maximum(RINK_L - x, 0.0)),
        np.minimum(np.maximum(y, 0.0), np.maximum(RINK_W - y, 0.0)),
    ).astype(np.float32)


def prepare_turnover_window_cache(
    *,
    player_xy: np.ndarray,                  # (T, K, 2)
    player_present: np.ndarray,             # (T, K) bool
    player_team: np.ndarray,                # (K,) int in {-1, 0, 1}
    player_is_goalie: np.ndarray,           # (K,) bool
    non_broadcast: np.ndarray,              # (T,) bool
    video_times: np.ndarray,                # (T,) float32
    player_ids: Sequence[str | None],
    k_act: int,
    own_probs: np.ndarray,                  # (T, K+1)
    rel_probs: np.ndarray,                  # (T, K)
    rec_probs: np.ndarray,                  # (T, K)
    stick_off: np.ndarray,                  # (T, K, 2)
    ctrl_probs: np.ndarray | None = None,   # (T, K+1)
    to_probs: np.ndarray | None = None,     # (T,)
    free_grid_probs: np.ndarray | None = None,
    traj3d_30hz: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None = None,
    puck_xy_10hz: np.ndarray | None = None,
    puck_state_10hz: np.ndarray | None = None,
    times: np.ndarray | None = None,
) -> dict[str, Any]:
    """Precompute vectorized window-level arrays shared by proposal & feature extraction."""
    T, K = int(player_xy.shape[0]), int(player_xy.shape[1])
    k_act = min(int(k_act), K)
    vt = np.asarray(video_times, dtype=np.float32)
    ts = np.asarray(times, dtype=np.float32) if times is not None else vt
    pxy = np.asarray(player_xy, dtype=np.float32)
    pres = np.asarray(player_present, dtype=bool)
    pteam = np.asarray(player_team, dtype=np.int32)
    is_g = np.asarray(player_is_goalie, dtype=bool)
    nb = np.asarray(non_broadcast, dtype=bool)

    op = np.asarray(own_probs, dtype=np.float32)
    rp = np.asarray(rel_probs, dtype=np.float32)
    rcp = np.asarray(rec_probs, dtype=np.float32)
    so = np.asarray(stick_off, dtype=np.float32)
    cp = np.asarray(ctrl_probs, dtype=np.float32) if ctrl_probs is not None else op
    tp = np.asarray(to_probs, dtype=np.float32) if to_probs is not None else np.zeros((T,), dtype=np.float32)

    stick_xy = np.empty((T, K, 2), dtype=np.float32)
    stick_xy[..., 0] = np.clip(pxy[..., 0] + np.clip(so[..., 0], -72.0, 72.0), 0.0, RINK_L)
    stick_xy[..., 1] = np.clip(pxy[..., 1] + np.clip(so[..., 1], -72.0, 72.0), 0.0, RINK_W)

    # Canonical player_id pooling across duplicate track slots
    by_pid: dict[str, list[int]] = {}
    pid_team: dict[str, int] = {}
    pid_is_goalie: dict[str, bool] = {}
    for k in range(k_act):
        tm = int(pteam[k])
        if tm not in (0, 1):
            continue
        pid = _canonical_key(player_ids[k] if k < len(player_ids) else None, k)
        by_pid.setdefault(pid, []).append(k)
        pid_team.setdefault(pid, tm)
        pid_is_goalie[pid] = pid_is_goalie.get(pid, False) or bool(is_g[k])

    pids = list(by_pid.keys())
    pid_to_mi = {pid: mi for mi, pid in enumerate(pids)}
    M = len(pids)
    teams_m = np.asarray([pid_team[p] for p in pids], dtype=np.int32)
    goalie_m = np.asarray([pid_is_goalie[p] for p in pids], dtype=bool)
    slot_lists = [by_pid[p] for p in pids]

    cp_pool = np.zeros((T, M), dtype=np.float32)
    op_pool = np.zeros((T, M), dtype=np.float32)
    rp_pool = np.zeros((T, M), dtype=np.float32)
    rcp_pool = np.zeros((T, M), dtype=np.float32)
    pres_m = np.zeros((T, M), dtype=bool)
    best_slot_m = np.full((T, M), -1, dtype=np.int32)
    xy_m = np.full((T, M, 2), np.nan, dtype=np.float32)
    stick_m = np.full((T, M, 2), np.nan, dtype=np.float32)

    for mi, ks in enumerate(slot_lists):
        if len(ks) == 1:
            k0 = ks[0]
            m = pres[:, k0] & (~nb)
            pres_m[:, mi] = m
            cp_pool[:, mi] = np.where(m, cp[:, 1 + k0], 0.0)
            op_pool[:, mi] = np.where(m, op[:, 1 + k0], 0.0)
            rp_pool[:, mi] = np.where(m, rp[:, k0], 0.0)
            rcp_pool[:, mi] = np.where(m, rcp[:, k0], 0.0)
            best_slot_m[:, mi] = np.where(m, k0, -1)
            xy_m[m, mi] = pxy[m, k0]
            stick_m[m, mi] = stick_xy[m, k0]
        else:
            ks_arr = np.asarray(ks, dtype=np.int32)
            m_mat = pres[:, ks_arr] & (~nb)[:, None]
            m_any = m_mat.any(axis=1)
            pres_m[:, mi] = m_any
            c_mat = np.where(m_mat, cp[:, 1 + ks_arr], 0.0)
            o_mat = np.where(m_mat, op[:, 1 + ks_arr], 0.0)
            r_mat = np.where(m_mat, rp[:, ks_arr], 0.0)
            rc_mat = np.where(m_mat, rcp[:, ks_arr], 0.0)
            cp_pool[:, mi] = c_mat.sum(axis=1)
            op_pool[:, mi] = o_mat.sum(axis=1)
            rp_pool[:, mi] = r_mat.max(axis=1)
            rcp_pool[:, mi] = rc_mat.max(axis=1)
            pick = np.argmax(np.where(m_mat, c_mat + 0.5 * o_mat, -1.0), axis=1)
            bs = ks_arr[pick]
            best_slot_m[:, mi] = np.where(m_any, bs, -1)
            t_idx = np.where(m_any)[0]
            if len(t_idx) > 0:
                xy_m[t_idx, mi] = pxy[t_idx, bs[t_idx]]
                stick_m[t_idx, mi] = stick_xy[t_idx, bs[t_idx]]

    # Team sums & goalie sums (2, T)
    team_ctrl_sum = np.zeros((2, T), dtype=np.float32)
    team_own_sum = np.zeros((2, T), dtype=np.float32)
    team_g_ctrl = np.zeros((2, T), dtype=np.float32)
    team_g_own = np.zeros((2, T), dtype=np.float32)
    for tm in (0, 1):
        tm_mask = teams_m == tm
        if tm_mask.any():
            team_ctrl_sum[tm] = cp_pool[:, tm_mask].sum(axis=1)
            team_own_sum[tm] = op_pool[:, tm_mask].sum(axis=1)
        g_mask = tm_mask & goalie_m
        if g_mask.any():
            team_g_ctrl[tm] = cp_pool[:, g_mask].sum(axis=1)
            team_g_own[tm] = op_pool[:, g_mask].sum(axis=1)

    if free_grid_probs is not None:
        fg_pk_xy, fg_pk_p = _fg_peak_xy_and_prob(np.asarray(free_grid_probs, dtype=np.float32))
    else:
        fg_pk_xy = np.full((T, 2), np.array([RINK_L * 0.5, RINK_W * 0.5], dtype=np.float32), dtype=np.float32)
        fg_pk_p = np.zeros((T,), dtype=np.float32)

    # 30 Hz continuous puck trajectory sliced to [vt[0] - 0.25 .. vt[-1] + 0.25]
    if traj3d_30hz is not None and len(traj3d_30hz[0]) > 0:
        t30_all = np.asarray(traj3d_30hz[0], dtype=np.float32)
        em30_all = np.asarray(traj3d_30hz[1], dtype=bool)
        xy30_all = np.asarray(traj3d_30hz[2], dtype=np.float32)
        p24_all = np.asarray(traj3d_30hz[3], dtype=np.float32)
        dh_all = (
            np.asarray(traj3d_30hz[4], dtype=np.float32)
            if (len(traj3d_30hz) >= 5 and traj3d_30hz[4] is not None)
            else np.zeros_like(t30_all)
        )
    else:
        t30_all, em30_all, xy30_all, p24_all, dh_all = _synthesize_30hz_fallback(
            vt, free_grid_probs, puck_xy_10hz, puck_state_10hz
        )

    if T > 0 and len(t30_all) > 0:
        j0 = int(np.searchsorted(t30_all, float(vt[0]) - 0.25, side="left"))
        j1 = int(np.searchsorted(t30_all, float(vt[-1]) + 0.25, side="right"))
        t30 = t30_all[j0:j1]
        em30 = em30_all[j0:j1]
        xy30 = xy30_all[j0:j1]
        p24_30 = p24_all[j0:j1]
        dh30 = dh_all[j0:j1]
    else:
        t30 = np.zeros((0,), dtype=np.float32)
        em30 = np.zeros((0,), dtype=bool)
        xy30 = np.zeros((0, 2), dtype=np.float32)
        p24_30 = np.zeros((0,), dtype=np.float32)
        dh30 = np.zeros((0,), dtype=np.float32)
    L30 = int(len(t30))

    vel30 = np.zeros((L30, 2), dtype=np.float32)
    spd30 = np.zeros((L30,), dtype=np.float32)
    acc30 = np.zeros((L30,), dtype=np.float32)
    kink30 = np.ones((L30,), dtype=np.float32)  # cos(v_pre, v_post) over +-3 frames (~0.10 s)
    if L30 >= 2:
        dt_f = np.maximum(t30[1:] - t30[:-1], 0.015)
        vel30[:-1] = np.clip((xy30[1:] - xy30[:-1]) / dt_f[:, None], -2400.0, 2400.0)
        vel30[-1] = vel30[-2]
        if L30 >= 3:
            dt_c = np.maximum(t30[2:] - t30[:-2], 0.03)
            vel30[1:-1] = np.clip((xy30[2:] - xy30[:-2]) / dt_c[:, None], -2400.0, 2400.0)
        spd30 = np.hypot(vel30[:, 0], vel30[:, 1])
        if L30 >= 3:
            dt_c = np.maximum(t30[2:] - t30[:-2], 0.03)
            dv = vel30[2:] - vel30[:-2]
            acc30[1:-1] = np.minimum(6000.0, np.hypot(dv[:, 0], dv[:, 1]) / dt_c)
        if L30 >= 7:
            v_pre = xy30[3:-3] - xy30[:-6]
            v_post = xy30[6:] - xy30[3:-3]
            n_pre = np.hypot(v_pre[:, 0], v_pre[:, 1])
            n_post = np.hypot(v_post[:, 0], v_post[:, 1])
            valid_k = (n_pre >= 6.0) & (n_post >= 6.0)
            dot = v_pre[:, 0] * v_post[:, 0] + v_pre[:, 1] * v_post[:, 1]
            cos_k = np.where(valid_k, np.clip(dot / np.maximum(n_pre * n_post, 1e-6), -1.0, 1.0), 1.0)
            kink30[3:-3] = cos_k

    # Map each 10 Hz frame to nearest 30 Hz index (within 0.06 s)
    tau_idx30 = np.full((T,), -1, dtype=np.int32)
    if L30 > 0 and T > 0:
        pos = np.searchsorted(t30, vt)
        i1 = np.clip(pos, 0, L30 - 1)
        i0 = np.clip(pos - 1, 0, L30 - 1)
        d0 = np.abs(t30[i0] - vt)
        d1 = np.abs(t30[i1] - vt)
        best = np.where(d0 <= d1, i0, i1)
        best_d = np.minimum(d0, d1)
        tau_idx30 = np.where(best_d <= 0.06, best, -1).astype(np.int32)

    # 10 Hz puck summary arrays (aligned with 30 Hz where available, else fg peak)
    has30 = tau_idx30 >= 0
    i30_c = np.clip(tau_idx30, 0, max(0, L30 - 1))
    if L30 > 0:
        pk_xy10 = np.where(has30[:, None], xy30[i30_c], fg_pk_xy).astype(np.float32)
        pk_vx10 = np.where(has30, vel30[i30_c, 0], 0.0).astype(np.float32)
        pk_vy10 = np.where(has30, vel30[i30_c, 1], 0.0).astype(np.float32)
        pk_spd10 = np.where(has30, spd30[i30_c], 0.0).astype(np.float32)
        pk_acc10 = np.where(has30, acc30[i30_c], 0.0).astype(np.float32)
        pk_kink10 = np.where(has30, kink30[i30_c], 1.0).astype(np.float32)
        pk_em10 = np.where(has30, em30[i30_c].astype(np.float32), 0.0).astype(np.float32)
        pk_p24_10 = np.where(has30, p24_30[i30_c], 0.0).astype(np.float32)
        pk_dh10 = np.where(has30, dh30[i30_c], 0.0).astype(np.float32)
    else:
        pk_xy10 = fg_pk_xy.astype(np.float32)
        pk_vx10 = np.zeros((T,), dtype=np.float32)
        pk_vy10 = np.zeros((T,), dtype=np.float32)
        pk_spd10 = np.zeros((T,), dtype=np.float32)
        pk_acc10 = np.zeros((T,), dtype=np.float32)
        pk_kink10 = np.ones((T,), dtype=np.float32)
        pk_em10 = np.zeros((T,), dtype=np.float32)
        pk_p24_10 = np.zeros((T,), dtype=np.float32)
        pk_dh10 = np.zeros((T,), dtype=np.float32)

    # Distance to nearest goal & velocity toward nearest goal at 10 Hz
    pk_goal_d10, g_ux10, g_uy10 = _nearest_goal_dist_and_dir(pk_xy10[:, 0], pk_xy10[:, 1])
    pk_vel_to_goal10 = (pk_vx10 * g_ux10 + pk_vy10 * g_uy10).astype(np.float32)
    pk_board_d10 = _board_dist(pk_xy10[:, 0], pk_xy10[:, 1])

    # Per-canonical-player stick-to-puck distance (T, M) & approach speed (T, M)
    stick_pk_d10 = np.full((T, M), 600.0, dtype=np.float32)
    stick_approach10 = np.zeros((T, M), dtype=np.float32)
    if M > 0:
        dx_m = stick_m[:, :, 0] - pk_xy10[:, None, 0]
        dy_m = stick_m[:, :, 1] - pk_xy10[:, None, 1]
        d_m = np.hypot(dx_m, dy_m)
        stick_pk_d10 = np.where(pres_m & np.isfinite(d_m), d_m, 600.0).astype(np.float32)
        if T >= 2:
            valid_pair = pres_m[1:] & pres_m[:-1]
            # Positive approach = distance decreasing (player closing onto puck)
            appr = (stick_pk_d10[:-1] - stick_pk_d10[1:]) / STEP_S
            stick_approach10[1:] = np.where(valid_pair, np.clip(appr, -1200.0, 1200.0), 0.0)

    # Nearest goalie distance to puck (T,) and team skater counts within 72 in (2, T)
    any_goalie_d10 = np.full((T,), 600.0, dtype=np.float32)
    if M > 0 and goalie_m.any():
        gd_mat = np.where(pres_m[:, goalie_m], stick_pk_d10[:, goalie_m], 600.0)
        # Also include goalie body xy (pads/body extend closer to puck than stick_off)
        gx_d = np.hypot(
            xy_m[:, goalie_m, 0] - pk_xy10[:, None, 0],
            xy_m[:, goalie_m, 1] - pk_xy10[:, None, 1],
        )
        gx_d = np.where(pres_m[:, goalie_m] & np.isfinite(gx_d), gx_d, 600.0)
        any_goalie_d10 = np.minimum(gd_mat.min(axis=1), gx_d.min(axis=1)).astype(np.float32)

    team_near72 = np.zeros((2, T), dtype=np.float32)
    for tm in (0, 1):
        tm_mask = teams_m == tm
        if tm_mask.any():
            d_body = np.hypot(
                xy_m[:, tm_mask, 0] - pk_xy10[:, None, 0],
                xy_m[:, tm_mask, 1] - pk_xy10[:, None, 1],
            )
            team_near72[tm] = (pres_m[:, tm_mask] & np.isfinite(d_body) & (d_body <= 72.0)).sum(axis=1).astype(np.float32)

    return {
        "T": T,
        "K": K,
        "K_act": k_act,
        "M": M,
        "video_times": vt,
        "times": ts,
        "non_broadcast": nb,
        "pids": pids,
        "pid_to_mi": pid_to_mi,
        "teams_m": teams_m,
        "goalie_m": goalie_m,
        "pres_m": pres_m,
        "best_slot_m": best_slot_m,
        "xy_m": xy_m,
        "stick_m": stick_m,
        "cp_pool": cp_pool,
        "op_pool": op_pool,
        "rp_pool": rp_pool,
        "rcp_pool": rcp_pool,
        "ctrl_p_free": cp[:, 0].astype(np.float32),
        "own_p_free": op[:, 0].astype(np.float32),
        "to_probs": tp,
        "team_ctrl_sum": team_ctrl_sum,
        "team_own_sum": team_own_sum,
        "team_g_ctrl": team_g_ctrl,
        "team_g_own": team_g_own,
        "fg_pk_xy": fg_pk_xy,
        "fg_pk_p": fg_pk_p,
        "pk_xy10": pk_xy10,
        "pk_vx10": pk_vx10,
        "pk_vy10": pk_vy10,
        "pk_spd10": pk_spd10,
        "pk_acc10": pk_acc10,
        "pk_kink10": pk_kink10,
        "pk_em10": pk_em10,
        "pk_p24_10": pk_p24_10,
        "pk_dh10": pk_dh10,
        "pk_goal_d10": pk_goal_d10,
        "pk_vel_to_goal10": pk_vel_to_goal10,
        "pk_board_d10": pk_board_d10,
        "stick_pk_d10": stick_pk_d10,
        "stick_approach10": stick_approach10,
        "any_goalie_d10": any_goalie_d10,
        "team_near72": team_near72,
        "t30": t30,
        "em30": em30,
        "xy30": xy30,
        "vel30": vel30,
        "spd30": spd30,
        "acc30": acc30,
        "kink30": kink30,
        "p24_30": p24_30,
        "dh30": dh30,
        "tau_idx30": tau_idx30,
    }


def _extract_relaxed_stints(
    cache: dict[str, Any],
    cfg: TurnoverProposalConfig,
) -> list[dict[str, Any]]:
    T = int(cache["T"])
    M = int(cache["M"])
    if T < 2 or M == 0:
        return []
    nb = cache["non_broadcast"]
    cp_pool = cache["cp_pool"]
    op_pool = cache["op_pool"]
    c_free = cache["ctrl_p_free"]
    o_free = cache["own_p_free"]
    pids = cache["pids"]
    teams_m = cache["teams_m"]

    if cfg.use_own_blend > 0.0:
        score_pool = (1.0 - cfg.use_own_blend) * cp_pool + cfg.use_own_blend * op_pool
    else:
        score_pool = cp_pool

    top_m = np.argmax(score_pool, axis=1)
    top_p = score_pool[np.arange(T), top_m]

    chosen = [-1] * T
    chosen_p = [0.0] * T
    for t in range(T):
        if bool(nb[t]):
            continue
        mi = int(top_m[t])
        pv = float(top_p[t])
        ok_ctrl = pv >= cfg.frame_thresh and pv >= float(c_free[t]) * 0.65
        ok_own = (
            float(op_pool[t, mi]) >= cfg.own_fallback_thresh
            and float(op_pool[t, mi]) > float(o_free[t])
        )
        if ok_ctrl or ok_own:
            chosen[t] = mi
            chosen_p[t] = max(pv, float(op_pool[t, mi]) if ok_own else 0.0)

    raw_runs: list[list[int]] = []
    for t in range(T):
        mi = chosen[t]
        if mi < 0:
            continue
        if raw_runs and chosen[raw_runs[-1][-1]] == mi and (t - raw_runs[-1][-1]) <= cfg.bridge_gap:
            if not any(bool(nb[j]) for j in range(raw_runs[-1][-1] + 1, t)):
                raw_runs[-1].append(t)
                continue
        raw_runs.append([t])

    stints: list[dict[str, Any]] = []
    for idxs in raw_runs:
        mi = chosen[idxs[0]]
        n_act = len(idxs)
        mass = sum(chosen_p[j] for j in idxs)
        if n_act < cfg.min_frames or mass < cfg.min_mass:
            continue
        stints.append({
            "mi": mi,
            "pid": pids[mi],
            "team_int": int(teams_m[mi]),
            "i0": idxs[0],
            "i1": idxs[-1],
            "n_act": n_act,
            "mass": float(mass),
            "peak_p": float(max(chosen_p[j] for j in idxs)),
        })
    return stints


def propose_turnover_candidates(
    cache: dict[str, Any],
    *,
    baseline_events: Sequence[dict[str, Any]],
    team_of: dict[str, str],
    cfg: TurnoverProposalConfig = DEFAULT_TO_PROP_CFG,
    keep_lo_local: int = 0,
    keep_hi_local: int | None = None,
) -> list[dict[str, Any]]:
    """Propose high-recall turnover candidates merging baseline + relaxed stints + to_peaks."""
    T = int(cache["T"])
    M = int(cache["M"])
    if T < 2 or M == 0:
        return []
    ts = cache["times"]
    nb = cache["non_broadcast"]
    pids = cache["pids"]
    teams_m = cache["teams_m"]
    cp_pool = cache["cp_pool"]
    op_pool = cache["op_pool"]
    tp = cache["to_probs"]
    hi_lim = T if keep_hi_local is None else min(T, int(keep_hi_local))
    lo_lim = max(0, int(keep_lo_local))

    # Map team_int (0/1) <-> team string ("home"/"away" or NHL abbrev)
    team_int_to_str: dict[int, str] = {}
    for pid, tm_i in zip(pids, teams_m):
        ts_val = team_of.get(str(pid))
        if ts_val:
            team_int_to_str.setdefault(int(tm_i), str(ts_val))

    cands: list[dict[str, Any]] = []

    def _add_or_merge(cand: dict[str, Any]) -> None:
        if not (lo_lim <= int(cand["i_loss"]) < hi_lim):
            return
        for ex in cands:
            if (
                ex["from_team"] == cand["from_team"]
                and ex["to_team"] == cand["to_team"]
                and abs(float(ex["t_loss"]) - float(cand["t_loss"])) <= cfg.dedup_tol_s
            ):
                ex["src_bits"] = int(ex["src_bits"]) | int(cand["src_bits"])
                if cand["is_baseline"] and not ex["is_baseline"]:
                    saved_bits = ex["src_bits"]
                    ex.update(cand)
                    ex["src_bits"] = saved_bits
                return
        cands.append(cand)

    # Source 1: 100% of baseline _turnovers(segs) whose t_loss falls inside this tile
    t_min_w = float(ts[0]) - 0.15
    t_max_w = float(ts[-1]) + 0.15
    for ev in baseline_events:
        t_loss = float(ev["t_loss"])
        if not (t_min_w <= t_loss <= t_max_w):
            continue
        i_loss = int(np.argmin(np.abs(ts - t_loss)))
        if not (lo_lim <= i_loss < hi_lim):
            continue
        gap_s = float(ev.get("gap_s", 0.0))
        i_gain = int(np.argmin(np.abs(ts - (t_loss + gap_s))))
        _add_or_merge({
            "t_loss": round(t_loss, 3),
            "t_gain": round(float(ts[i_gain]), 3),
            "i_loss": i_loss,
            "i_gain": i_gain,
            "from_player": str(ev["from_player"]) if ev.get("from_player") is not None else None,
            "to_player": str(ev["to_player"]) if ev.get("to_player") is not None else None,
            "from_team": str(ev["from_team"]),
            "to_team": str(ev["to_team"]),
            "path": str(ev.get("path") or ("direct" if gap_s < 0.5 else "via_loose")),
            "gap_s": round(gap_s, 3),
            "contested_s": round(float(ev.get("contested_s", 0.0)), 2),
            "no_call_gap_s": round(float(ev.get("no_call_gap_s", 0.0)), 2),
            "is_baseline": True,
            "src_bits": 1,
        })

    # Source 2: Relaxed control/ownership stint transitions
    stints = _extract_relaxed_stints(cache, cfg)
    for a, b in zip(stints, stints[1:]):
        if a["team_int"] == b["team_int"]:
            continue
        i_loss = int(a["i1"])
        i_gain = int(b["i0"])
        if not (lo_lim <= i_loss < hi_lim):
            continue
        t_loss = float(ts[i_loss])
        t_gain = float(ts[i_gain])
        gap_s = round(t_gain - t_loss, 3)
        if gap_s < 0.0 or gap_s > cfg.max_gap_s:
            continue
        ft = team_of.get(str(a["pid"])) or team_int_to_str.get(a["team_int"])
        tt = team_of.get(str(b["pid"])) or team_int_to_str.get(b["team_int"])
        if not ft or not tt or ft == tt:
            continue
        _add_or_merge({
            "t_loss": round(t_loss, 3),
            "t_gain": round(t_gain, 3),
            "i_loss": i_loss,
            "i_gain": i_gain,
            "from_player": str(a["pid"]),
            "to_player": str(b["pid"]),
            "from_team": str(ft),
            "to_team": str(tt),
            "path": "direct" if gap_s < 0.5 else "via_loose",
            "gap_s": gap_s,
            "contested_s": 0.0,
            "no_call_gap_s": round(float(nb[i_loss + 1 : i_gain].sum()) * STEP_S, 2),
            "is_baseline": False,
            "src_bits": 2,
        })

    # Source 3: Local peaks of to_prob flanked by opposing team support
    if cfg.use_to_peaks:
        comb_pool = 0.5 * cp_pool + 0.5 * op_pool
        t0_mask = teams_m == 0
        t1_mask = teams_m == 1
        team_sum = np.zeros((T, 2), dtype=np.float32)
        if t0_mask.any():
            team_sum[:, 0] = comb_pool[:, t0_mask].sum(axis=1)
        if t1_mask.any():
            team_sum[:, 1] = comb_pool[:, t1_mask].sum(axis=1)
        f0_idxs = np.where(t0_mask)[0]
        f1_idxs = np.where(t1_mask)[0]

        rad = int(cfg.to_peak_radius)
        for t in range(max(1, lo_lim), min(T - 1, hi_lim)):
            if bool(nb[t]):
                continue
            tv = float(tp[t])
            if tv < cfg.to_peak_thresh:
                continue
            lo = max(0, t - rad)
            hi = min(T, t + rad + 1)
            if tv < float(tp[lo:hi].max()) - 1e-6:
                continue
            pre_lo = max(0, t - 15)
            post_hi = min(T, t + 16)
            if t <= pre_lo or t + 1 >= post_hi:
                continue
            pre_s0 = float(team_sum[pre_lo : t + 1, 0].sum())
            pre_s1 = float(team_sum[pre_lo : t + 1, 1].sum())
            post_s0 = float(team_sum[t + 1 : post_hi, 0].sum())
            post_s1 = float(team_sum[t + 1 : post_hi, 1].sum())
            score_01 = pre_s0 * post_s1
            score_10 = pre_s1 * post_s0
            if max(score_01, score_10) < 0.08:
                continue
            from_ti, to_ti = (0, 1) if score_01 >= score_10 else (1, 0)
            ft = team_int_to_str.get(from_ti)
            tt = team_int_to_str.get(to_ti)
            if not ft or not tt or ft == tt:
                continue
            f_idxs = f0_idxs if from_ti == 0 else f1_idxs
            t_idxs = f1_idxs if from_ti == 0 else f0_idxs
            if len(f_idxs) == 0 or len(t_idxs) == 0:
                continue
            f_mat = comb_pool[pre_lo : t + 1][:, f_idxs]
            t_mat = comb_pool[t + 1 : post_hi][:, t_idxs]
            f_scores = f_mat.sum(axis=0)
            t_scores = t_mat.sum(axis=0)
            if float(f_scores.max()) < 0.15 or float(t_scores.max()) < 0.15:
                continue
            fi_best = int(f_idxs[int(np.argmax(f_scores))])
            ti_best = int(t_idxs[int(np.argmax(t_scores))])
            f_col = comb_pool[pre_lo : t + 1, fi_best]
            t_col = comb_pool[t + 1 : post_hi, ti_best]
            f_act = np.where(f_col >= 0.15)[0]
            t_act = np.where(t_col >= 0.15)[0]
            i_loss = pre_lo + int(f_act[-1]) if len(f_act) > 0 else t
            i_gain = (t + 1) + int(t_act[0]) if len(t_act) > 0 else min(T - 1, t + 1)
            if not (lo_lim <= i_loss < hi_lim):
                continue
            t_loss = float(ts[i_loss])
            t_gain = float(ts[i_gain])
            gap_s = round(max(0.0, t_gain - t_loss), 3)
            _add_or_merge({
                "t_loss": round(t_loss, 3),
                "t_gain": round(t_gain, 3),
                "i_loss": i_loss,
                "i_gain": i_gain,
                "from_player": str(pids[fi_best]),
                "to_player": str(pids[ti_best]),
                "from_team": str(ft),
                "to_team": str(tt),
                "path": "direct" if gap_s < 0.5 else "via_loose",
                "gap_s": gap_s,
                "contested_s": 0.0,
                "no_call_gap_s": round(float(nb[i_loss + 1 : i_gain].sum()) * STEP_S, 2),
                "is_baseline": False,
                "src_bits": 4,
            })

    cands.sort(key=lambda c: float(c["t_loss"]))
    return cands


def _stint_stats_around(
    prob_col: np.ndarray,
    nb: np.ndarray,
    anchor: int,
    direction: int,
    *,
    thresh: float = 0.25,
    max_gap: int = 2,
    max_len: int = 30,
) -> tuple[float, int, float, float, float, int, int]:
    """Walk backward (direction=-1 from i_loss) or forward (direction=+1 from i_gain)
    to measure stint duration, active frames, mass, peak, mean, and span [s0, s1]."""
    T = int(len(prob_col))
    anchor = int(np.clip(anchor, 0, max(0, T - 1)))
    act_idxs: list[int] = []
    gap = 0
    step = 0
    idx = anchor
    while 0 <= idx < T and step < max_len:
        if bool(nb[idx]):
            break
        pv = float(prob_col[idx])
        if pv >= thresh or (step == 0 and pv >= 0.10):
            act_idxs.append(idx)
            gap = 0
        else:
            gap += 1
            if gap > max_gap and act_idxs:
                break
            if gap > 2 and not act_idxs:
                break
        idx += direction
        step += 1
    if not act_idxs:
        pv0 = float(prob_col[anchor]) if not bool(nb[anchor]) else 0.0
        return STEP_S, 0, pv0, pv0, pv0, anchor, anchor
    s0, s1 = min(act_idxs), max(act_idxs)
    dur_s = float(s1 - s0 + 1) * STEP_S
    vals = [float(prob_col[j]) for j in act_idxs]
    return dur_s, len(act_idxs), float(sum(vals)), float(max(vals)), float(sum(vals) / len(vals)), s0, s1


def extract_turnover_candidate_features(
    cache: dict[str, Any],
    cand: dict[str, Any],
    *,
    pre_frames: int = TO_PRE_FRAMES,
    post_frames: int = TO_POST_FRAMES,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Extract ``(x_seq [L_SEQ, 44], x_ev [66], involves_goalie)`` for one candidate."""
    T = int(cache["T"])
    M = int(cache["M"])
    L_SEQ = int(pre_frames) + 1 + int(post_frames)
    x_seq = np.zeros((L_SEQ, TO_SEQ_FEAT_DIM), dtype=np.float32)
    x_ev = np.zeros((TO_EV_FEAT_DIM,), dtype=np.float32)

    i_loss = int(np.clip(int(cand["i_loss"]), 0, max(0, T - 1)))
    i_gain = int(np.clip(int(cand["i_gain"]), i_loss, max(0, T - 1)))
    pid_to_mi = cache["pid_to_mi"]
    teams_m = cache["teams_m"]
    goalie_m = cache["goalie_m"]
    nb = cache["non_broadcast"]

    from_mi = pid_to_mi.get(str(cand.get("from_player")), -1)
    to_mi = pid_to_mi.get(str(cand.get("to_player")), -1)
    from_ti = int(teams_m[from_mi]) if from_mi >= 0 else -1
    to_ti = int(teams_m[to_mi]) if to_mi >= 0 else (-1 if from_ti < 0 else (1 - from_ti))
    if from_ti < 0 and to_ti in (0, 1):
        from_ti = 1 - to_ti

    from_is_g = bool(goalie_m[from_mi]) if from_mi >= 0 else False
    to_is_g = bool(goalie_m[to_mi]) if to_mi >= 0 else False
    involves_goalie = from_is_g or to_is_g

    cp_pool = cache["cp_pool"]
    op_pool = cache["op_pool"]
    rp_pool = cache["rp_pool"]
    rcp_pool = cache["rcp_pool"]
    pres_m = cache["pres_m"]
    xy_m = cache["xy_m"]
    stick_pk_d10 = cache["stick_pk_d10"]
    stick_approach10 = cache["stick_approach10"]
    any_goalie_d10 = cache["any_goalie_d10"]
    team_ctrl_sum = cache["team_ctrl_sum"]
    team_own_sum = cache["team_own_sum"]
    team_g_ctrl = cache["team_g_ctrl"]
    team_g_own = cache["team_g_own"]
    team_near72 = cache["team_near72"]
    ctrl_p_free = cache["ctrl_p_free"]
    own_p_free = cache["own_p_free"]
    tp = cache["to_probs"]
    pk_xy10 = cache["pk_xy10"]
    pk_spd10 = cache["pk_spd10"]
    pk_acc10 = cache["pk_acc10"]
    pk_kink10 = cache["pk_kink10"]
    pk_em10 = cache["pk_em10"]
    pk_p24_10 = cache["pk_p24_10"]
    pk_dh10 = cache["pk_dh10"]
    pk_goal_d10 = cache["pk_goal_d10"]
    pk_vel_to_goal10 = cache["pk_vel_to_goal10"]
    pk_board_d10 = cache["pk_board_d10"]
    fg_pk_p = cache["fg_pk_p"]

    zT = np.zeros((T,), dtype=np.float32)
    f_cp = cp_pool[:, from_mi] if from_mi >= 0 else zT
    t_cp = cp_pool[:, to_mi] if to_mi >= 0 else zT
    f_op = op_pool[:, from_mi] if from_mi >= 0 else zT
    t_op = op_pool[:, to_mi] if to_mi >= 0 else zT
    f_rp = rp_pool[:, from_mi] if from_mi >= 0 else zT
    f_rcp = rcp_pool[:, from_mi] if from_mi >= 0 else zT
    t_rp = rp_pool[:, to_mi] if to_mi >= 0 else zT
    t_rcp = rcp_pool[:, to_mi] if to_mi >= 0 else zT
    f_d = stick_pk_d10[:, from_mi] if from_mi >= 0 else np.full((T,), 600.0, dtype=np.float32)
    t_d = stick_pk_d10[:, to_mi] if to_mi >= 0 else np.full((T,), 600.0, dtype=np.float32)
    f_ap = stick_approach10[:, from_mi] if from_mi >= 0 else zT
    t_ap = stick_approach10[:, to_mi] if to_mi >= 0 else zT

    ft_csum = team_ctrl_sum[from_ti] if from_ti in (0, 1) else zT
    tt_csum = team_ctrl_sum[to_ti] if to_ti in (0, 1) else zT
    ft_osum = team_own_sum[from_ti] if from_ti in (0, 1) else zT
    tt_osum = team_own_sum[to_ti] if to_ti in (0, 1) else zT
    ft_gc = team_g_ctrl[from_ti] if from_ti in (0, 1) else zT
    tt_gc = team_g_ctrl[to_ti] if to_ti in (0, 1) else zT
    ft_go = team_g_own[from_ti] if from_ti in (0, 1) else zT
    tt_go = team_g_own[to_ti] if to_ti in (0, 1) else zT
    ft_near = team_near72[from_ti] if from_ti in (0, 1) else zT
    tt_near = team_near72[to_ti] if to_ti in (0, 1) else zT

    # Other-teammate max ctrl (separates same-team passes & A-B-A teammate pickups)
    ft_other_c = np.maximum(0.0, ft_csum - f_cp)
    tt_other_c = np.maximum(0.0, tt_csum - t_cp)

    # --- 1. Sequence tensor x_seq: [L_SEQ, 44] centered at i_loss ---
    taus = np.arange(i_loss - int(pre_frames), i_loss + int(post_frames) + 1, dtype=np.int32)
    in_b = (taus >= 0) & (taus < T)
    taus_c = np.clip(taus, 0, max(0, T - 1))
    valid_bc = in_b & (~nb[taus_c])

    x_seq[:, 40] = (taus - i_loss).astype(np.float32) / 20.0
    x_seq[:, 41] = ((taus >= i_loss) & (taus <= i_gain)).astype(np.float32)
    x_seq[:, 42] = (taus == i_gain).astype(np.float32)
    x_seq[:, 43] = valid_bc.astype(np.float32)

    if bool(valid_bc.any()):
        vi = np.where(valid_bc)[0]
        vt_i = taus_c[vi]

        # 0..14: frozen ctrl_to_v001 & p6 probabilities
        x_seq[vi, 0] = f_cp[vt_i]
        x_seq[vi, 1] = t_cp[vt_i]
        x_seq[vi, 2] = f_op[vt_i]
        x_seq[vi, 3] = t_op[vt_i]
        x_seq[vi, 4] = f_rp[vt_i]
        x_seq[vi, 5] = f_rcp[vt_i]
        x_seq[vi, 6] = t_rp[vt_i]
        x_seq[vi, 7] = t_rcp[vt_i]
        x_seq[vi, 8] = ft_csum[vt_i]
        x_seq[vi, 9] = tt_csum[vt_i]
        x_seq[vi, 10] = ft_osum[vt_i]
        x_seq[vi, 11] = tt_osum[vt_i]
        x_seq[vi, 12] = ctrl_p_free[vt_i]
        x_seq[vi, 13] = own_p_free[vt_i]
        x_seq[vi, 14] = tp[vt_i]

        # 15..23: goalie / crease / net approach + teammate interference
        x_seq[vi, 15] = ft_gc[vt_i]
        x_seq[vi, 16] = tt_gc[vt_i]
        x_seq[vi, 17] = ft_go[vt_i]
        x_seq[vi, 18] = tt_go[vt_i]
        x_seq[vi, 19] = np.minimum(5.0, pk_goal_d10[vt_i] / 240.0)
        x_seq[vi, 20] = (pk_goal_d10[vt_i] <= CREASE_RADIUS_IN).astype(np.float32)
        x_seq[vi, 21] = np.minimum(5.0, any_goalie_d10[vt_i] / 120.0)
        x_seq[vi, 22] = np.clip(pk_vel_to_goal10[vt_i] / 1200.0, -2.0, 2.0)
        x_seq[vi, 23] = np.minimum(2.0, ft_other_c[vt_i] - tt_other_c[vt_i])

        # 24..39: 30 Hz physics & battle kinematics
        x_seq[vi, 24] = np.minimum(5.0, f_d[vt_i] / 120.0)
        x_seq[vi, 25] = np.minimum(5.0, t_d[vt_i] / 120.0)
        x_seq[vi, 26] = np.clip(f_ap[vt_i] / 600.0, -2.0, 2.0)
        x_seq[vi, 27] = np.clip(t_ap[vt_i] / 600.0, -2.0, 2.0)
        x_seq[vi, 28] = pk_xy10[vt_i, 0] / RINK_L
        x_seq[vi, 29] = pk_xy10[vt_i, 1] / RINK_W
        x_seq[vi, 30] = np.minimum(3.0, pk_board_d10[vt_i] / 120.0)
        x_seq[vi, 31] = np.minimum(2.5, pk_spd10[vt_i] / 1200.0)
        x_seq[vi, 32] = np.minimum(3.0, pk_acc10[vt_i] / 2400.0)
        x_seq[vi, 33] = pk_kink10[vt_i]
        x_seq[vi, 34] = pk_em10[vt_i]
        x_seq[vi, 35] = pk_p24_10[vt_i]
        x_seq[vi, 36] = np.minimum(1.5, pk_dh10[vt_i] / 60.0)
        x_seq[vi, 37] = np.minimum(5.0, fg_pk_p[vt_i] * 10.0)
        x_seq[vi, 38] = np.minimum(2.0, ft_near[vt_i] / 5.0)
        x_seq[vi, 39] = np.minimum(2.0, tt_near[vt_i] / 5.0)

    # --- 2. Event summary vector x_ev: [66] anchored at BOTH i_loss and i_gain ---
    src_bits = int(cand.get("src_bits", 1 if cand.get("is_baseline") else 2))
    gap_s = max(0.0, float(cand.get("gap_s", 0.0)))
    no_call_gap_s = max(0.0, float(cand.get("no_call_gap_s", 0.0)))
    contested_s = max(0.0, float(cand.get("contested_s", 0.0)))

    f_dur, f_nact, f_mass, f_pk, f_mn, f_s0, f_s1 = _stint_stats_around(f_cp, nb, i_loss, -1)
    t_dur, t_nact, t_mass, t_pk, t_mn, t_s0, t_s1 = _stint_stats_around(t_cp, nb, i_gain, +1)

    # 0..16: Provenance & Stint Geometry (17)
    x_ev[0] = float(bool(src_bits & 1))
    x_ev[1] = float(bool(src_bits & 2))
    x_ev[2] = float(bool(src_bits & 4))
    x_ev[3] = min(3.0, gap_s / 3.0)
    x_ev[4] = math.log1p(gap_s)
    x_ev[5] = min(3.0, no_call_gap_s / 2.0)
    x_ev[6] = min(3.0, contested_s / 2.0)
    x_ev[7] = min(3.0, f_dur / 2.0)
    x_ev[8] = min(3.0, float(f_nact) / 10.0)
    x_ev[9] = min(3.0, f_mass / 5.0)
    x_ev[10] = f_pk
    x_ev[11] = f_mn
    x_ev[12] = min(3.0, t_dur / 2.0)
    x_ev[13] = min(3.0, float(t_nact) / 10.0)
    x_ev[14] = min(3.0, t_mass / 5.0)
    x_ev[15] = t_pk
    x_ev[16] = t_mn

    # 17..31: A-B-A Jitter, Team Control Swing, & Turnover/Rel/Rec peaks (15)
    pre0, pre1 = max(0, i_loss - 15), min(T, i_loss + 1)
    post0, post1 = min(T, i_gain), min(T, i_gain + 16)
    post_after0, post_after1 = min(T, i_gain + 2), min(T, i_gain + 18)
    loss_lo, loss_hi = max(0, i_loss - 3), min(T, i_loss + 6)
    gap_lo, gap_hi = max(0, i_loss - 2), min(T, i_gain + 3)
    gain_lo, gain_hi = max(0, i_gain - 2), min(T, i_gain + 4)

    x_ev[17] = float(ft_csum[pre0:pre1].sum()) / 10.0 if pre1 > pre0 else 0.0
    x_ev[18] = float(tt_csum[pre0:pre1].sum()) / 10.0 if pre1 > pre0 else 0.0
    x_ev[19] = float(ft_csum[post0:post1].sum()) / 10.0 if post1 > post0 else 0.0
    x_ev[20] = float(tt_csum[post0:post1].sum()) / 10.0 if post1 > post0 else 0.0
    x_ev[21] = float(ft_csum[post_after0:post_after1].sum()) / 10.0 if post_after1 > post_after0 else 0.0
    x_ev[22] = float(ft_osum[pre0:pre1].sum()) / 10.0 if pre1 > pre0 else 0.0
    x_ev[23] = float(tt_osum[pre0:pre1].sum()) / 10.0 if pre1 > pre0 else 0.0
    x_ev[24] = float(ft_osum[post0:post1].sum()) / 10.0 if post1 > post0 else 0.0
    x_ev[25] = float(tt_osum[post0:post1].sum()) / 10.0 if post1 > post0 else 0.0
    x_ev[26] = float(tp[loss_lo:loss_hi].max()) if loss_hi > loss_lo else 0.0
    x_ev[27] = float(tp[gap_lo:gap_hi].max()) if gap_hi > gap_lo else 0.0
    x_ev[28] = float(tp[gap_lo:gap_hi].mean()) if gap_hi > gap_lo else 0.0
    x_ev[29] = float(f_rp[max(0, i_loss - 2) : min(T, i_loss + 4)].max())
    x_ev[30] = float(t_rcp[gain_lo:gain_hi].max()) if gain_hi > gain_lo else 0.0
    # Team control swing ratio (post to_team - post from_team)
    x_ev[31] = float(np.clip(x_ev[20] - x_ev[19], -2.0, 2.0))

    # 32..44: Goalie / Crease / Shot-Rebound Disambiguators (13)
    min_g_d = float(any_goalie_d10[gap_lo:gap_hi].min()) if gap_hi > gap_lo else 600.0
    pre_g0, pre_g1 = max(0, i_gain - 8), min(T, i_gain + 1)
    post_g0, post_g1 = min(T, i_gain), min(T, i_gain + 7)
    shot_to_net = float(pk_vel_to_goal10[pre_g0:pre_g1].max()) if pre_g1 > pre_g0 else 0.0
    reb_away = float(pk_vel_to_goal10[post_g0:post_g1].min()) if post_g1 > post_g0 else 0.0

    f_goal_d = 600.0
    if from_mi >= 0 and bool(pres_m[i_loss, from_mi]) and np.isfinite(xy_m[i_loss, from_mi, 0]):
        fd, _, _ = _nearest_goal_dist_and_dir(
            np.asarray([xy_m[i_loss, from_mi, 0]]), np.asarray([xy_m[i_loss, from_mi, 1]])
        )
        f_goal_d = float(fd[0])
    t_goal_d = 600.0
    if to_mi >= 0 and bool(pres_m[i_gain, to_mi]) and np.isfinite(xy_m[i_gain, to_mi, 0]):
        td, _, _ = _nearest_goal_dist_and_dir(
            np.asarray([xy_m[i_gain, to_mi, 0]]), np.asarray([xy_m[i_gain, to_mi, 1]])
        )
        t_goal_d = float(td[0])

    x_ev[32] = float(from_is_g)
    x_ev[33] = float(to_is_g)
    x_ev[34] = float(involves_goalie)
    x_ev[35] = float(min_g_d <= 36.0)
    x_ev[36] = float(min_g_d <= 72.0)
    x_ev[37] = min(5.0, min_g_d / 120.0)
    x_ev[38] = min(5.0, float(pk_goal_d10[i_loss]) / 240.0)
    x_ev[39] = min(5.0, float(pk_goal_d10[i_gain]) / 240.0)
    x_ev[40] = min(5.0, float(pk_goal_d10[gap_lo:gap_hi].min()) / 240.0) if gap_hi > gap_lo else 5.0
    x_ev[41] = min(5.0, min(f_goal_d, t_goal_d) / 240.0)
    x_ev[42] = float(np.clip(shot_to_net / 1200.0, -2.0, 2.0))
    x_ev[43] = float(np.clip(reb_away / 1200.0, -2.0, 2.0))
    x_ev[44] = float(to_is_g and (t_dur <= 0.35 or t_nact <= 3))

    # 45..59: 30 Hz Physics, Co-Travel Gap & Battle Kinematics (15)
    f_min_d = float(f_d[f_s0 : f_s1 + 1].min()) if f_s1 >= f_s0 else float(f_d[i_loss])
    t_min_d = float(t_d[t_s0 : t_s1 + 1].min()) if t_s1 >= t_s0 else float(t_d[i_gain])

    # Co-travel gap over pre-stint and post-stint
    f_cotravel = 0.0
    if from_mi >= 0 and f_s1 > f_s0 and bool(pres_m[f_s0, from_mi]) and bool(pres_m[f_s1, from_mi]):
        pk_disp = float(np.hypot(*(pk_xy10[f_s1] - pk_xy10[f_s0])))
        pl_disp = float(np.hypot(*(xy_m[f_s1, from_mi] - xy_m[f_s0, from_mi])))
        f_cotravel = abs(pk_disp - pl_disp)
    t_cotravel = 0.0
    if to_mi >= 0 and t_s1 > t_s0 and bool(pres_m[t_s0, to_mi]) and bool(pres_m[t_s1, to_mi]):
        pk_disp = float(np.hypot(*(pk_xy10[t_s1] - pk_xy10[t_s0])))
        pl_disp = float(np.hypot(*(xy_m[t_s1, to_mi] - xy_m[t_s0, to_mi])))
        t_cotravel = abs(pk_disp - pl_disp)

    # 30 Hz slice across [i_loss - 3 .. i_gain + 3] for sharpest kink / max acc / max speed
    tr_lo, tr_hi = max(0, i_loss - 3), min(T, i_gain + 4)
    min_kink = float(pk_kink10[tr_lo:tr_hi].min()) if tr_hi > tr_lo else 1.0
    max_acc = float(pk_acc10[tr_lo:tr_hi].max()) if tr_hi > tr_lo else 0.0
    t30 = cache["t30"]
    if len(t30) > 0:
        vt = cache["video_times"]
        j0 = int(np.searchsorted(t30, float(vt[tr_lo]) - 0.05, side="left"))
        j1 = int(np.searchsorted(t30, float(vt[min(T - 1, tr_hi - 1)]) + 0.05, side="right"))
        if j1 > j0:
            min_kink = min(min_kink, float(cache["kink30"][j0:j1].min()))
            max_acc = max(max_acc, float(cache["acc30"][j0:j1].max()))

    spatial_jump = float(np.hypot(*(pk_xy10[i_gain] - pk_xy10[i_loss])))
    ft_sep = 600.0
    if (
        from_mi >= 0 and to_mi >= 0
        and bool(pres_m[i_loss, from_mi]) and bool(pres_m[i_loss, to_mi])
        and np.isfinite(xy_m[i_loss, from_mi, 0]) and np.isfinite(xy_m[i_loss, to_mi, 0])
    ):
        ft_sep = float(np.hypot(*(xy_m[i_loss, from_mi] - xy_m[i_loss, to_mi])))

    x_ev[45] = min(5.0, f_min_d / 120.0)
    x_ev[46] = min(5.0, t_min_d / 120.0)
    x_ev[47] = min(3.0, f_cotravel / 120.0)
    x_ev[48] = min(3.0, t_cotravel / 120.0)
    x_ev[49] = min(2.5, float(pk_spd10[max(0, i_loss - 5) : i_loss + 1].mean()) / 1200.0)
    x_ev[50] = min(2.5, float(pk_spd10[gap_lo:gap_hi].max()) / 1200.0) if gap_hi > gap_lo else 0.0
    x_ev[51] = min(2.5, float(pk_spd10[i_gain : min(T, i_gain + 6)].mean()) / 1200.0)
    x_ev[52] = min_kink
    x_ev[53] = min(3.0, max_acc / 2400.0)
    x_ev[54] = min(5.0, spatial_jump / 240.0)
    x_ev[55] = float(pk_em10[gap_lo:gap_hi].mean()) if gap_hi > gap_lo else 0.0
    x_ev[56] = float(pk_p24_10[gap_lo:gap_hi].mean()) if gap_hi > gap_lo else 0.0
    x_ev[57] = min(1.5, float(pk_dh10[gap_lo:gap_hi].max()) / 60.0) if gap_hi > gap_lo else 0.0
    x_ev[58] = min(3.0, float(pk_board_d10[i_loss]) / 120.0)
    x_ev[59] = min(5.0, ft_sep / 120.0)

    # 60..65: Local t_loss Drift Cues & Battle Density (6)
    w_lo, w_hi = max(0, i_loss - 10), min(T, i_loss + 11)
    if w_hi - w_lo >= 3:
        # Sharpest drop in from_team ctrl
        diffs = ft_csum[w_lo : w_hi - 1] - ft_csum[w_lo + 1 : w_hi]
        i_drop = w_lo + int(np.argmax(diffs))
        dt_drop = float(i_drop - i_loss) * STEP_S
        i_tpk = w_lo + int(np.argmax(tp[w_lo:w_hi]))
        dt_tpk = float(i_tpk - i_loss) * STEP_S
        i_rpk = w_lo + int(np.argmax(f_rp[w_lo:w_hi]))
        dt_rpk = float(i_rpk - i_loss) * STEP_S
        i_kpk = w_lo + int(np.argmin(pk_kink10[w_lo:w_hi]))
        dt_kpk = float(i_kpk - i_loss) * STEP_S
        close_idxs = np.where(f_d[w_lo:w_hi] <= 48.0)[0]
        dt_close = float(w_lo + int(close_idxs[-1]) - i_loss) * STEP_S if len(close_idxs) > 0 else 0.0
    else:
        dt_drop = dt_tpk = dt_rpk = dt_kpk = dt_close = 0.0

    x_ev[60] = float(np.clip(dt_drop, -1.0, 1.0))
    x_ev[61] = float(np.clip(dt_tpk, -1.0, 1.0))
    x_ev[62] = float(np.clip(dt_rpk, -1.0, 1.0))
    x_ev[63] = float(np.clip(dt_kpk, -1.0, 1.0))
    x_ev[64] = float(np.clip(dt_close, -1.0, 1.0))
    x_ev[65] = min(2.0, float(tt_near[i_loss] + ft_near[i_gain]) / 6.0)

    x_seq = np.nan_to_num(x_seq, nan=0.0, posinf=0.0, neginf=0.0)
    x_ev = np.nan_to_num(x_ev, nan=0.0, posinf=0.0, neginf=0.0)
    return x_seq, x_ev, involves_goalie


class TurnoverRefiner(nn.Module):
    """Lightweight detached temporal + event-summary turnover refiner (~300K params)."""

    def __init__(self, cfg: TurnoverHeadConfig = DEFAULT_TO_HEAD_CFG) -> None:
        super().__init__()
        self.cfg = cfg
        d = int(cfg.d_model)
        l_seq = int(cfg.pre_frames) + 1 + int(cfg.post_frames)

        self.seq_in = nn.Sequential(
            nn.Linear(int(cfg.seq_feat_dim), d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(float(cfg.dropout)),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, l_seq, d) * 0.02)

        # Residual depthwise-separable temporal conv block for crisp local transitions
        self.conv1 = nn.Conv1d(d, d, kernel_size=3, padding=1)
        self.conv_norm1 = nn.LayerNorm(d)
        self.conv2 = nn.Conv1d(d, d, kernel_size=5, padding=2)
        self.conv_norm2 = nn.LayerNorm(d)
        self.conv_drop = nn.Dropout(float(cfg.dropout))

        if int(cfg.n_layers) > 0:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d,
                nhead=int(cfg.n_heads),
                dim_feedforward=d * 2,
                dropout=float(cfg.dropout),
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder: nn.Module = nn.TransformerEncoder(
                enc_layer, num_layers=int(cfg.n_layers), enable_nested_tensor=False
            )
        else:
            self.encoder = nn.Identity()

        # Dual attentive pooling (loss-anchored + full-window)
        self.pool_attn = nn.Linear(d, 2)

        self.ev_mlp = nn.Sequential(
            nn.Linear(int(cfg.ev_feat_dim), d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(float(cfg.dropout)),
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )

        self.fuse = nn.Sequential(
            nn.Linear(3 * d, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(float(cfg.dropout)),
        )
        self.to_head = nn.Linear(d, 1)
        self.dt_head = nn.Linear(d, 1)
        self.path_head = nn.Linear(d, len(TO_PATH_LABELS))

        if cfg.use_phys_skip:
            self.ev_skip_to = nn.Linear(int(cfg.ev_feat_dim), 1)
            self.ev_skip_dt = nn.Linear(int(cfg.ev_feat_dim), 1)
        else:
            self.ev_skip_to = None
            self.ev_skip_dt = None

    def forward(
        self,
        x_seq: torch.Tensor,   # (B, L, F_seq)
        x_ev: torch.Tensor,    # (B, F_ev)
    ) -> dict[str, torch.Tensor]:
        B, L, _ = x_seq.shape
        h = self.seq_in(x_seq) + self.pos_emb[:, :L, :]
        # Residual temporal conv
        c1 = F.gelu(self.conv1(h.transpose(1, 2)).transpose(1, 2))
        h = self.conv_norm1(h + self.conv_drop(c1))
        c2 = F.gelu(self.conv2(h.transpose(1, 2)).transpose(1, 2))
        h = self.conv_norm2(h + self.conv_drop(c2))
        h = self.encoder(h)

        # Mask out invalid (out-of-bounds / non-broadcast) timesteps in attention pooling
        valid = x_seq[:, :, -1] > 0.5
        any_v = valid.any(dim=1, keepdim=True)
        safe_valid = torch.where(any_v, valid, torch.ones_like(valid))
        attn_logits = self.pool_attn(h)  # (B, L, 2)
        attn_logits = attn_logits.masked_fill(~safe_valid.unsqueeze(-1), -1e4)
        attn_w = torch.softmax(attn_logits, dim=1)  # (B, L, 2)
        p0 = (h * attn_w[:, :, 0:1]).sum(dim=1)
        p1 = (h * attn_w[:, :, 1:2]).sum(dim=1)

        ev_h = self.ev_mlp(x_ev)
        fused = self.fuse(torch.cat([p0, p1, ev_h], dim=-1))

        logit_to = self.to_head(fused).squeeze(-1)
        raw_dt = self.dt_head(fused).squeeze(-1)
        if self.ev_skip_to is not None and self.ev_skip_dt is not None:
            logit_to = logit_to + self.ev_skip_to(x_ev).squeeze(-1)
            raw_dt = raw_dt + self.ev_skip_dt(x_ev).squeeze(-1)
        dt_offset = float(self.cfg.max_dt_s) * torch.tanh(raw_dt)
        path_logits = self.path_head(fused)
        return {
            "logit_to": logit_to,
            "dt_offset": dt_offset,
            "path_logits": path_logits,
        }


def nms_turnovers(
    events: Sequence[dict[str, Any]],
    *,
    nms_tol_s: float = 0.70,
    nms_any_dir_tol_s: float = 0.0,
) -> list[dict[str, Any]]:
    """Score-ordered non-maximum suppression for refined turnover events."""
    if not events:
        return []
    ordered = sorted(
        events,
        key=lambda e: (
            -float(e.get("to_refiner_prob", 1.0)),
            -int(bool(e.get("to_refiner_is_baseline", False))),
            float(e["t_loss"]),
        ),
    )
    kept: list[dict[str, Any]] = []
    for ev in ordered:
        tl = float(ev["t_loss"])
        ft = ev.get("from_team")
        tt = ev.get("to_team")
        drop = False
        for ex in kept:
            dt = abs(tl - float(ex["t_loss"]))
            same_dir = (ft == ex.get("from_team")) and (tt == ex.get("to_team"))
            if same_dir and dt <= nms_tol_s + 1e-9:
                drop = True
                break
            if nms_any_dir_tol_s > 0.0 and dt <= nms_any_dir_tol_s + 1e-9:
                drop = True
                break
        if not drop:
            kept.append(ev)
    kept.sort(key=lambda e: float(e["t_loss"]))
    return kept


@torch.no_grad()
def score_turnover_candidates(
    heads: Sequence[TurnoverRefiner],
    x_seq: np.ndarray,  # (N, L, F_seq)
    x_ev: np.ndarray,   # (N, F_ev)
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run ensemble inference -> ``(probs [N], dt_offset [N], path_probs [N, 3])``."""
    N = int(x_seq.shape[0])
    if N == 0 or not heads:
        return (
            np.zeros((N,), dtype=np.float32),
            np.zeros((N,), dtype=np.float32),
            np.zeros((N, len(TO_PATH_LABELS)), dtype=np.float32),
        )
    xs_t = torch.from_numpy(np.asarray(x_seq, dtype=np.float32)).to(device)
    xe_t = torch.from_numpy(np.asarray(x_ev, dtype=np.float32)).to(device)

    p_sum = None
    dt_sum = None
    pp_sum = None
    for hd in heads:
        out = hd(xs_t, xe_t)
        pr = torch.sigmoid(out["logit_to"].float()).cpu().numpy()
        dt = out["dt_offset"].float().cpu().numpy()
        pp = torch.softmax(out["path_logits"].float(), dim=-1).cpu().numpy()
        p_sum = pr if p_sum is None else (p_sum + pr)
        dt_sum = dt if dt_sum is None else (dt_sum + dt)
        pp_sum = pp if pp_sum is None else (pp_sum + pp)
    inv = 1.0 / float(len(heads))
    assert p_sum is not None and dt_sum is not None and pp_sum is not None
    return (p_sum * inv).astype(np.float32), (dt_sum * inv).astype(np.float32), (pp_sum * inv).astype(np.float32)


def decode_candidates_with_scores(
    cands: Sequence[dict[str, Any]],
    probs: np.ndarray,
    dt_offsets: np.ndarray,
    path_probs: np.ndarray,
    involves_goalie: Sequence[bool],
    *,
    cfg: TurnoverHeadConfig = DEFAULT_TO_HEAD_CFG,
    t_bounds: tuple[float, float] | None = None,
    times: np.ndarray | None = None,
    non_broadcast: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Apply asymmetric thresholds, optional ``dt_offset`` refinement, and NMS."""
    has_nb = times is not None and non_broadcast is not None and len(times) > 0 and len(times) == len(non_broadcast)

    def _is_nb(t_val: float) -> bool:
        if not has_nb:
            return False
        assert times is not None and non_broadcast is not None
        idx_t = int(np.argmin(np.abs(times - t_val)))
        return bool(non_broadcast[idx_t])

    out: list[dict[str, Any]] = []
    for idx, c in enumerate(cands):
        prob = float(probs[idx])
        is_base = bool(c.get("is_baseline", False))
        is_g = bool(involves_goalie[idx])
        if is_base:
            tau = float(cfg.tau_goalie_base) if is_g else float(cfg.tau_baseline)
        else:
            tau = float(cfg.tau_goalie_relaxed) if is_g else float(cfg.tau_relaxed)
        if prob < tau:
            continue

        t_raw = float(c["t_loss"])
        if _is_nb(t_raw):
            continue
        dt_val = float(dt_offsets[idx]) if cfg.use_dt_refine else 0.0
        # Round refined timestamp to 0.1 s grid for clean alignment with 10 Hz frames
        t_new = round(t_raw + round(dt_val, 1), 3)
        if t_bounds is not None:
            t_new = round(float(np.clip(t_new, t_bounds[0], t_bounds[1])), 3)
        if _is_nb(t_new):
            t_new = round(t_raw, 3)

        # Preserve baseline path if baseline had contested_s >= 0.3; else use predicted path
        if is_base and float(c.get("contested_s", 0.0)) >= 0.3 - 1e-9:
            path = "via_contested"
        else:
            path = TO_PATH_LABELS[int(np.argmax(path_probs[idx]))]

        t_gain = float(c.get("t_gain", t_raw + float(c.get("gap_s", 0.0))))
        gap_new = round(max(0.0, t_gain - t_new), 3)
        # A tile may clip the gain or an offset may shrink a gap. Neither
        # provides evidence to shorten an unobserved interval.
        if float(c.get("no_call_gap_s", 0.0)) > 0:
            t_new = t_raw
            gap_new = round(float(c["gap_s"]), 3)
        out.append({
            "t_loss": t_new,
            "from_player": c.get("from_player"),
            "from_team": c.get("from_team"),
            "to_player": c.get("to_player"),
            "to_team": c.get("to_team"),
            "path": path,
            "gap_s": gap_new,
            "contested_s": round(float(c.get("contested_s", 0.0)), 2),
            "no_call_gap_s": round(float(c.get("no_call_gap_s", 0.0)), 2),
            "to_refiner_prob": round(prob, 4),
            "to_refiner_is_baseline": is_base,
            "to_refiner_src_bits": int(c.get("src_bits", 1 if is_base else 2)),
            "t_loss_raw": round(t_raw, 3),
        })

    return nms_turnovers(
        out,
        nms_tol_s=float(cfg.nms_tol_s),
        nms_any_dir_tol_s=float(cfg.nms_any_dir_tol_s),
    )


@torch.no_grad()
def decode_window_turnovers_refined(
    heads: Sequence[TurnoverRefiner],
    win: dict[str, Any],
    *,
    own_probs: np.ndarray,
    rel_probs: np.ndarray,
    rec_probs: np.ndarray,
    stick_off: np.ndarray,
    video_times: np.ndarray,
    baseline_events: Sequence[dict[str, Any]],
    team_of: dict[str, str],
    device: torch.device,
    ctrl_probs: np.ndarray | None = None,
    to_probs: np.ndarray | None = None,
    free_grid_probs: np.ndarray | None = None,
    traj3d_30hz: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None = None,
    puck_xy_10hz: np.ndarray | None = None,
    puck_state_10hz: np.ndarray | None = None,
    times: np.ndarray | None = None,
    prop_cfg: TurnoverProposalConfig | None = None,
    head_cfg: TurnoverHeadConfig | None = None,
    keep_lo_local: int = 0,
    keep_hi_local: int | None = None,
) -> list[dict[str, Any]]:
    """End-to-end Stage-1 proposal + Stage-2 TurnoverRefiner inference for one window/tile."""
    if not heads:
        return list(baseline_events)
    pcfg = prop_cfg or DEFAULT_TO_PROP_CFG
    hcfg = head_cfg or heads[0].cfg

    cache = prepare_turnover_window_cache(
        player_xy=win["player_xy"],
        player_present=win["player_present"],
        player_team=win["player_team"],
        player_is_goalie=win["player_is_goalie"],
        non_broadcast=win["non_broadcast"],
        video_times=video_times,
        player_ids=win["player_ids"],
        k_act=int(win["K_act"]),
        own_probs=own_probs,
        rel_probs=rel_probs,
        rec_probs=rec_probs,
        stick_off=stick_off,
        ctrl_probs=ctrl_probs,
        to_probs=to_probs,
        free_grid_probs=free_grid_probs,
        traj3d_30hz=traj3d_30hz,
        puck_xy_10hz=puck_xy_10hz,
        puck_state_10hz=puck_state_10hz,
        times=times,
    )
    cands = propose_turnover_candidates(
        cache,
        baseline_events=baseline_events,
        team_of=team_of,
        cfg=pcfg,
        keep_lo_local=keep_lo_local,
        keep_hi_local=keep_hi_local,
    )
    if not cands:
        return []

    xs_list: list[np.ndarray] = []
    xe_list: list[np.ndarray] = []
    g_list: list[bool] = []
    for c in cands:
        xs, xe, ig = extract_turnover_candidate_features(
            cache, c, pre_frames=hcfg.pre_frames, post_frames=hcfg.post_frames
        )
        xs_list.append(xs)
        xe_list.append(xe)
        g_list.append(ig)

    x_seq = np.stack(xs_list, axis=0)
    x_ev = np.stack(xe_list, axis=0)
    probs, dt_offs, path_probs = score_turnover_candidates(heads, x_seq, x_ev, device)
    ts_arr = cache["times"]
    t_bounds = (float(ts_arr[0]), float(ts_arr[-1])) if len(ts_arr) > 0 else None
    return decode_candidates_with_scores(
        cands, probs, dt_offs, path_probs, g_list, cfg=hcfg, t_bounds=t_bounds,
        times=ts_arr, non_broadcast=cache["non_broadcast"],
    )


def pack_turnover_checkpoint(
    state_dict: dict[str, torch.Tensor],
    head_cfg: TurnoverHeadConfig,
    dst: str | Path,
    *,
    prop_cfg: TurnoverProposalConfig = DEFAULT_TO_PROP_CFG,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Save a compact fp16 TurnoverRefiner checkpoint (<= 1.0 MB/seed)."""
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fp16_sd = {
        k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        for k, v in state_dict.items()
    }
    payload = {
        "architecture": "TurnoverRefiner",
        "config": head_cfg.to_dict(),
        "proposal_config": prop_cfg.to_dict(),
        "state_dict": fp16_sd,
        "meta": dict(meta or {}),
    }
    torch.save(payload, dst_path)
    return dst_path


def load_turnover_heads(
    paths: Sequence[str | Path],
    device: torch.device | str = "cpu",
) -> list[TurnoverRefiner]:
    """Load one or more fp16/fp32 TurnoverRefiner checkpoints onto ``device``."""
    from deephockeyvision.model_io import load_checkpoint

    dev = torch.device(device)
    out: list[TurnoverRefiner] = []
    for p in paths:
        raw = load_checkpoint(Path(p), map_location="cpu")
        cfg = TurnoverHeadConfig(**raw["config"])
        mod = TurnoverRefiner(cfg)
        mod.proposal_cfg = TurnoverProposalConfig(**raw["proposal_config"])
        sd = {
            k: (v.float() if v.is_floating_point() else v)
            for k, v in raw["state_dict"].items()
        }
        mod.load_state_dict(sd, strict=True)
        mod.to(dev)
        mod.eval()
        out.append(mod)
    return out
