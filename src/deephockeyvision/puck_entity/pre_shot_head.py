"""Detached shot-anchored pre-shot pass refinement head (PreShotPassRefiner).

Operates strictly causally over the ``[t_shot - 4.8s .. t_shot]`` window (zero
post-shot frames, ensuring strict outcome-blindness across goals, saves,
misses, and blocked shots) on top of frozen EntityPuck representations,
detached ControlTurnoverHead control/turnover probabilities, and continuous
30 Hz PuckTrajNet3D trajectory kinematics.

Fuses:
  1. Multi-anchor spatiotemporal pass-pointer posteriors (both shot-frame and
     causal reception-onset queries mapped onto a shared 4.8 s release grid);
  2. Continuous 30 Hz flight-path kinematics (start/end stick proximity, chord
     alignment, velocity alignment, path straightness, perpendicular deviation,
     speed/acceleration, visibility fraction, airborne height, and intervening
     defender/goalie clearance);
  3. Intervening opponent/goalie control mass, third-teammate mass, and
     turnover probabilities;
  4. Compact bottlenecked entity representations with high-dropout residual
     fusion.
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

from deephockeyvision.puck_entity.features import (
    BLUE_LINE_LEFT_IN,
    BLUE_LINE_RIGHT_IN,
    CENTER_Y_IN,
    MAX_PLAYERS,
    RINK_L,
    RINK_W,
)
from deephockeyvision.puck_entity.model import (
    FREE_GRID_CELL_IN,
    FREE_GRID_H,
    FREE_GRID_W,
    PTR_LOOKBACK,
)

PRE_SHOT_LOOKBACK = 48  # 4.8 s at 10 Hz (covers up to ~3.5 s hold + ~1.3 s flight)
TIME_FEAT_DIM = 38
CAND_FEAT_DIM = 56
PTR_CHAN_SLICE = slice(0, 11)  # indices of frozen PassPointerHead channels in X_cand


@dataclass(frozen=True)
class PreShotHeadConfig:
    """Architecture and decoding configuration for PreShotPassRefiner."""

    time_feat_dim: int = TIME_FEAT_DIM
    cand_feat_dim: int = CAND_FEAT_DIM
    use_h: bool = False
    h_dim: int = 192
    h_bottleneck: int = 32
    d_model: int = 128
    n_heads: int = 4
    dropout: float = 0.30
    lookback: int = PRE_SHOT_LOOKBACK
    ptr_weight: float = 0.40
    pass_thresh: float = 0.32
    binary_blend: float = 0.50

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_causal_onset(
    own_probs: np.ndarray,
    player_present: np.ndarray,
    rec_slot: int,
    t_q: int,
    *,
    max_hold_frames: int = 30,
    min_own_prob: float = 0.30,
    max_gap: int = 2,
    rec_probs: np.ndarray | None = None,
) -> int:
    """Estimate the causal reception onset frame ``<= t_q`` for ``rec_slot``.

    Walks strictly backward from ``t_q`` through contiguous ownership frames
    (bridging up to ``max_gap`` brief dropouts), falling back to a strong
    recent reception event peak if ownership was brief.
    """
    T = int(own_probs.shape[0])
    if T == 0 or t_q <= 0:
        return max(0, int(t_q))
    t_q = min(int(t_q), T - 1)
    lo_lim = max(0, t_q - int(max_hold_frames))

    # First check if receiver owns at/just before t_q
    anchor = t_q
    if not (bool(player_present[t_q, rec_slot]) and float(own_probs[t_q, 1 + rec_slot]) >= min_own_prob):
        for back in range(1, min(4, t_q + 1)):
            jj = t_q - back
            if bool(player_present[jj, rec_slot]) and float(own_probs[jj, 1 + rec_slot]) >= min_own_prob:
                anchor = jj
                break

    i_rec = anchor
    gap = 0
    j = anchor - 1
    while j >= lo_lim and gap <= max_gap:
        if bool(player_present[j, rec_slot]) and float(own_probs[j, 1 + rec_slot]) >= min_own_prob:
            i_rec = j
            gap = 0
        else:
            gap += 1
        j -= 1

    # If no ownership stint was found, check for a clear reception spike near t_q
    if i_rec == t_q and rec_probs is not None:
        best_r = 0.25
        best_t = t_q
        for j in range(max(0, t_q - 6), t_q + 1):
            if bool(player_present[j, rec_slot]):
                rv = float(rec_probs[j, rec_slot])
                if rv > best_r:
                    best_r = rv
                    best_t = j
        i_rec = best_t

    return int(i_rec)


def _fg_mass_3x3(fg_t: np.ndarray, x_in: float, y_in: float) -> float:
    gx = int(np.clip(x_in / FREE_GRID_CELL_IN, 0, FREE_GRID_W - 1))
    gy = int(np.clip(y_in / FREE_GRID_CELL_IN, 0, FREE_GRID_H - 1))
    y0, y1 = max(0, gy - 1), min(FREE_GRID_H, gy + 2)
    x0, x1 = max(0, gx - 1), min(FREE_GRID_W, gx + 2)
    return float(fg_t[y0:y1, x0:x1].sum())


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


def extract_preshot_query_features(
    *,
    player_xy: np.ndarray,                # (T, K, 2)
    player_present: np.ndarray,           # (T, K) bool
    player_team: np.ndarray,              # (K,) int in {-1, 0, 1}
    player_is_goalie: np.ndarray,         # (K,) bool
    non_broadcast: np.ndarray,            # (T,) bool
    video_times: np.ndarray,              # (T,) float32
    own_probs: np.ndarray,                # (T, K+1) float32
    rel_probs: np.ndarray,                # (T, K) float32
    rec_probs: np.ndarray,                # (T, K) float32
    stick_off: np.ndarray,                # (T, K, 2) float32
    h_emb: np.ndarray,                    # (T, K+1, D) float32
    t_q: int,
    rec_slot: int,
    t_rec_est: int | None = None,
    free_grid_probs: np.ndarray | None = None,   # (T, 34, 80) float32
    ctrl_probs: np.ndarray | None = None,        # (T, K+1) float32
    to_probs: np.ndarray | None = None,          # (T,) float32
    ptr_shot_probs: np.ndarray | None = None,    # (1 + 36*K,) float32
    ptr_recv_probs: np.ndarray | None = None,    # (1 + 36*K,) float32
    ptr_recv_t_q: int | None = None,             # frame index where ptr_recv_probs was queried
    ptr_s1_s2_diff: np.ndarray | None = None,    # (1 + 36*K,) float32
    traj3d_30hz: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None = None,
    puck_xy_10hz: np.ndarray | None = None,
    puck_state_10hz: np.ndarray | None = None,
    lookback: int = PRE_SHOT_LOOKBACK,
) -> dict[str, np.ndarray]:
    """Extract strictly causal ``[t_q - lookback .. t_q]`` multi-modal query tensors.

    Returns a dict with:
      - ``x_time``: ``(W+1, TIME_FEAT_DIM)`` float32
      - ``x_cand``: ``(W, K, CAND_FEAT_DIM)`` float32
      - ``cand_valid``: ``(W, K)`` bool
      - ``h_q``: ``(D,)`` float32
      - ``h_rec``: ``(D,)`` float32
      - ``h_cand``: ``(W, K, D)`` float32 (zeroed outside ``cand_valid``)
      - ``t_rec_est``: scalar int32
    """
    T, K = int(player_xy.shape[0]), int(player_xy.shape[1])
    W = int(lookback)
    D = int(h_emb.shape[-1])
    t_q = int(np.clip(t_q, 0, max(0, T - 1)))
    rec_slot = int(rec_slot)

    if t_rec_est is None:
        t_rec_est = estimate_causal_onset(
            own_probs, player_present, rec_slot, t_q, rec_probs=rec_probs
        )
    t_rec_est = int(np.clip(t_rec_est, 0, t_q))

    cp = ctrl_probs if ctrl_probs is not None else own_probs
    tp = to_probs if to_probs is not None else np.zeros((T,), dtype=np.float32)
    sh_team = int(player_team[rec_slot])

    # Stick coordinates (clamped inside rink)
    stick_xy = np.empty((T, K, 2), dtype=np.float32)
    stick_xy[..., 0] = np.clip(player_xy[..., 0] + np.clip(stick_off[..., 0], -72.0, 72.0), 0.0, RINK_L)
    stick_xy[..., 1] = np.clip(player_xy[..., 1] + np.clip(stick_off[..., 1], -72.0, 72.0), 0.0, RINK_W)

    # Free-grid peaks if available
    if free_grid_probs is not None:
        fg_pk_xy, fg_pk_p = _fg_peak_xy_and_prob(free_grid_probs)
    else:
        fg_pk_xy = np.full((T, 2), np.array([RINK_L * 0.5, RINK_W * 0.5], dtype=np.float32), dtype=np.float32)
        fg_pk_p = np.zeros((T,), dtype=np.float32)

    # 30 Hz continuous trajectory arrays (sliced tightly to window [t(t_q-W)-0.15 .. t(t_q)+0.05])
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
            video_times, free_grid_probs, puck_xy_10hz, puck_state_10hz
        )

    t_lo_idx = max(0, t_q - W)
    tv_lo = float(video_times[t_lo_idx]) - 0.15
    tv_hi = float(video_times[t_q]) + 0.015
    j0 = int(np.searchsorted(t30_all, tv_lo, side="left"))
    j1 = int(np.searchsorted(t30_all, tv_hi, side="right"))
    t30 = t30_all[j0:j1]
    em30 = em30_all[j0:j1]
    xy30 = xy30_all[j0:j1]
    p24_30 = p24_all[j0:j1]
    dh30 = dh_all[j0:j1]
    L30 = int(len(t30))

    # 30 Hz velocities, speeds, accelerations, and cumulative path length
    vel30 = np.zeros((L30, 2), dtype=np.float32)
    spd30 = np.zeros((L30,), dtype=np.float32)
    acc30 = np.zeros((L30,), dtype=np.float32)
    cum_len = np.zeros((L30,), dtype=np.float32)
    cum_em = np.zeros((L30 + 1,), dtype=np.float32)
    cum_p24 = np.zeros((L30 + 1,), dtype=np.float32)
    if L30 >= 2:
        dt_f = np.maximum(t30[1:] - t30[:-1], 0.015)
        dxy_f = xy30[1:] - xy30[:-1]
        step_len = np.hypot(dxy_f[:, 0], dxy_f[:, 1])
        cum_len[1:] = np.cumsum(step_len)
        vel30[:-1] = np.clip(dxy_f / dt_f[:, None], -2400.0, 2400.0)
        vel30[-1] = vel30[-2]
        if L30 >= 3:
            dt_c = np.maximum(t30[2:] - t30[:-2], 0.03)
            vel30[1:-1] = np.clip((xy30[2:] - xy30[:-2]) / dt_c[:, None], -2400.0, 2400.0)
        spd30 = np.hypot(vel30[:, 0], vel30[:, 1])
        if L30 >= 3:
            dt_c = np.maximum(t30[2:] - t30[:-2], 0.03)
            dv = vel30[2:] - vel30[:-2]
            acc30[1:-1] = np.clip(np.hypot(dv[:, 0], dv[:, 1]) / dt_c, 0.0, 6000.0)
    if L30 > 0:
        cum_em[1:] = np.cumsum(em30.astype(np.float32))
        cum_p24[1:] = np.cumsum(p24_30)

    # Team masks
    same_team = (player_team == sh_team) & (sh_team >= 0)
    opp_team = (player_team != sh_team) & (player_team >= 0) & (sh_team >= 0)
    opp_skater = opp_team & (~player_is_goalie)
    opp_goalie = opp_team & player_is_goalie
    other_mate = same_team.copy()
    other_mate[rec_slot] = False

    # Map each 10 Hz window frame w_i in [0..W] -> global tau = t_q - W + w_i -> nearest 30 Hz idx
    w_taus = np.arange(t_q - W, t_q + 1, dtype=np.int32)  # length W+1; last entry is t_q
    in_bounds = (w_taus >= 0) & (w_taus < T)
    tau_idx30 = np.full((W + 1,), -1, dtype=np.int32)
    if L30 > 0:
        for wi in range(W + 1):
            if not bool(in_bounds[wi]):
                continue
            tv = float(video_times[int(w_taus[wi])])
            pos = int(np.searchsorted(t30, tv))
            if pos <= 0:
                best = 0
            elif pos >= L30:
                best = L30 - 1
            else:
                best = pos if abs(float(t30[pos]) - tv) < abs(float(t30[pos - 1]) - tv) else (pos - 1)
            if abs(float(t30[best]) - tv) <= 0.12:
                tau_idx30[wi] = best

    # Precompute 30 Hz puck min-distance to opposing skaters and opposing goalie
    opp_dist_30 = np.full((L30,), 600.0, dtype=np.float32)
    goalie_dist_30 = np.full((L30,), 600.0, dtype=np.float32)
    if L30 > 0:
        vt_win = video_times[t_lo_idx : t_q + 1]
        if len(vt_win) > 0:
            near_10 = np.clip(
                np.searchsorted(vt_win, t30) - 1, 0, max(0, len(vt_win) - 1)
            )
            for j in range(L30):
                t10 = t_lo_idx + int(near_10[j])
                if t10 + 1 <= t_q and abs(float(video_times[t10 + 1]) - float(t30[j])) < abs(float(video_times[t10]) - float(t30[j])):
                    t10 += 1
                px_j, py_j = float(xy30[j, 0]), float(xy30[j, 1])
                pres_j = player_present[t10]
                if bool((pres_j & opp_skater).any()):
                    m = pres_j & opp_skater
                    d_o = np.hypot(stick_xy[t10, m, 0] - px_j, stick_xy[t10, m, 1] - py_j)
                    opp_dist_30[j] = float(d_o.min())
                if bool((pres_j & opp_goalie).any()):
                    m = pres_j & opp_goalie
                    d_g = np.hypot(player_xy[t10, m, 0] - px_j, player_xy[t10, m, 1] - py_j)
                    goalie_dist_30[j] = float(d_g.min())

    # --- 1. Build X_time: (W+1, TIME_FEAT_DIM) + per-frame summary arrays for O(1) prefix sums ---
    x_time = np.zeros((W + 1, TIME_FEAT_DIM), dtype=np.float32)
    w_opp_own_max = np.zeros((W + 1,), dtype=np.float32)
    w_opp_ctrl_max = np.zeros((W + 1,), dtype=np.float32)
    w_g_own = np.zeros((W + 1,), dtype=np.float32)
    w_g_ctrl = np.zeros((W + 1,), dtype=np.float32)
    w_to = np.zeros((W + 1,), dtype=np.float32)

    for wi in range(W + 1):
        if not bool(in_bounds[wi]):
            continue
        tau = int(w_taus[wi])
        if bool(non_broadcast[tau]):
            x_time[wi, 36] = float(t_q - tau) / float(W)
            continue

        pres_t = player_present[tau]
        op_t = own_probs[tau]
        cp_t = cp[tau]
        sh_p = bool(pres_t[rec_slot])

        # Shooter velocity (strictly causal <= t_q)
        sh_spd = 0.0
        if sh_p:
            ta = max(0, tau - 1)
            tb = min(t_q, tau + 1)
            if bool(player_present[ta, rec_slot]) and bool(player_present[tb, rec_slot]) and tb > ta:
                dt_v = max(0.05, float(video_times[tb] - video_times[ta]))
                sh_spd = math.hypot(
                    float(player_xy[tb, rec_slot, 0] - player_xy[ta, rec_slot, 0]),
                    float(player_xy[tb, rec_slot, 1] - player_xy[ta, rec_slot, 1]),
                ) / dt_v

        i30 = int(tau_idx30[wi])
        sh_pk_d = 5.0
        opp_pk_d = 5.0
        g_pk_d = 5.0
        if i30 >= 0:
            pk_x, pk_y = float(xy30[i30, 0]), float(xy30[i30, 1])
            if sh_p:
                lo3 = max(0, i30 - 1)
                hi3 = min(L30, i30 + 2)
                d_sh = np.hypot(xy30[lo3:hi3, 0] - stick_xy[tau, rec_slot, 0], xy30[lo3:hi3, 1] - stick_xy[tau, rec_slot, 1])
                sh_pk_d = min(5.0, float(d_sh.min()) / 120.0)
            opp_pk_d = min(5.0, float(opp_dist_30[i30]) / 120.0)
            g_pk_d = min(5.0, float(goalie_dist_30[i30]) / 120.0)
            pk_vx, pk_vy = float(vel30[i30, 0]), float(vel30[i30, 1])
            pk_spd, pk_acc = float(spd30[i30]), float(acc30[i30])
            pk_em = 1.0 if bool(em30[i30]) else 0.0
            pk_p24 = float(p24_30[i30])
            pk_dh = float(dh30[i30])
        else:
            pk_x, pk_y = float(fg_pk_xy[tau, 0]), float(fg_pk_xy[tau, 1])
            pk_vx = pk_vy = pk_spd = pk_acc = pk_em = pk_p24 = pk_dh = 0.0

        sh_fg_m = (
            _fg_mass_3x3(free_grid_probs[tau], float(stick_xy[tau, rec_slot, 0]), float(stick_xy[tau, rec_slot, 1]))
            if (sh_p and free_grid_probs is not None)
            else 0.0
        )

        # Team / opp / goalie masses
        om_mask = pres_t & other_mate
        os_mask = pres_t & opp_skater
        og_mask = pres_t & opp_goalie
        mate_own_sum = float(op_t[1:][om_mask].sum()) if bool(om_mask.any()) else 0.0
        mate_own_max = float(op_t[1:][om_mask].max()) if bool(om_mask.any()) else 0.0
        mate_ctrl_max = float(cp_t[1:][om_mask].max()) if bool(om_mask.any()) else 0.0
        opp_own_sum = float(op_t[1:][os_mask].sum()) if bool(os_mask.any()) else 0.0
        opp_own_max = float(op_t[1:][os_mask].max()) if bool(os_mask.any()) else 0.0
        opp_ctrl_max = float(cp_t[1:][os_mask].max()) if bool(os_mask.any()) else 0.0
        g_own = float(op_t[1:][og_mask].max()) if bool(og_mask.any()) else 0.0
        g_ctrl = float(cp_t[1:][og_mask].max()) if bool(og_mask.any()) else 0.0
        to_v = float(tp[tau])

        w_opp_own_max[wi] = opp_own_max
        w_opp_ctrl_max[wi] = opp_ctrl_max
        w_g_own[wi] = g_own
        w_g_ctrl[wi] = g_ctrl
        w_to[wi] = to_v

        top_own_c = int(np.argmax(op_t))
        top_ctrl_c = int(np.argmax(cp_t))

        x_time[wi, 0] = 1.0 if sh_p else 0.0
        x_time[wi, 1] = float(op_t[1 + rec_slot]) if sh_p else 0.0
        x_time[wi, 2] = float(cp_t[1 + rec_slot]) if sh_p else 0.0
        x_time[wi, 3] = float(rel_probs[tau, rec_slot]) if sh_p else 0.0
        x_time[wi, 4] = float(rec_probs[tau, rec_slot]) if sh_p else 0.0
        x_time[wi, 5] = 1.0 if top_own_c == (1 + rec_slot) else 0.0
        x_time[wi, 6] = 1.0 if top_ctrl_c == (1 + rec_slot) else 0.0
        x_time[wi, 7] = float(player_xy[tau, rec_slot, 0]) / RINK_L if sh_p else 0.5
        x_time[wi, 8] = float(player_xy[tau, rec_slot, 1]) / RINK_W if sh_p else 0.5
        x_time[wi, 9] = min(3.0, sh_spd / 600.0)
        x_time[wi, 10] = sh_pk_d
        x_time[wi, 11] = min(1.0, sh_fg_m)

        x_time[wi, 12] = float(op_t[0])
        x_time[wi, 13] = float(cp_t[0])
        x_time[wi, 14] = mate_own_sum
        x_time[wi, 15] = mate_own_max
        x_time[wi, 16] = mate_ctrl_max
        x_time[wi, 17] = opp_own_sum
        x_time[wi, 18] = opp_own_max
        x_time[wi, 19] = opp_ctrl_max
        x_time[wi, 20] = g_own
        x_time[wi, 21] = g_ctrl
        x_time[wi, 22] = g_pk_d
        x_time[wi, 23] = to_v
        x_time[wi, 24] = opp_pk_d

        x_time[wi, 25] = pk_x / RINK_L
        x_time[wi, 26] = pk_y / RINK_W
        x_time[wi, 27] = max(-2.0, min(2.0, pk_vx / 1200.0))
        x_time[wi, 28] = max(-2.0, min(2.0, pk_vy / 1200.0))
        x_time[wi, 29] = min(2.5, pk_spd / 1200.0)
        x_time[wi, 30] = min(3.0, pk_acc / 2400.0)
        x_time[wi, 31] = pk_em
        x_time[wi, 32] = pk_p24
        x_time[wi, 33] = min(1.5, pk_dh / 60.0)
        x_time[wi, 34] = min(5.0, float(fg_pk_p[tau]) * 10.0)
        x_time[wi, 35] = 1.0 if tau >= t_rec_est else 0.0
        x_time[wi, 36] = float(t_q - tau) / float(W)
        x_time[wi, 37] = 1.0

    # --- 2. Unpack frozen PassPointerHead distributions onto (W, K) ---
    ptr_s_grid = np.zeros((W, K), dtype=np.float32)
    ptr_s_mass = np.zeros((K,), dtype=np.float32)
    ptr_s_ppass = 0.0
    if ptr_shot_probs is not None and len(ptr_shot_probs) >= 1 + PTR_LOOKBACK * K:
        ptr_s_ppass = float(1.0 - float(ptr_shot_probs[0]))
        g_s = np.asarray(ptr_shot_probs[1 : 1 + PTR_LOOKBACK * K], dtype=np.float32).reshape(PTR_LOOKBACK, K)
        lim = min(W, PTR_LOOKBACK)
        ptr_s_grid[:lim] = g_s[:lim]
        ptr_s_mass = g_s.sum(axis=0)

    ptr_r_grid = np.zeros((W, K), dtype=np.float32)
    ptr_r_mass = np.zeros((K,), dtype=np.float32)
    ptr_r_ppass = 0.0
    ptr_r_tq = int(t_rec_est if ptr_recv_t_q is None else ptr_recv_t_q)
    if ptr_recv_probs is not None and len(ptr_recv_probs) >= 1 + PTR_LOOKBACK * K:
        ptr_r_ppass = float(1.0 - float(ptr_recv_probs[0]))
        g_r = np.asarray(ptr_recv_probs[1 : 1 + PTR_LOOKBACK * K], dtype=np.float32).reshape(PTR_LOOKBACK, K)
        ptr_r_mass = g_r.sum(axis=0)
        # Map dt_r (relative to ptr_r_tq) -> dt_shot = t_q - (ptr_r_tq - dt_r)
        shift = t_q - ptr_r_tq
        for dt_r in range(1, PTR_LOOKBACK + 1):
            dt_sh = dt_r + shift
            if 1 <= dt_sh <= W:
                ptr_r_grid[dt_sh - 1] = g_r[dt_r - 1]

    ptr_diff_grid = np.zeros((W, K), dtype=np.float32)
    if ptr_s1_s2_diff is not None and len(ptr_s1_s2_diff) >= 1 + PTR_LOOKBACK * K:
        g_d = np.asarray(ptr_s1_s2_diff[1 : 1 + PTR_LOOKBACK * K], dtype=np.float32).reshape(PTR_LOOKBACK, K)
        lim = min(W, PTR_LOOKBACK)
        ptr_diff_grid[:lim] = g_d[:lim]

    # Normalized h for fast dot-product similarity
    h_q = np.asarray(h_emb[t_q, 1 + rec_slot], dtype=np.float32)
    h_rec = np.asarray(h_emb[t_rec_est, 1 + rec_slot], dtype=np.float32)
    hq_n = h_q / max(1e-6, float(np.linalg.norm(h_q)))
    hr_n = h_rec / max(1e-6, float(np.linalg.norm(h_rec)))

    # --- 3. Build X_cand: (W, K, CAND_FEAT_DIM), cand_valid: (W, K), h_cand: (W, K, D) ---
    x_cand = np.zeros((W, K, CAND_FEAT_DIM), dtype=np.float32)
    cand_valid = np.zeros((W, K), dtype=bool)
    h_cand = np.zeros((W, K, D), dtype=np.float32)

    valid_ks = [k for k in range(K) if bool(other_mate[k])]

    for dt_idx in range(W):
        dt = dt_idx + 1
        t_rel = t_q - dt
        if t_rel < 0 or bool(non_broadcast[t_rel]):
            continue
        wi_rel = W - dt  # index in w_taus corresponding to t_rel

        # Effective reception frame for this release candidate: max(t_rel + 1, t_rec_est) capped at t_q
        t_rec = min(t_q, max(t_rel + 1, t_rec_est))
        if not bool(player_present[t_rec, rec_slot]):
            t_rec = t_q if bool(player_present[t_q, rec_slot]) else t_rec
        wi_rec = W - (t_q - t_rec)

        rec_px = float(player_xy[t_rec, rec_slot, 0])
        rec_py = float(player_xy[t_rec, rec_slot, 1])
        rec_sx = float(stick_xy[t_rec, rec_slot, 0])
        rec_sy = float(stick_xy[t_rec, rec_slot, 1])

        # Intervening window (wi_rel .. wi_rec)
        mid_lo = wi_rel + 1
        mid_hi = max(mid_lo, wi_rec)  # exclusive end for strict interior, or at least empty
        if mid_hi > mid_lo:
            mid_opp_own_max = float(w_opp_own_max[mid_lo:mid_hi].max())
            mid_opp_own_sum = float(w_opp_own_max[mid_lo:mid_hi].sum())
            mid_opp_ctrl_max = float(w_opp_ctrl_max[mid_lo:mid_hi].max())
            mid_opp_ctrl_sum = float(w_opp_ctrl_max[mid_lo:mid_hi].sum())
            mid_g_own_max = float(w_g_own[mid_lo:mid_hi].max())
            mid_g_ctrl_max = float(w_g_ctrl[mid_lo:mid_hi].max())
        else:
            mid_opp_own_max = mid_opp_own_sum = mid_opp_ctrl_max = mid_opp_ctrl_sum = 0.0
            mid_g_own_max = mid_g_ctrl_max = 0.0

        # Turnovers anywhere from t_rel+1 through t_q
        to_lo = min(W, wi_rel + 1)
        mid_to_max = float(w_to[to_lo : W + 1].max()) if to_lo <= W else 0.0
        mid_to_sum = float(w_to[to_lo : W + 1].sum()) if to_lo <= W else 0.0

        # 30 Hz flight slice [i30_rel .. i30_rec]
        i30_rel = int(tau_idx30[wi_rel])
        i30_rec = int(tau_idx30[wi_rec])
        has_seg30 = (L30 > 0) and (i30_rel >= 0) and (i30_rec >= i30_rel)
        if has_seg30:
            n_seg = i30_rec - i30_rel + 1
            seg_em_frac = float((cum_em[i30_rec + 1] - cum_em[i30_rel]) / max(1, n_seg))
            seg_mean_p24 = float((cum_p24[i30_rec + 1] - cum_p24[i30_rel]) / max(1, n_seg))
            seg_max_dh = float(dh30[i30_rel : i30_rec + 1].max())
            seg_spd_slice = spd30[i30_rel : i30_rec + 1]
            seg_max_spd = float(seg_spd_slice.max())
            seg_mean_spd = float(seg_spd_slice.mean())
            seg_peak_acc = float(acc30[i30_rel : i30_rec + 1].max())
            seg_path_len = float(cum_len[i30_rec] - cum_len[i30_rel])
            seg_xy_s = xy30[i30_rel]
            seg_xy_e = xy30[i30_rec]
            seg_xy_sub = xy30[i30_rel : i30_rec + 1]
            seg_vel_sub = vel30[i30_rel : i30_rec + 1]
            # Strictly interior 30 Hz frames for defender/goalie interception check
            if i30_rec - i30_rel >= 2:
                seg_min_opp_d = float(opp_dist_30[i30_rel + 1 : i30_rec].min())
                seg_min_g_d = float(goalie_dist_30[i30_rel + 1 : i30_rec].min())
            else:
                seg_min_opp_d = float(opp_dist_30[i30_rel : i30_rec + 1].min())
                seg_min_g_d = float(goalie_dist_30[i30_rel : i30_rec + 1].min())
            # End stick distance (same for all candidate passers at this dt)
            seg_end_d = math.hypot(float(seg_xy_e[0]) - rec_sx, float(seg_xy_e[1]) - rec_sy)
        else:
            seg_em_frac = seg_mean_p24 = seg_max_dh = seg_max_spd = seg_mean_spd = seg_peak_acc = 0.0
            seg_path_len = 0.0
            seg_min_opp_d = seg_min_g_d = seg_end_d = 600.0
            seg_xy_s = seg_xy_e = seg_xy_sub = seg_vel_sub = None

        flight_s = max(0.1, float(t_rec - t_rel) * 0.1)
        hold_s = max(0.0, float(t_q - t_rec) * 0.1)
        t_rel_m1 = max(0, t_rel - 1)
        t_rel_p1 = min(t_q, t_rel + 1)

        for k in valid_ks:
            if not bool(player_present[t_rel, k]):
                continue
            cand_valid[dt_idx, k] = True
            h_k = np.asarray(h_emb[t_rel, 1 + k], dtype=np.float32)
            h_cand[dt_idx, k] = h_k
            hk_n = h_k / max(1e-6, float(np.linalg.norm(h_k)))

            px_r = float(player_xy[t_rel, k, 0])
            py_r = float(player_xy[t_rel, k, 1])
            sx_r = float(stick_xy[t_rel, k, 0])
            sy_r = float(stick_xy[t_rel, k, 1])

            dx_r = rec_px - px_r
            dy_r = rec_py - py_r
            dist_r = math.hypot(dx_r, dy_r)
            abs_dy = abs(dy_r)
            in_oz = (
                (px_r <= BLUE_LINE_LEFT_IN and rec_px <= BLUE_LINE_LEFT_IN)
                or (px_r >= BLUE_LINE_RIGHT_IN and rec_px >= BLUE_LINE_RIGHT_IN)
            )
            cross_rr = in_oz and ((py_r - CENTER_Y_IN) * (rec_py - CENTER_Y_IN) < 0.0)
            is_cross = cross_rr or (abs_dy >= 180.0)

            # Passer stick-to-puck distance & 30 Hz flight-vector verification
            pas_pk_d = 600.0
            seg_start_d = 600.0
            seg_cos = 0.0
            seg_vcos = 0.0
            seg_ratio = 0.0
            seg_perp = 600.0
            if has_seg30 and seg_xy_s is not None and seg_xy_e is not None and seg_xy_sub is not None and seg_vel_sub is not None:
                lo_r = max(0, i30_rel - 3)
                hi_r = min(L30, i30_rel + 4)
                d_loc = np.hypot(xy30[lo_r:hi_r, 0] - sx_r, xy30[lo_r:hi_r, 1] - sy_r)
                pas_pk_d = float(d_loc.min())
                seg_start_d = math.hypot(float(seg_xy_s[0]) - sx_r, float(seg_xy_s[1]) - sy_r)

                vx_p = rec_sx - sx_r
                vy_p = rec_sy - sy_r
                L_p = math.hypot(vx_p, vy_p)
                ux = vx_p / max(1e-3, L_p)
                uy = vy_p / max(1e-3, L_p)

                dx_pk = float(seg_xy_e[0] - seg_xy_s[0])
                dy_pk = float(seg_xy_e[1] - seg_xy_s[1])
                chord_pk = math.hypot(dx_pk, dy_pk)
                if L_p > 12.0 and chord_pk > 12.0:
                    seg_cos = (dx_pk * ux + dy_pk * uy) / chord_pk
                seg_ratio = chord_pk / max(seg_path_len, chord_pk, 12.0)

                if L_p > 12.0:
                    # Mean velocity alignment along pass vector
                    v_sp = np.hypot(seg_vel_sub[:, 0], seg_vel_sub[:, 1])
                    fast_m = v_sp >= 60.0
                    if bool(fast_m.any()):
                        seg_vcos = float(((seg_vel_sub[fast_m, 0] * ux + seg_vel_sub[fast_m, 1] * uy) / v_sp[fast_m]).mean())
                    # Max perpendicular distance from line segment passer_stick -> shooter_stick
                    rx_s = seg_xy_sub[:, 0] - sx_r
                    ry_s = seg_xy_sub[:, 1] - sy_r
                    proj = np.clip(rx_s * ux + ry_s * uy, 0.0, L_p)
                    perp_x = rx_s - proj * ux
                    perp_y = ry_s - proj * uy
                    seg_perp = float(np.hypot(perp_x, perp_y).max())

            # Third-teammate intervening ownership check (distinguishes primary vs secondary assist)
            mid_other_mate = 0.0
            if t_rec > t_rel + 1:
                om_not_k = other_mate.copy()
                om_not_k[k] = False
                if bool(om_not_k.any()):
                    sub_om = own_probs[t_rel + 1 : t_rec, 1:][:, om_not_k]
                    if sub_om.size > 0:
                        mid_other_mate = float(sub_om.max())

            # Free-grid density at passer stick and along flight midpoint corridor
            pas_fg = (
                _fg_mass_3x3(free_grid_probs[t_rel], sx_r, sy_r)
                if free_grid_probs is not None
                else 0.0
            )
            mid_fg_corr = 0.0
            if free_grid_probs is not None and t_rec > t_rel + 1:
                n_mid = t_rec - t_rel - 1
                step_m = max(1, n_mid // 3)
                acc_fg = 0.0
                cnt_fg = 0
                for tm in range(t_rel + 1, t_rec, step_m):
                    frac = float(tm - t_rel) / float(t_rec - t_rel)
                    mx = sx_r + frac * (rec_sx - sx_r)
                    my = sy_r + frac * (rec_sy - sy_r)
                    acc_fg += _fg_mass_3x3(free_grid_probs[tm], mx, my)
                    cnt_fg += 1
                if cnt_fg > 0:
                    mid_fg_corr = acc_fg / float(cnt_fg)

            # Frozen pointer channels [0..10]
            ps_p = float(ptr_s_grid[dt_idx, k])
            pr_p = float(ptr_r_grid[dt_idx, k])
            f = x_cand[dt_idx, k]
            f[0] = ps_p
            f[1] = math.log(ps_p + 1e-4) / 9.21034
            f[2] = float(ptr_s_mass[k])
            f[3] = ptr_s_ppass
            f[4] = 1.0 if dt <= PTR_LOOKBACK else 0.0
            f[5] = pr_p
            f[6] = math.log(pr_p + 1e-4) / 9.21034
            f[7] = float(ptr_r_mass[k])
            f[8] = ptr_r_ppass
            f[9] = 1.0 if (1 <= (ptr_r_tq - t_rel) <= PTR_LOOKBACK) else 0.0
            f[10] = float(ptr_diff_grid[dt_idx, k])

            # Passer state [11..19]
            f[11] = float(own_probs[t_rel, 1 + k])
            f[12] = float(own_probs[t_rel_m1 : t_rel_p1 + 1, 1 + k].max())
            f[13] = float(cp[t_rel, 1 + k])
            f[14] = float(rel_probs[t_rel, k])
            f[15] = float(rel_probs[t_rel_m1 : t_rel_p1 + 1, k].max())
            f[16] = float(rec_probs[t_rel, k])
            f[17] = 1.0 if bool(player_is_goalie[k]) else 0.0
            f[18] = min(1.0, pas_fg)
            f[19] = min(5.0, pas_pk_d / 120.0)

            # Pairwise geometry [20..30]
            f[20] = max(-4.0, min(4.0, dx_r / 500.0))
            f[21] = max(-4.0, min(4.0, dy_r / 500.0))
            f[22] = min(4.0, dist_r / 500.0)
            f[23] = min(2.5, abs_dy / 500.0)
            f[24] = 1.0 if cross_rr else 0.0
            f[25] = 1.0 if is_cross else 0.0
            f[26] = min(1.5, flight_s / 3.5)
            f[27] = min(1.5, hold_s / 3.5)
            f[28] = float(dt) / float(W)
            f[29] = min(3.0, (dist_r / flight_s) / 1200.0)
            f[30] = 1.0 if dist_r >= 60.0 else 0.0

            # 30 Hz Traj3D flight verification [31..43]
            f[31] = min(5.0, seg_start_d / 120.0)
            f[32] = min(5.0, seg_end_d / 120.0)
            f[33] = seg_cos
            f[34] = seg_vcos
            f[35] = seg_ratio
            f[36] = min(5.0, seg_perp / 120.0)
            f[37] = min(2.5, seg_max_spd / 1200.0)
            f[38] = min(2.5, seg_mean_spd / 1200.0)
            f[39] = min(3.0, seg_peak_acc / 2400.0)
            f[40] = seg_em_frac
            f[41] = seg_mean_p24
            f[42] = min(1.5, seg_max_dh / 60.0)
            f[43] = min(5.0, seg_min_opp_d / 120.0)

            # Intervening veto + goalie + corridor + h similarity [44..55]
            f[44] = min(5.0, seg_min_g_d / 120.0)
            f[45] = mid_opp_own_max
            f[46] = min(3.0, mid_opp_own_sum / 5.0)
            f[47] = mid_opp_ctrl_max
            f[48] = min(3.0, mid_opp_ctrl_sum / 5.0)
            f[49] = mid_g_own_max
            f[50] = mid_g_ctrl_max
            f[51] = mid_to_max
            f[52] = min(3.0, mid_to_sum / 3.0)
            f[53] = mid_other_mate
            f[54] = min(1.0, mid_fg_corr)
            f[55] = 0.5 * (float(np.dot(hq_n, hk_n)) + float(np.dot(hr_n, hk_n)))

    return {
        "x_time": np.nan_to_num(x_time, nan=0.0, posinf=0.0, neginf=0.0),
        "x_cand": np.nan_to_num(x_cand, nan=0.0, posinf=0.0, neginf=0.0),
        "cand_valid": cand_valid,
        "h_q": np.nan_to_num(h_q, nan=0.0, posinf=0.0, neginf=0.0),
        "h_rec": np.nan_to_num(h_rec, nan=0.0, posinf=0.0, neginf=0.0),
        "h_cand": np.nan_to_num(h_cand, nan=0.0, posinf=0.0, neginf=0.0),
        "t_rec_est": np.asarray(t_rec_est, dtype=np.int32),
    }


class PreShotPassRefiner(nn.Module):
    """Lightweight detached shot-anchored pre-shot pass refinement head.

    Takes the strictly causal 4.8 s temporal context, multi-modal candidate
    release features (frozen pointer posteriors, 30 Hz trajectory verification,
    intervening control/turnover/goalie veto, and rink geometry), and compact
    bottlenecked entity embeddings to emit:
      - ``slot_logits``: ``(B, 1 + W * K)`` joint ``[NO_PASS]`` + release grid
      - ``pass_logit``: ``(B,)`` calibrated binary pre-shot pass logit
    """

    def __init__(self, cfg: PreShotHeadConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or PreShotHeadConfig()
        D = int(self.cfg.d_model)
        hb = int(self.cfg.h_bottleneck)
        drop = float(self.cfg.dropout)

        # 1. Temporal window encoder over (W+1) frames
        self.time_in = nn.Sequential(
            nn.Linear(self.cfg.time_feat_dim, D),
            nn.LayerNorm(D),
            nn.GELU(),
        )
        self.tconv1 = nn.Conv1d(D, D, kernel_size=3, padding=1, dilation=1)
        self.tconv2 = nn.Conv1d(D, D, kernel_size=3, padding=2, dilation=2)
        self.tconv3 = nn.Conv1d(D, D, kernel_size=3, padding=4, dilation=4)
        self.tnorm1 = nn.LayerNorm(D)
        self.tnorm2 = nn.LayerNorm(D)
        self.tnorm3 = nn.LayerNorm(D)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=D,
            nhead=self.cfg.n_heads,
            dim_feedforward=2 * D,
            dropout=drop,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.time_attn = nn.TransformerEncoder(enc_layer, num_layers=1, enable_nested_tensor=False)

        # 2. Optional compact bottleneck on detached entity h (disabled when use_h=False)
        self.use_h = bool(self.cfg.use_h)
        if self.use_h:
            h_drop = max(drop, 0.35)
            self.h_q_proj: nn.Module | None = nn.Sequential(
                nn.LayerNorm(self.cfg.h_dim),
                nn.Dropout(h_drop),
                nn.Linear(self.cfg.h_dim, hb),
                nn.LayerNorm(hb),
                nn.GELU(),
            )
            self.h_cand_proj: nn.Module | None = nn.Sequential(
                nn.LayerNorm(self.cfg.h_dim),
                nn.Dropout(h_drop),
                nn.Linear(self.cfg.h_dim, hb),
                nn.LayerNorm(hb),
                nn.GELU(),
            )
            self.h_to_d: nn.Module | None = nn.Linear(hb, D)
            q_in_dim = 2 * D + 2 * hb
        else:
            self.h_q_proj = None
            self.h_cand_proj = None
            self.h_to_d = None
            q_in_dim = 2 * D

        # Query context summary: [t_ctx_last, t_ctx_mean (, h_q_b, h_rec_b)] -> D
        self.q_fuse = nn.Sequential(
            nn.Linear(q_in_dim, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(D, D),
        )

        # 3. Candidate encoder + per-passer temporal Conv1d + global competition
        self.cand_in = nn.Sequential(
            nn.Linear(self.cfg.cand_feat_dim, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(D, D),
        )
        self.cand_dt_dw = nn.Conv1d(D, D, kernel_size=5, padding=2, groups=D)
        self.cand_dt_pw = nn.Conv1d(D, D, kernel_size=1)
        self.cand_dt_norm = nn.LayerNorm(D)

        # Cross-candidate context injection (each candidate sees max-pooled best candidate)
        self.cand_comp = nn.Sequential(
            nn.Linear(2 * D, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(D, D),
        )
        self.cand_out = nn.Linear(D, 1)

        # 4. [NO_PASS] logit + calibrated binary pass head
        self.none_head = nn.Sequential(
            nn.Linear(2 * D + 4, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(D, 1),
        )
        self.binary_head = nn.Sequential(
            nn.Linear(2 * D + 6, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(D, 1),
        )
        self.drop = nn.Dropout(drop)

    def forward(
        self,
        x_time: torch.Tensor,               # (B, W+1, C_time)
        x_cand: torch.Tensor,               # (B, W, K, C_cand)
        cand_valid: torch.Tensor,           # (B, W, K) bool
        h_q: torch.Tensor | None = None,    # (B, D_h)
        h_rec: torch.Tensor | None = None,  # (B, D_h)
        h_cand: torch.Tensor | None = None, # (B, W, K, D_h)
    ) -> dict[str, torch.Tensor]:
        B, W, K, _ = x_cand.shape
        # 1. Encode temporal context
        t = self.time_in(x_time)  # (B, W+1, D)
        for conv, norm in ((self.tconv1, self.tnorm1), (self.tconv2, self.tnorm2), (self.tconv3, self.tnorm3)):
            c = F.gelu(conv(t.transpose(1, 2))).transpose(1, 2)
            t = norm(t + self.drop(c))
        t_ctx = self.time_attn(t)  # (B, W+1, D)
        t_last = t_ctx[:, -1, :]
        t_mean = t_ctx.mean(dim=1)

        # Align temporal context with candidate dt_idx (dt_idx=0 -> tau=t_q-1 -> index W-1 in t_ctx)
        t_for_dt = torch.flip(t_ctx[:, :-1, :], dims=[1])  # (B, W, D)

        if self.use_h and self.h_q_proj is not None and self.h_cand_proj is not None and self.h_to_d is not None:
            assert h_q is not None and h_rec is not None and h_cand is not None
            hq_b = self.h_q_proj(h_q.detach())
            hr_b = self.h_q_proj(h_rec.detach())
            q_ctx = self.q_fuse(torch.cat([t_last, t_mean, hq_b, hr_b], dim=-1))
            hc_b = self.h_cand_proj(h_cand.detach())
            h_align = (hq_b[:, None, None, :] * hc_b + hr_b[:, None, None, :] * hc_b) * 0.5
            c_emb = (
                self.cand_in(x_cand)
                + t_for_dt[:, :, None, :]
                + q_ctx[:, None, None, :]
                + self.h_to_d(hc_b + h_align)
            )
        else:
            q_ctx = self.q_fuse(torch.cat([t_last, t_mean], dim=-1))
            c_emb = (
                self.cand_in(x_cand)
                + t_for_dt[:, :, None, :]
                + q_ctx[:, None, None, :]
            )
        m_f = cand_valid.unsqueeze(-1).to(c_emb.dtype)
        c_emb = c_emb * m_f

        # Per-passer temporal Conv1d across dt (integrates +/-0.2 s release peaks)
        ct = c_emb.permute(0, 2, 3, 1).reshape(B * K, -1, W)
        ct = self.cand_dt_pw(F.gelu(self.cand_dt_dw(ct)))
        ct = ct.reshape(B, K, -1, W).permute(0, 3, 1, 2)
        c_emb = self.cand_dt_norm(c_emb + self.drop(ct)) * m_f

        # Global max-pool over valid candidates so each slot competes against the best alternative
        has_any = cand_valid.reshape(B, -1).any(dim=-1)  # (B,)
        c_masked = c_emb.masked_fill(~cand_valid.unsqueeze(-1), -1e4)
        c_max = c_masked.reshape(B, W * K, -1).max(dim=1).values
        c_max = torch.where(has_any[:, None], c_max, torch.zeros_like(c_max))

        c_ref = c_emb + self.cand_comp(
            torch.cat([c_emb, c_max[:, None, None, :].expand_as(c_emb)], dim=-1)
        ) * m_f
        cand_logits_wk = self.cand_out(c_ref).squeeze(-1).masked_fill(~cand_valid, -1e4)  # (B, W, K)
        cand_flat = cand_logits_wk.reshape(B, W * K)

        # Candidate summary scalars for [NO_PASS] and binary decision
        c_lse = torch.where(has_any, torch.logsumexp(cand_flat.float(), dim=-1), torch.full((B,), -10.0, device=x_cand.device))
        c_top1 = torch.where(has_any, cand_flat.float().max(dim=-1).values, torch.full((B,), -10.0, device=x_cand.device))
        # Per-passer max to measure runner-up gap
        passer_max = cand_logits_wk.float().max(dim=1).values  # (B, K)
        top2_p = torch.topk(passer_max, k=min(2, K), dim=-1).values
        p_gap = (top2_p[:, 0] - top2_p[:, 1]).clamp(-10.0, 10.0) if top2_p.shape[1] >= 2 else torch.zeros_like(c_top1)

        # Frozen pointer p_pass summary from x_cand (max over valid slots)
        valid_f = cand_valid.float()
        ptr_s_p = (x_cand[..., 3] * valid_f).reshape(B, -1).max(dim=-1).values
        ptr_r_p = (x_cand[..., 8] * valid_f).reshape(B, -1).max(dim=-1).values

        # Attention-pooled best candidate representation
        cand_w = torch.softmax(cand_flat.float(), dim=-1).to(c_ref.dtype)
        cand_w = torch.where(has_any[:, None], cand_w, torch.zeros_like(cand_w))
        c_att = (c_ref.reshape(B, W * K, -1) * cand_w.unsqueeze(-1)).sum(dim=1)  # (B, D)

        none_in = torch.cat(
            [
                q_ctx,
                c_att,
                torch.stack([c_lse / 5.0, c_top1 / 5.0, ptr_s_p, ptr_r_p], dim=-1).to(q_ctx.dtype),
            ],
            dim=-1,
        )
        none_logit = self.none_head(none_in)  # (B, 1)
        slot_logits = torch.cat([none_logit, cand_flat], dim=1)  # (B, 1 + W*K)

        slot_margin = (c_lse - none_logit.squeeze(-1).float()).clamp(-15.0, 15.0)
        bin_in = torch.cat(
            [
                q_ctx,
                c_att,
                torch.stack(
                    [
                        slot_margin / 5.0,
                        c_lse / 5.0,
                        c_top1 / 5.0,
                        p_gap / 5.0,
                        ptr_s_p,
                        ptr_r_p,
                    ],
                    dim=-1,
                ).to(q_ctx.dtype),
            ],
            dim=-1,
        )
        pass_logit = self.binary_head(bin_in).squeeze(-1)  # (B,)
        return {
            "slot_logits": slot_logits,
            "pass_logit": pass_logit,
        }


def load_pre_shot_heads(
    checkpoints: Sequence[Path],
    device: str | torch.device = "cpu",
) -> list[PreShotPassRefiner]:
    """Load an ensemble of PreShotPassRefiner checkpoints (casts fp16 weights to fp32)."""
    from deephockeyvision.model_io import load_checkpoint

    dev = torch.device(device) if isinstance(device, str) else device
    heads: list[PreShotPassRefiner] = []
    for p in checkpoints:
        p = Path(p)
        if not p.is_file():
            continue
        raw = load_checkpoint(p, map_location=dev)
        cfg = PreShotHeadConfig(**raw["config"])
        m = PreShotPassRefiner(cfg).to(dev)
        sd = {k: (v.float() if v.dtype == torch.float16 else v) for k, v in raw["state_dict"].items()}
        m.load_state_dict(sd, strict=True)
        m.eval()
        heads.append(m)
    return heads


def pack_pre_shot_checkpoint(
    src_state_dict: dict[str, torch.Tensor],
    cfg: PreShotHeadConfig,
    dst_path: Path,
    *,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Pack a PreShotPassRefiner checkpoint in compact fp16 format."""
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    packed_sd = {
        k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        for k, v in src_state_dict.items()
    }
    payload: dict[str, Any] = {
        "config": cfg.to_dict(),
        "state_dict": packed_sd,
    }
    if meta:
        payload["meta"] = meta
    torch.save(payload, dst_path)
    return dst_path


@torch.no_grad()
def infer_pre_shot_heads(
    heads: Sequence[PreShotPassRefiner],
    q_feats: dict[str, np.ndarray],
    device: torch.device,
    *,
    t_q: int,
    player_ids: Sequence[str] | None = None,
    ptr_shot_probs: np.ndarray | None = None,
    ptr_weight: float | None = None,
    pass_thresh: float | None = None,
    binary_blend: float | None = None,
) -> dict[str, Any]:
    """Run an ensemble of PreShotPassRefiner heads on extracted query features.

    Optionally blends the refined posterior with the frozen shot-anchored
    PassPointerHead posterior (``ptr_weight``) and marginalizes candidate
    probability mass across release frames and duplicate tracklet slots sharing
    the same canonical ``player_id`` before picking the MAP passer and release.
    """
    if not heads:
        return {"pass_prob": 0.0, "has_pass": False}
    cand_valid = q_feats["cand_valid"]
    W, K = int(cand_valid.shape[0]), int(cand_valid.shape[1])
    if not bool(cand_valid.any()):
        return {"pass_prob": 0.0, "has_pass": False}

    xt = torch.from_numpy(q_feats["x_time"]).unsqueeze(0).to(device)
    xc = torch.from_numpy(q_feats["x_cand"]).unsqueeze(0).to(device)
    cv = torch.from_numpy(cand_valid).unsqueeze(0).to(device)
    need_h = any(hd.use_h for hd in heads)
    hq = torch.from_numpy(q_feats["h_q"]).unsqueeze(0).to(device) if need_h else None
    hr = torch.from_numpy(q_feats["h_rec"]).unsqueeze(0).to(device) if need_h else None
    hc = torch.from_numpy(q_feats["h_cand"]).unsqueeze(0).to(device) if need_h else None

    slot_p_sum = None
    bin_p_sum = 0.0
    for hd in heads:
        out = hd(xt, xc, cv, hq, hr, hc)
        sp = torch.softmax(out["slot_logits"][0].float(), dim=-1).cpu().numpy()
        bp = float(torch.sigmoid(out["pass_logit"][0].float()).item())
        slot_p_sum = sp if slot_p_sum is None else (slot_p_sum + sp)
        bin_p_sum += bp

    n = float(len(heads))
    assert slot_p_sum is not None
    slot_probs = slot_p_sum / n
    slot_pass_prob = float(1.0 - float(slot_probs[0]))
    bin_pass_prob = float(bin_p_sum / n)

    cfg0 = heads[0].cfg
    blend = float(cfg0.binary_blend if binary_blend is None else binary_blend)
    p_ref = (1.0 - blend) * slot_pass_prob + blend * bin_pass_prob
    thresh = float(cfg0.pass_thresh if pass_thresh is None else pass_thresh)
    pw = float(cfg0.ptr_weight if ptr_weight is None else ptr_weight)

    grid = slot_probs[1:].reshape(W, K).copy()
    if pw > 0.0 and ptr_shot_probs is not None and len(ptr_shot_probs) >= 1 + PTR_LOOKBACK * K:
        pp = np.asarray(ptr_shot_probs, dtype=np.float32)
        p_ptr = float(1.0 - float(pp[0]))
        pass_prob = (1.0 - pw) * p_ref + pw * p_ptr
        g_ptr = np.zeros((W, K), dtype=np.float32)
        lim = min(W, PTR_LOOKBACK)
        g_ptr[:lim] = pp[1 : 1 + PTR_LOOKBACK * K].reshape(PTR_LOOKBACK, K)[:lim]
        grid = (1.0 - pw) * grid + pw * g_ptr
    else:
        pass_prob = p_ref
    # Pool probability mass across duplicate slots sharing the same identified player_id
    if player_ids is not None and len(player_ids) >= K:
        by_key: dict[str, list[int]] = {}
        for k in range(K):
            if bool(cand_valid[:, k].any()):
                pid = str(player_ids[k]) if player_ids[k] else f"slot:{k}"
                by_key.setdefault(pid, []).append(k)
        if not by_key:
            return {"pass_prob": 0.0, "has_pass": False}
        best_key = max(by_key, key=lambda ky: float(grid[:, by_key[ky]].sum()))
        cand_ks = by_key[best_key]
        best_val = -1.0
        best_dt_idx = 0
        best_k = cand_ks[0]
        for k in cand_ks:
            col = grid[:, k]
            di = int(np.argmax(col))
            v = float(col[di])
            if v > best_val:
                best_val = v
                best_dt_idx = di
                best_k = k
    else:
        passer_mass = grid.sum(axis=0)
        best_k = int(np.argmax(passer_mass))
        best_dt_idx = int(np.argmax(grid[:, best_k]))
        best_val = float(grid[best_dt_idx, best_k])

    t_rel = int(t_q) - (best_dt_idx + 1)
    if t_rel < 0:
        return {"pass_prob": 0.0, "has_pass": False}

    return {
        "pass_prob": float(pass_prob),
        "slot_pass_prob": float(slot_pass_prob),
        "binary_pass_prob": float(bin_pass_prob),
        "has_pass": bool(pass_prob >= thresh),
        "passer_slot": int(best_k),
        "t_release_i": int(t_rel),
        "t_query_i": int(q_feats["t_rec_est"]),
        "pointer_peak_prob": float(best_val),
    }
