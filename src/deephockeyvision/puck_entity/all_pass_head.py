"""Detached 30 Hz physics and control all-play pass refiner (AllPassRefiner).

Replaces raw 10 Hz pointer-head thresholding with a two-stage all-play pass
pipeline sitting on top of frozen EntityPuck representations, detached
ControlTurnoverHead probabilities, and continuous 30 Hz PuckTrajNet3D
trajectories:

1. **Higher-recall candidate reception proposal** (``propose_all_pass_candidates``):
   pools canonical ``player_id`` ownership stints, detached control stints, and
   local reception peaks (capturing quick one-touch and low-ownership
   receptions) while excluding non-broadcast frames, goalies, and non-player
   tracks.
2. **Detached ``AllPassRefiner``** (296,547 params, ~0.61 MB fp16/seed
   at ``d_model=96``):
   fuses multi-anchor frozen pass-pointer posteriors (anchor-frame + best-onset
   queries over ``[-3.6 s .. 0]`` with duplicate ``player_id`` marginalization,
   passer concentration/margin, and anchor-vs-onset agreement), continuous 30 Hz
   flight-path kinematics (start/end stick proximity, chord/velocity alignment,
   first/second-half deflection-kink cosine, straight-line coherence, path
   straightness, displacement ratio, perpendicular deviation, speed/acceleration,
   visibility, airborne height, defender/goalie proximity fractions), passer
   release-drop / receiver pickup-gain alignment, and detached control/turnover
   mass over a symmetric ``[-3.6 s .. +0.6 s]`` window around each candidate
   reception.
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

from deephockeyvision.puck_entity.all_passes import CROSS_ICE_DY_IN, nms_passes
from deephockeyvision.puck_entity.features import (
    BLUE_LINE_LEFT_IN,
    BLUE_LINE_RIGHT_IN,
    CENTER_Y_IN,
    MAX_PLAYERS,
    RINK_L,
    RINK_W,
)
from deephockeyvision.puck_entity.model import (
    EntityPuckTransformer,
    FREE_GRID_CELL_IN,
    FREE_GRID_H,
    FREE_GRID_W,
    PTR_LOOKBACK,
)

ALL_PASS_LOOKBACK = PTR_LOOKBACK  # 36 frames (3.6 s at 10 Hz)
ALL_PASS_POST_FRAMES = 6          # 6 frames (+0.6 s post-reception stabilization)
ALL_PASS_TIME_FEAT_DIM = 42
ALL_PASS_CAND_FEAT_DIM = 74
ALL_PASS_PTR_CHAN_SLICE = slice(0, 9)  # legacy prefix pointer channels in x_cand
ALL_PASS_PTR_CHAN_INDICES = (0, 1, 2, 3, 4, 5, 6, 7, 8, 71, 72, 73)  # all frozen pointer channels
ALL_PASS_PHYS_SKIP_INDICES = (9, 10, 11, 33, 36, 37, 38, 40, 44, 52, 54, 56, 57, 62)


@dataclass(frozen=True)
class AllPassProposalConfig:
    """Hyperparameters for Stage-1 high-recall candidate reception proposals."""

    own_thresh: float = 0.35
    own_free_ratio: float = 0.95
    bridge_gap: int = 2
    use_ctrl_stints: bool = True
    ctrl_thresh: float = 0.40
    use_rec_peaks: bool = True
    rec_peak_thresh: float = 0.35
    rec_peak_min_own: float = 0.10
    rec_peak_radius: int = 2
    prop_merge_sep: int = 2
    onset_lo: int = 1
    onset_hi: int = 2
    skip_goalie_recv: bool = True
    max_proposals_per_window: int = 40

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AllPassHeadConfig:
    """Architecture and decoding configuration for AllPassRefiner."""

    time_feat_dim: int = ALL_PASS_TIME_FEAT_DIM
    cand_feat_dim: int = ALL_PASS_CAND_FEAT_DIM
    d_model: int = 96
    n_heads: int = 4
    dropout: float = 0.35
    lookback: int = ALL_PASS_LOOKBACK
    post_frames: int = ALL_PASS_POST_FRAMES
    use_ptr_input: bool = True
    use_phys_skip: bool = True
    ptr_weight: float = 0.15
    pass_thresh: float = 0.25
    pass_thresh_rec_only: float | None = 0.45
    binary_blend: float = 0.65
    min_flight_s: float = 0.05
    max_flight_s: float = 3.50
    min_dist_in: float = 60.0
    max_speed_in_s: float = 1800.0
    nms_tol_s: float = 0.60
    nms_same_recv_s: float = 0.50

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_ALL_PASS_PROP_CFG = AllPassProposalConfig()
DEFAULT_ALL_PASS_HEAD_CFG = AllPassHeadConfig()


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


def propose_all_pass_candidates(
    own_probs: np.ndarray,
    rec_probs: np.ndarray,
    player_present: np.ndarray,
    player_team: np.ndarray,
    player_is_goalie: np.ndarray,
    non_broadcast: np.ndarray,
    player_ids: Sequence[str],
    k_act: int,
    *,
    ctrl_probs: np.ndarray | None = None,
    cfg: AllPassProposalConfig = DEFAULT_ALL_PASS_PROP_CFG,
) -> list[tuple[int, int, int]]:
    """Propose high-recall ``(t_prop, rec_slot, src_bits)`` candidate receptions.

    ``src_bits`` is a bitmask of triggering sources:
      - bit 0 (1): pooled ownership stint start
      - bit 1 (2): pooled detached control stint start
      - bit 2 (4): local maximum of pooled reception probability
    """
    T = int(own_probs.shape[0])
    if T < 2 or k_act <= 0:
        return []

    by_key_slots: dict[str, list[int]] = {}
    valid_skater_slot = np.zeros((k_act,), dtype=bool)
    for k in range(k_act):
        if int(player_team[k]) not in (0, 1):
            continue
        if cfg.skip_goalie_recv and bool(player_is_goalie[k]):
            continue
        valid_skater_slot[k] = True
        by_key_slots.setdefault(_canonical_key(player_ids[k], k), []).append(k)

    if not by_key_slots:
        return []

    keys = list(by_key_slots.keys())
    n_keys = len(keys)
    own_pool = np.zeros((T, n_keys), dtype=np.float32)
    rec_pool = np.zeros((T, n_keys), dtype=np.float32)
    best_slot = np.full((T, n_keys), -1, dtype=np.int32)
    pres_any = np.zeros((T, n_keys), dtype=bool)
    ctrl_pool = np.zeros((T, n_keys), dtype=np.float32) if ctrl_probs is not None else None

    for ki, key in enumerate(keys):
        ks = by_key_slots[key]
        if len(ks) == 1:
            k0 = ks[0]
            m = player_present[:, k0] & (~non_broadcast)
            pres_any[:, ki] = m
            own_pool[:, ki] = np.where(m, own_probs[:, 1 + k0], 0.0)
            rec_pool[:, ki] = np.where(m, rec_probs[:, k0], 0.0)
            best_slot[:, ki] = np.where(m, k0, -1)
            if ctrl_pool is not None and ctrl_probs is not None:
                ctrl_pool[:, ki] = np.where(m, ctrl_probs[:, 1 + k0], 0.0)
        else:
            ks_arr = np.asarray(ks, dtype=np.int32)
            m_mat = player_present[:, ks_arr] & (~non_broadcast)[:, None]
            pres_any[:, ki] = m_mat.any(axis=1)
            o_mat = np.where(m_mat, own_probs[:, 1 + ks_arr], 0.0)
            r_mat = np.where(m_mat, rec_probs[:, ks_arr], 0.0)
            own_pool[:, ki] = o_mat.sum(axis=1)
            rec_pool[:, ki] = r_mat.max(axis=1)
            pick = np.argmax(np.where(m_mat, o_mat + 0.25 * r_mat, -1.0), axis=1)
            best_slot[:, ki] = np.where(pres_any[:, ki], ks_arr[pick], -1)
            if ctrl_pool is not None and ctrl_probs is not None:
                c_mat = np.where(m_mat, ctrl_probs[:, 1 + ks_arr], 0.0)
                ctrl_pool[:, ki] = c_mat.sum(axis=1)

    raw_props: list[tuple[int, int, int, float, int]] = []  # (t, slot, ki, prio, bit)

    # Source 1: pooled ownership stint starts
    top_ki = np.argmax(own_pool, axis=1)
    top_p = own_pool[np.arange(T), top_ki]
    p_free = own_probs[:, 0]
    last_ki = -1
    last_t = -99
    for t in range(T):
        if bool(non_broadcast[t]):
            continue
        ki = int(top_ki[t])
        pv = float(top_p[t])
        if pv < cfg.own_thresh or pv <= cfg.own_free_ratio * float(p_free[t]):
            continue
        if ki == last_ki and (t - last_t) <= cfg.bridge_gap:
            last_t = t
        else:
            slot = int(best_slot[t, ki])
            if t >= 1 and slot >= 0:
                raw_props.append((t, slot, ki, 3.0 + pv, 1))
            last_ki = ki
            last_t = t

    # Source 2: pooled detached control stint starts
    if cfg.use_ctrl_stints and ctrl_pool is not None and ctrl_probs is not None:
        c_top_ki = np.argmax(ctrl_pool, axis=1)
        c_top_p = ctrl_pool[np.arange(T), c_top_ki]
        c_free = ctrl_probs[:, 0]
        last_ki = -1
        last_t = -99
        for t in range(T):
            if bool(non_broadcast[t]):
                continue
            ki = int(c_top_ki[t])
            cv = float(c_top_p[t])
            if cv < cfg.ctrl_thresh or cv <= float(c_free[t]):
                continue
            if ki == last_ki and (t - last_t) <= cfg.bridge_gap:
                last_t = t
            else:
                slot = int(best_slot[t, ki])
                if t >= 1 and slot >= 0:
                    raw_props.append((t, slot, ki, 2.0 + cv, 2))
                last_ki = ki
                last_t = t

    # Source 3: local peaks of pooled reception probability
    if cfg.use_rec_peaks:
        rad = int(cfg.rec_peak_radius)
        for ki in range(n_keys):
            rk = rec_pool[:, ki]
            if float(rk.max()) < cfg.rec_peak_thresh:
                continue
            ok = own_pool[:, ki]
            for t in range(1, T):
                if not bool(pres_any[t, ki]):
                    continue
                val = float(rk[t])
                if val < cfg.rec_peak_thresh:
                    continue
                lo = max(0, t - rad)
                hi = min(T, t + rad + 1)
                if val < float(rk[lo:hi].max()) - 1e-6:
                    continue
                if t > lo and float(rk[t - 1]) >= val - 1e-6:
                    continue
                own_max = float(ok[max(0, t - 1) : min(T, t + 4)].max())
                if own_max < cfg.rec_peak_min_own:
                    continue
                slot = int(best_slot[t, ki])
                if slot >= 0:
                    raw_props.append((t, slot, ki, val, 4))

    if not raw_props:
        return []

    raw_props.sort(key=lambda x: (-x[3], x[0]))
    kept: list[list[Any]] = []  # [t, slot, ki, prio, bits]
    for t, slot, ki, prio, bit in raw_props:
        merged = False
        for item in kept:
            if item[2] == ki and abs(item[0] - t) <= cfg.prop_merge_sep:
                item[4] |= bit
                merged = True
                break
        if not merged:
            kept.append([t, slot, ki, prio, bit])

    if cfg.max_proposals_per_window > 0 and len(kept) > cfg.max_proposals_per_window:
        kept.sort(key=lambda x: (-x[3], x[0]))
        kept = kept[: cfg.max_proposals_per_window]

    kept.sort(key=lambda x: (x[0], x[1]))
    return [(int(it[0]), int(it[1]), int(it[4])) for it in kept]


def build_allpass_tile_cache(
    *,
    player_xy: np.ndarray,                 # (T, K, 2)
    player_present: np.ndarray,            # (T, K) bool
    player_team: np.ndarray,               # (K,) int in {-1, 0, 1}
    player_is_goalie: np.ndarray,          # (K,) bool
    non_broadcast: np.ndarray,             # (T,) bool
    video_times: np.ndarray,               # (T,) float32
    own_probs: np.ndarray,                 # (T, K+1) float32
    rel_probs: np.ndarray,                 # (T, K) float32
    rec_probs: np.ndarray,                 # (T, K) float32
    stick_off: np.ndarray,                 # (T, K, 2) float32
    player_ids: Sequence[str],
    k_act: int,
    free_grid_probs: np.ndarray | None = None,   # (T, 34, 80) float32
    ctrl_probs: np.ndarray | None = None,        # (T, K+1) float32
    to_probs: np.ndarray | None = None,          # (T,) float32
    traj3d_30hz: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None = None,
    puck_xy_10hz: np.ndarray | None = None,
    puck_state_10hz: np.ndarray | None = None,
) -> dict[str, Any]:
    """Precompute vectorized per-tile kinematics, 30 Hz tracks, and team masks once."""
    T, K = int(player_xy.shape[0]), int(player_xy.shape[1])
    k_act = min(int(k_act), K)
    cp = np.asarray(ctrl_probs, dtype=np.float32) if ctrl_probs is not None else np.asarray(own_probs, dtype=np.float32)
    tp = np.asarray(to_probs, dtype=np.float32) if to_probs is not None else np.zeros((T,), dtype=np.float32)
    op = np.asarray(own_probs, dtype=np.float32)
    rp = np.asarray(rel_probs, dtype=np.float32)
    rcp = np.asarray(rec_probs, dtype=np.float32)
    pxy = np.asarray(player_xy, dtype=np.float32)
    pres = np.asarray(player_present, dtype=bool)
    team = np.asarray(player_team, dtype=np.int64)
    is_g = np.asarray(player_is_goalie, dtype=bool)
    nb = np.asarray(non_broadcast, dtype=bool)
    vt = np.asarray(video_times, dtype=np.float32)
    pids = [str(player_ids[k]) if k < len(player_ids) and player_ids[k] else "" for k in range(K)]

    # Stick coordinates (clamped inside rink)
    stick_xy = np.empty((T, K, 2), dtype=np.float32)
    stick_xy[..., 0] = np.clip(pxy[..., 0] + np.clip(stick_off[..., 0], -72.0, 72.0), 0.0, RINK_L)
    stick_xy[..., 1] = np.clip(pxy[..., 1] + np.clip(stick_off[..., 1], -72.0, 72.0), 0.0, RINK_W)

    # Free-grid peak + vectorized 3x3 stick mass sampled only at player stick cells
    if free_grid_probs is not None:
        fg = np.asarray(free_grid_probs, dtype=np.float32)
        fg_pk_xy, fg_pk_p = _fg_peak_xy_and_prob(fg)
        gx = np.clip((stick_xy[..., 0] / FREE_GRID_CELL_IN).astype(np.int32), 0, FREE_GRID_W - 1)
        gy = np.clip((stick_xy[..., 1] / FREE_GRID_CELL_IN).astype(np.int32), 0, FREE_GRID_H - 1)
        t_idx = np.arange(T, dtype=np.int32)[:, None]
        s3 = np.zeros((T, K), dtype=np.float32)
        for dy_o in (-1, 0, 1):
            yy = gy + dy_o
            ym = (yy >= 0) & (yy < FREE_GRID_H)
            yy_c = np.clip(yy, 0, FREE_GRID_H - 1)
            for dx_o in (-1, 0, 1):
                xx = gx + dx_o
                xm = ym & (xx >= 0) & (xx < FREE_GRID_W)
                xx_c = np.clip(xx, 0, FREE_GRID_W - 1)
                s3 += np.where(xm, fg[t_idx, yy_c, xx_c], 0.0)
        fg_stick_mass = np.where(pres, s3, 0.0).astype(np.float32)
    else:
        fg_pk_xy = np.full((T, 2), np.array([RINK_L * 0.5, RINK_W * 0.5], dtype=np.float32), dtype=np.float32)
        fg_pk_p = np.zeros((T,), dtype=np.float32)
        fg_stick_mass = np.zeros((T, K), dtype=np.float32)

    # Slice 30 Hz trajectory tightly to tile bounds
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
        j0 = int(np.searchsorted(t30_all, float(vt[0]) - 0.15, side="left"))
        j1 = int(np.searchsorted(t30_all, float(vt[-1]) + 0.15, side="right"))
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
    cum_len = np.zeros((L30,), dtype=np.float32)
    cum_em = np.zeros((L30 + 1,), dtype=np.float32)
    cum_p24 = np.zeros((L30 + 1,), dtype=np.float32)
    cum_spd = np.zeros((L30 + 1,), dtype=np.float32)
    cum_vux = np.zeros((L30 + 1,), dtype=np.float32)
    cum_vuy = np.zeros((L30 + 1,), dtype=np.float32)
    cum_fast = np.zeros((L30 + 1,), dtype=np.float32)
    cum_x = np.zeros((L30 + 1,), dtype=np.float64)
    cum_y = np.zeros((L30 + 1,), dtype=np.float64)
    cum_x2 = np.zeros((L30 + 1,), dtype=np.float64)
    cum_y2 = np.zeros((L30 + 1,), dtype=np.float64)
    cum_xy = np.zeros((L30 + 1,), dtype=np.float64)
    if L30 >= 2:
        dt_f = np.maximum(t30[1:] - t30[:-1], 0.015)
        dxy_f = xy30[1:] - xy30[:-1]
        cum_len[1:] = np.cumsum(np.hypot(dxy_f[:, 0], dxy_f[:, 1]))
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
        cum_spd[1:] = np.cumsum(spd30)
        fast_m = spd30 >= 60.0
        safe_s = np.where(fast_m, spd30, 1.0)
        cum_vux[1:] = np.cumsum(np.where(fast_m, vel30[:, 0] / safe_s, 0.0).astype(np.float32))
        cum_vuy[1:] = np.cumsum(np.where(fast_m, vel30[:, 1] / safe_s, 0.0).astype(np.float32))
        cum_fast[1:] = np.cumsum(fast_m.astype(np.float32))
        x64 = xy30[:, 0].astype(np.float64)
        y64 = xy30[:, 1].astype(np.float64)
        cum_x[1:] = np.cumsum(x64)
        cum_y[1:] = np.cumsum(y64)
        cum_x2[1:] = np.cumsum(x64 * x64)
        cum_y2[1:] = np.cumsum(y64 * y64)
        cum_xy[1:] = np.cumsum(x64 * y64)

    # Map each 10 Hz frame -> nearest 30 Hz frame index (vectorized)
    tau_idx30 = np.full((T,), -1, dtype=np.int32)
    if L30 > 0 and T > 0:
        pos = np.searchsorted(t30, vt)
        pos_l = np.clip(pos - 1, 0, L30 - 1)
        pos_r = np.clip(pos, 0, L30 - 1)
        dl = np.abs(t30[pos_l] - vt)
        dr = np.abs(t30[pos_r] - vt)
        best = np.where(dr < dl, pos_r, pos_l)
        dmin = np.minimum(dl, dr)
        tau_idx30 = np.where(dmin <= 0.12, best, -1).astype(np.int32)

    # Vectorized 30 Hz puck min-distance to skaters and goalies of each team (0 and 1)
    skater_dist_30 = np.full((2, L30), 600.0, dtype=np.float32)
    goalie_dist_30 = np.full((2, L30), 600.0, dtype=np.float32)
    cum_sk_close_30 = np.zeros((2, L30 + 1), dtype=np.float32)
    cum_any_gl_close_30 = np.zeros((L30 + 1,), dtype=np.float32)
    if L30 > 0 and T > 0:
        pos10 = np.searchsorted(vt, t30)
        p10_l = np.clip(pos10 - 1, 0, T - 1)
        p10_r = np.clip(pos10, 0, T - 1)
        near10 = np.where(np.abs(vt[p10_r] - t30) < np.abs(vt[p10_l] - t30), p10_r, p10_l)
        pres30 = pres[near10]  # (L30, K)
        st30 = stick_xy[near10]  # (L30, K, 2)
        pxy30_p = pxy[near10]    # (L30, K, 2)
        d_stick = np.hypot(st30[..., 0] - xy30[:, None, 0], st30[..., 1] - xy30[:, None, 1])
        d_body = np.hypot(pxy30_p[..., 0] - xy30[:, None, 0], pxy30_p[..., 1] - xy30[:, None, 1])
        for tm_i in (0, 1):
            sk_m = (team == tm_i) & (~is_g)
            if bool(sk_m.any()):
                dm = np.where(pres30[:, sk_m], d_stick[:, sk_m], 600.0)
                skater_dist_30[tm_i] = dm.min(axis=1)
                cum_sk_close_30[tm_i, 1:] = np.cumsum((skater_dist_30[tm_i] < 48.0).astype(np.float32))
            gl_m = (team == tm_i) & is_g
            if bool(gl_m.any()):
                dg = np.where(pres30[:, gl_m], d_body[:, gl_m], 600.0)
                goalie_dist_30[tm_i] = dg.min(axis=1)
        any_gl_d = np.minimum(goalie_dist_30[0], goalie_dist_30[1])
        cum_any_gl_close_30[1:] = np.cumsum((any_gl_d < 48.0).astype(np.float32))

    # Vectorized 10 Hz per-player min 30 Hz stick-to-puck distance within +/- 1 30 Hz frame
    player_pk_d10 = np.full((T, K), 600.0, dtype=np.float32)
    if L30 > 0 and T > 0:
        valid_t = tau_idx30 >= 0
        if bool(valid_t.any()):
            vt_ids = np.where(valid_t)[0]
            c30 = tau_idx30[vt_ids]
            for off in (-1, 0, 1):
                i30_o = np.clip(c30 + off, 0, L30 - 1)
                d_o = np.hypot(
                    stick_xy[vt_ids, :, 0] - xy30[i30_o, None, 0],
                    stick_xy[vt_ids, :, 1] - xy30[i30_o, None, 1],
                )
                player_pk_d10[vt_ids] = np.minimum(player_pk_d10[vt_ids], d_o)

    # Vectorized 10 Hz player speeds (T, K)
    player_spd = np.zeros((T, K), dtype=np.float32)
    if T >= 2:
        t_a = np.maximum(0, np.arange(T) - 1)
        t_b = np.minimum(T - 1, np.arange(T) + 1)
        dt_p = np.maximum(0.05, vt[t_b] - vt[t_a])[:, None]
        ok_p = pres[t_a] & pres[t_b] & (t_b > t_a)[:, None]
        dxy_p = pxy[t_b] - pxy[t_a]
        player_spd = np.where(ok_p, np.hypot(dxy_p[..., 0], dxy_p[..., 1]) / dt_p, 0.0).astype(np.float32)

    # Canonical player-ID slot grouping & pooled ownership/control/release arrays (T, K)
    by_key_slots: dict[str, list[int]] = {}
    for k in range(k_act):
        if int(team[k]) in (0, 1):
            by_key_slots.setdefault(_canonical_key(pids[k], k), []).append(k)

    own_pooled_slot = np.zeros((T, K), dtype=np.float32)
    ctrl_pooled_slot = np.zeros((T, K), dtype=np.float32)
    rel_pooled_slot = np.zeros((T, K), dtype=np.float32)
    rec_pooled_slot = np.zeros((T, K), dtype=np.float32)
    for ks in by_key_slots.values():
        ks_arr = np.asarray(ks, dtype=np.int32)
        m_k = pres[:, ks_arr]
        o_sum = np.where(m_k, op[:, 1 + ks_arr], 0.0).sum(axis=1)
        c_sum = np.where(m_k, cp[:, 1 + ks_arr], 0.0).sum(axis=1)
        rl_max = np.where(m_k, rp[:, ks_arr], 0.0).max(axis=1)
        rc_max = np.where(m_k, rcp[:, ks_arr], 0.0).max(axis=1)
        for k in ks:
            own_pooled_slot[:, k] = o_sum
            ctrl_pooled_slot[:, k] = c_sum
            rel_pooled_slot[:, k] = rl_max
            rec_pooled_slot[:, k] = rc_max

    # Rolling +/-1 frame max of own_pooled_slot and rel_pooled_slot (for passer state)
    own_pad = np.pad(own_pooled_slot, ((1, 1), (0, 0)), mode="edge")
    own_max3 = np.maximum(own_pad[:-2], np.maximum(own_pad[1:-1], own_pad[2:]))
    rel_pad = np.pad(rel_pooled_slot, ((1, 1), (0, 0)), mode="edge")
    rel_max3 = np.maximum(rel_pad[:-2], np.maximum(rel_pad[1:-1], rel_pad[2:]))

    # Per-team (2, T) summary arrays for skaters and goalies
    team_sk_own_sum = np.zeros((2, T), dtype=np.float32)
    team_sk_own_max = np.zeros((2, T), dtype=np.float32)
    team_sk_ctrl_max = np.zeros((2, T), dtype=np.float32)
    team_g_own = np.zeros((2, T), dtype=np.float32)
    team_g_ctrl = np.zeros((2, T), dtype=np.float32)
    for tm_i in (0, 1):
        sk_m = (team == tm_i) & (~is_g)
        if bool(sk_m.any()):
            o_sk = np.where(pres[:, sk_m], op[:, 1:][:, sk_m], 0.0)
            c_sk = np.where(pres[:, sk_m], cp[:, 1:][:, sk_m], 0.0)
            team_sk_own_sum[tm_i] = o_sk.sum(axis=1)
            team_sk_own_max[tm_i] = o_sk.max(axis=1)
            team_sk_ctrl_max[tm_i] = c_sk.max(axis=1)
        gl_m = (team == tm_i) & is_g
        if bool(gl_m.any()):
            o_gl = np.where(pres[:, gl_m], op[:, 1:][:, gl_m], 0.0)
            c_gl = np.where(pres[:, gl_m], cp[:, 1:][:, gl_m], 0.0)
            team_g_own[tm_i] = o_gl.max(axis=1)
            team_g_ctrl[tm_i] = c_gl.max(axis=1)

    return {
        "T": T,
        "K": K,
        "K_act": k_act,
        "player_xy": pxy,
        "stick_xy": stick_xy,
        "player_present": pres,
        "player_team": team,
        "player_is_goalie": is_g,
        "non_broadcast": nb,
        "video_times": vt,
        "player_ids": pids,
        "by_key_slots": by_key_slots,
        "own_probs": op,
        "ctrl_probs": cp,
        "to_probs": tp,
        "rel_probs": rp,
        "rec_probs": rcp,
        "own_pooled_slot": own_pooled_slot,
        "ctrl_pooled_slot": ctrl_pooled_slot,
        "rel_pooled_slot": rel_pooled_slot,
        "rec_pooled_slot": rec_pooled_slot,
        "own_max3": own_max3,
        "rel_max3": rel_max3,
        "fg_pk_xy": fg_pk_xy,
        "fg_pk_p": fg_pk_p,
        "fg_stick_mass": fg_stick_mass,
        "t30": t30,
        "em30": em30,
        "xy30": xy30,
        "p24_30": p24_30,
        "dh30": dh30,
        "vel30": vel30,
        "spd30": spd30,
        "acc30": acc30,
        "cum_len": cum_len,
        "cum_em": cum_em,
        "cum_p24": cum_p24,
        "cum_spd": cum_spd,
        "cum_vux": cum_vux,
        "cum_vuy": cum_vuy,
        "cum_fast": cum_fast,
        "cum_x": cum_x,
        "cum_y": cum_y,
        "cum_x2": cum_x2,
        "cum_y2": cum_y2,
        "cum_xy": cum_xy,
        "tau_idx30": tau_idx30,
        "skater_dist_30": skater_dist_30,
        "goalie_dist_30": goalie_dist_30,
        "cum_sk_close_30": cum_sk_close_30,
        "cum_any_gl_close_30": cum_any_gl_close_30,
        "player_pk_d10": player_pk_d10,
        "player_spd": player_spd,
        "team_sk_own_sum": team_sk_own_sum,
        "team_sk_own_max": team_sk_own_max,
        "team_sk_ctrl_max": team_sk_ctrl_max,
        "team_g_own": team_g_own,
        "team_g_ctrl": team_g_ctrl,
    }


def extract_allpass_proposal_features(
    cache: dict[str, Any],
    *,
    t_prop: int,
    rec_slot: int,
    src_bits: int = 1,
    ptr_anchor_probs: np.ndarray | None = None,  # (1 + 36*K,)
    ptr_best_probs: np.ndarray | None = None,    # (1 + 36*K,)
    ptr_best_tq: int | None = None,
    ptr_s1_s2_diff: np.ndarray | None = None,    # (1 + 36*K,)
    lookback: int = ALL_PASS_LOOKBACK,
    post_frames: int = ALL_PASS_POST_FRAMES,
) -> dict[str, np.ndarray]:
    """Extract vectorized ``[-lookback .. +post_frames]`` tensors for one candidate reception."""
    T = int(cache["T"])
    K = int(cache["K"])
    k_act = int(cache["K_act"])
    W = int(lookback)
    P_POST = int(post_frames)
    L_TIME = W + 1 + P_POST
    t_prop = int(np.clip(t_prop, 0, max(0, T - 1)))
    rec_slot = int(rec_slot)

    pxy = cache["player_xy"]
    stick_xy = cache["stick_xy"]
    pres = cache["player_present"]
    team = cache["player_team"]
    is_g = cache["player_is_goalie"]
    nb = cache["non_broadcast"]
    pids = cache["player_ids"]
    by_key_slots = cache["by_key_slots"]
    op = cache["own_probs"]
    cp = cache["ctrl_probs"]
    tp = cache["to_probs"]
    own_pool = cache["own_pooled_slot"]
    ctrl_pool = cache["ctrl_pooled_slot"]
    rel_pool = cache["rel_pooled_slot"]
    rec_pool = cache["rec_pooled_slot"]
    own_max3 = cache["own_max3"]
    rel_max3 = cache["rel_max3"]
    fg_pk_xy = cache["fg_pk_xy"]
    fg_pk_p = cache["fg_pk_p"]
    fg_stick_mass = cache["fg_stick_mass"]

    xy30 = cache["xy30"]
    vel30 = cache["vel30"]
    spd30 = cache["spd30"]
    acc30 = cache["acc30"]
    em30 = cache["em30"]
    p24_30 = cache["p24_30"]
    dh30 = cache["dh30"]
    cum_len = cache["cum_len"]
    cum_em = cache["cum_em"]
    cum_p24 = cache["cum_p24"]
    cum_spd = cache["cum_spd"]
    cum_vux = cache["cum_vux"]
    cum_vuy = cache["cum_vuy"]
    cum_fast = cache["cum_fast"]
    cum_x = cache["cum_x"]
    cum_y = cache["cum_y"]
    cum_x2 = cache["cum_x2"]
    cum_y2 = cache["cum_y2"]
    cum_xy = cache["cum_xy"]
    L30 = int(len(xy30))
    tau_idx30 = cache["tau_idx30"]
    skater_dist_30 = cache["skater_dist_30"]
    goalie_dist_30 = cache["goalie_dist_30"]
    player_pk_d10 = cache["player_pk_d10"]
    player_spd = cache["player_spd"]

    r_team = int(team[rec_slot])
    opp_team = 1 - r_team if r_team in (0, 1) else -1
    r_pid = pids[rec_slot]
    r_key = _canonical_key(r_pid, rec_slot)
    r_slots = by_key_slots.get(r_key, [rec_slot])
    same_pid_mask = np.zeros((K,), dtype=bool)
    for ks_r in r_slots:
        same_pid_mask[ks_r] = True

    same_team = (team == r_team) & (r_team >= 0)
    same_team[k_act:] = False
    other_mate = same_team & (~same_pid_mask)
    valid_ks = np.where(other_mate)[0]

    # --- 1. Build X_time: (L_TIME, 42) vectorized ---
    x_time = np.zeros((L_TIME, ALL_PASS_TIME_FEAT_DIM), dtype=np.float32)
    taus = np.arange(t_prop - W, t_prop + P_POST + 1, dtype=np.int32)
    in_b = (taus >= 0) & (taus < T)
    taus_c = np.clip(taus, 0, max(0, T - 1))
    valid_bc = in_b & (~nb[taus_c])

    # Set relative time even on non-broadcast/OOB frames
    x_time[:, 38] = (taus > t_prop).astype(np.float32)
    x_time[:, 39] = (taus == t_prop).astype(np.float32)
    x_time[:, 40] = (taus - t_prop).astype(np.float32) / float(W)
    x_time[:, 41] = valid_bc.astype(np.float32)

    if bool(valid_bc.any()):
        v_wi = np.where(valid_bc)[0]
        v_tau = taus_c[v_wi]

        # Receiver state (pooled across same-player_id slots)
        r_pres_mat = pres[v_tau][:, r_slots]
        rec_p = r_pres_mat.any(axis=1)
        if len(r_slots) == 1:
            r_active_slot = np.full((len(v_tau),), rec_slot, dtype=np.int32)
        else:
            r_arr = np.asarray(r_slots, dtype=np.int32)
            r_o_mat = np.where(r_pres_mat, op[v_tau][:, 1 + r_arr], -1.0)
            r_active_slot = r_arr[np.argmax(r_o_mat, axis=1)]

        rec_own_v = own_pool[v_tau, rec_slot]
        rec_ctrl_v = ctrl_pool[v_tau, rec_slot]
        rec_rel_v = rel_pool[v_tau, rec_slot]
        rec_rec_v = rec_pool[v_tau, rec_slot]
        rec_x_v = np.where(rec_p, pxy[v_tau, r_active_slot, 0] / RINK_L, 0.5)
        rec_y_v = np.where(rec_p, pxy[v_tau, r_active_slot, 1] / RINK_W, 0.5)
        rec_spd_v = np.where(rec_p, np.minimum(3.0, player_spd[v_tau, r_active_slot] / 600.0), 0.0)
        rec_pk_d_v = np.where(rec_p, np.minimum(5.0, player_pk_d10[v_tau, r_active_slot] / 120.0), 5.0)
        rec_fg_v = np.where(rec_p, np.minimum(1.0, fg_stick_mass[v_tau, r_active_slot]), 0.0)

        top_own_c = np.argmax(op[v_tau], axis=1)
        top_ctrl_c = np.argmax(cp[v_tau], axis=1)
        rec_is_top_own = np.isin(top_own_c, [1 + s for s in r_slots]).astype(np.float32)
        rec_is_top_ctrl = np.isin(top_ctrl_c, [1 + s for s in r_slots]).astype(np.float32)

        # Other-teammate, opponent, goalie masses
        if len(valid_ks) > 0:
            om_m = pres[v_tau][:, valid_ks]
            om_o = np.where(om_m, op[v_tau][:, 1 + valid_ks], 0.0)
            om_c = np.where(om_m, cp[v_tau][:, 1 + valid_ks], 0.0)
            mate_own_sum = om_o.sum(axis=1)
            mate_own_max = om_o.max(axis=1)
            mate_ctrl_max = om_c.max(axis=1)
        else:
            mate_own_sum = mate_own_max = mate_ctrl_max = np.zeros((len(v_tau),), dtype=np.float32)

        if opp_team in (0, 1):
            opp_own_sum = cache["team_sk_own_sum"][opp_team, v_tau]
            opp_own_max = cache["team_sk_own_max"][opp_team, v_tau]
            opp_ctrl_max = cache["team_sk_ctrl_max"][opp_team, v_tau]
            opp_g_own = cache["team_g_own"][opp_team, v_tau]
            opp_g_ctrl = cache["team_g_ctrl"][opp_team, v_tau]
        else:
            opp_own_sum = opp_own_max = opp_ctrl_max = opp_g_own = opp_g_ctrl = np.zeros((len(v_tau),), dtype=np.float32)

        if r_team in (0, 1):
            own_g_own = cache["team_g_own"][r_team, v_tau]
            own_g_ctrl = cache["team_g_ctrl"][r_team, v_tau]
        else:
            own_g_own = own_g_ctrl = np.zeros((len(v_tau),), dtype=np.float32)

        # 30 Hz puck kinematics at v_tau
        i30_v = tau_idx30[v_tau]
        has30 = i30_v >= 0
        i30_c = np.clip(i30_v, 0, max(0, L30 - 1))
        if L30 > 0:
            pk_x = np.where(has30, xy30[i30_c, 0], fg_pk_xy[v_tau, 0])
            pk_y = np.where(has30, xy30[i30_c, 1], fg_pk_xy[v_tau, 1])
            pk_vx = np.where(has30, vel30[i30_c, 0], 0.0)
            pk_vy = np.where(has30, vel30[i30_c, 1], 0.0)
            pk_spd = np.where(has30, spd30[i30_c], 0.0)
            pk_acc = np.where(has30, acc30[i30_c], 0.0)
            pk_em = np.where(has30, em30[i30_c].astype(np.float32), 0.0)
            pk_p24 = np.where(has30, p24_30[i30_c], 0.0)
            pk_dh = np.where(has30, dh30[i30_c], 0.0)
            opp_pk_d = (
                np.where(has30, np.minimum(5.0, skater_dist_30[opp_team, i30_c] / 120.0), 5.0)
                if opp_team in (0, 1)
                else np.full((len(v_tau),), 5.0, dtype=np.float32)
            )
            opp_g_d = (
                np.where(has30, np.minimum(5.0, goalie_dist_30[opp_team, i30_c] / 120.0), 5.0)
                if opp_team in (0, 1)
                else np.full((len(v_tau),), 5.0, dtype=np.float32)
            )
            own_g_d = (
                np.where(has30, np.minimum(5.0, goalie_dist_30[r_team, i30_c] / 120.0), 5.0)
                if r_team in (0, 1)
                else np.full((len(v_tau),), 5.0, dtype=np.float32)
            )
        else:
            pk_x, pk_y = fg_pk_xy[v_tau, 0], fg_pk_xy[v_tau, 1]
            pk_vx = pk_vy = pk_spd = pk_acc = pk_em = pk_p24 = pk_dh = np.zeros((len(v_tau),), dtype=np.float32)
            opp_pk_d = opp_g_d = own_g_d = np.full((len(v_tau),), 5.0, dtype=np.float32)

        x_time[v_wi, 0] = rec_p.astype(np.float32)
        x_time[v_wi, 1] = np.where(rec_p, rec_own_v, 0.0)
        x_time[v_wi, 2] = np.where(rec_p, rec_ctrl_v, 0.0)
        x_time[v_wi, 3] = np.where(rec_p, rec_rel_v, 0.0)
        x_time[v_wi, 4] = np.where(rec_p, rec_rec_v, 0.0)
        x_time[v_wi, 5] = rec_is_top_own
        x_time[v_wi, 6] = rec_is_top_ctrl
        x_time[v_wi, 7] = rec_x_v
        x_time[v_wi, 8] = rec_y_v
        x_time[v_wi, 9] = rec_spd_v
        x_time[v_wi, 10] = rec_pk_d_v
        x_time[v_wi, 11] = rec_fg_v

        x_time[v_wi, 12] = op[v_tau, 0]
        x_time[v_wi, 13] = cp[v_tau, 0]
        x_time[v_wi, 14] = mate_own_sum
        x_time[v_wi, 15] = mate_own_max
        x_time[v_wi, 16] = mate_ctrl_max
        x_time[v_wi, 17] = opp_own_sum
        x_time[v_wi, 18] = opp_own_max
        x_time[v_wi, 19] = opp_ctrl_max
        x_time[v_wi, 20] = opp_g_own
        x_time[v_wi, 21] = opp_g_ctrl
        x_time[v_wi, 22] = own_g_own
        x_time[v_wi, 23] = own_g_ctrl
        x_time[v_wi, 24] = opp_g_d
        x_time[v_wi, 25] = own_g_d
        x_time[v_wi, 26] = tp[v_tau]
        x_time[v_wi, 27] = opp_pk_d

        x_time[v_wi, 28] = pk_x / RINK_L
        x_time[v_wi, 29] = pk_y / RINK_W
        x_time[v_wi, 30] = np.clip(pk_vx / 1200.0, -2.0, 2.0)
        x_time[v_wi, 31] = np.clip(pk_vy / 1200.0, -2.0, 2.0)
        x_time[v_wi, 32] = np.minimum(2.5, pk_spd / 1200.0)
        x_time[v_wi, 33] = np.minimum(3.0, pk_acc / 2400.0)
        x_time[v_wi, 34] = pk_em
        x_time[v_wi, 35] = pk_p24
        x_time[v_wi, 36] = np.minimum(1.5, pk_dh / 60.0)
        x_time[v_wi, 37] = np.minimum(5.0, fg_pk_p[v_tau] * 10.0)

    # --- 2. Unpack frozen multi-anchor PassPointerHead distributions onto (W, K) ---
    # Zero self-pid slots and pool passer mass across duplicate slots sharing player_id
    def _unpack_ptr(probs: np.ndarray | None, t_q_src: int) -> tuple[np.ndarray, np.ndarray, float]:
        grid = np.zeros((W, K), dtype=np.float32)
        mass_pooled = np.zeros((K,), dtype=np.float32)
        if probs is None or len(probs) < 1 + PTR_LOOKBACK * K:
            return grid, mass_pooled, 0.0
        g_raw = np.asarray(probs[1 : 1 + PTR_LOOKBACK * K], dtype=np.float32).reshape(PTR_LOOKBACK, K).copy()
        g_raw[:, same_pid_mask] = 0.0
        g_raw[:, k_act:] = 0.0
        shift = t_prop - int(t_q_src)
        for dt_src in range(1, PTR_LOOKBACK + 1):
            dt_dst = dt_src + shift
            if 1 <= dt_dst <= W:
                grid[dt_dst - 1] = g_raw[dt_src - 1]
        ppass = float(g_raw.sum())
        raw_m = g_raw.sum(axis=0)
        for ks in by_key_slots.values():
            m_sum = float(sum(raw_m[k] for k in ks))
            for k in ks:
                mass_pooled[k] = m_sum
        return grid, mass_pooled, ppass

    ptr_a_grid, ptr_a_mass, ptr_a_ppass = _unpack_ptr(ptr_anchor_probs, t_prop)
    best_tq = int(t_prop if ptr_best_tq is None else ptr_best_tq)
    ptr_b_grid, ptr_b_mass, ptr_b_ppass = _unpack_ptr(ptr_best_probs, best_tq)
    ptr_diff_grid = np.zeros((W, K), dtype=np.float32)
    if ptr_s1_s2_diff is not None and len(ptr_s1_s2_diff) >= 1 + PTR_LOOKBACK * K:
        gd = np.asarray(ptr_s1_s2_diff[1 : 1 + PTR_LOOKBACK * K], dtype=np.float32).reshape(PTR_LOOKBACK, K)
        lim = min(W, PTR_LOOKBACK)
        ptr_diff_grid[:lim] = gd[:lim]

    # --- 3. Build X_cand: (W, K, 60) and cand_valid: (W, K) ---
    x_cand = np.zeros((W, K, ALL_PASS_CAND_FEAT_DIM), dtype=np.float32)
    cand_valid = np.zeros((W, K), dtype=bool)

    if len(valid_ks) == 0 or bool(nb[t_prop]) or not bool(pres[t_prop, rec_slot]):
        return {
            "x_time": np.nan_to_num(x_time, nan=0.0, posinf=0.0, neginf=0.0),
            "x_cand": x_cand,
            "cand_valid": cand_valid,
            "ptr_best_grid": ptr_b_grid,
            "ptr_best_ppass": np.asarray(ptr_b_ppass, dtype=np.float32),
            "ptr_anchor_grid": ptr_a_grid,
            "ptr_anchor_ppass": np.asarray(ptr_a_ppass, dtype=np.float32),
        }

    rec_px = float(pxy[t_prop, rec_slot, 0])
    rec_py = float(pxy[t_prop, rec_slot, 1])
    rec_sx = float(stick_xy[t_prop, rec_slot, 0])
    rec_sy = float(stick_xy[t_prop, rec_slot, 1])
    i30_rec = int(tau_idx30[t_prop])

    # Post-reception stats (constant across dt for each candidate k)
    post_lo = min(T, t_prop + 1)
    post_hi = min(T, t_prop + 5)
    if post_hi > post_lo:
        pas_own_post = own_pool[post_lo:post_hi, valid_ks].max(axis=0)
        pas_ctrl_post = ctrl_pool[post_lo:post_hi, valid_ks].max(axis=0)
    else:
        pas_own_post = np.zeros((len(valid_ks),), dtype=np.float32)
        pas_ctrl_post = np.zeros((len(valid_ks),), dtype=np.float32)

    rec_post_hi = min(T, t_prop + P_POST)
    rec_post_hold_mass = float(ctrl_pool[t_prop:rec_post_hi, rec_slot].sum()) / float(max(1, P_POST))

    # Passer-to-receiver separation at t_prop
    pas_pres_at_rec = pres[t_prop, valid_ks]
    pas_rec_sep = np.where(
        pas_pres_at_rec,
        np.hypot(pxy[t_prop, valid_ks, 0] - rec_px, pxy[t_prop, valid_ks, 1] - rec_py) / 500.0,
        2.0,
    ).astype(np.float32)

    # Pre-sliced 10 Hz arrays for intervening window checks
    w_opp_own = cache["team_sk_own_max"][opp_team] if opp_team in (0, 1) else np.zeros((T,), dtype=np.float32)
    w_opp_ctrl = cache["team_sk_ctrl_max"][opp_team] if opp_team in (0, 1) else np.zeros((T,), dtype=np.float32)
    w_any_g_own = (
        np.maximum(cache["team_g_own"][0], cache["team_g_own"][1])
        if r_team in (0, 1)
        else np.zeros((T,), dtype=np.float32)
    )
    w_any_g_ctrl = (
        np.maximum(cache["team_g_ctrl"][0], cache["team_g_ctrl"][1])
        if r_team in (0, 1)
        else np.zeros((T,), dtype=np.float32)
    )
    opp_sk_d30 = skater_dist_30[opp_team] if opp_team in (0, 1) else np.full((L30,), 600.0, dtype=np.float32)
    opp_gl_d30 = goalie_dist_30[opp_team] if opp_team in (0, 1) else np.full((L30,), 600.0, dtype=np.float32)
    own_gl_d30 = goalie_dist_30[r_team] if r_team in (0, 1) else np.full((L30,), 600.0, dtype=np.float32)

    src_is_stint = 1.0 if (src_bits & 1) else 0.0
    src_is_ctrl = 1.0 if (src_bits & 2) else 0.0
    src_is_rec = 1.0 if (src_bits & 4) else 0.0

    seg_end_d_global = (
        math.hypot(float(xy30[i30_rec, 0]) - rec_sx, float(xy30[i30_rec, 1]) - rec_sy)
        if (L30 > 0 and i30_rec >= 0)
        else 600.0
    )

    # Fully vectorized across all (W, M) release candidates (zero Python dt loop!)
    M = len(valid_ks)
    dt_arr = np.arange(1, W + 1, dtype=np.int32)
    t_rel_arr = t_prop - dt_arr
    valid_dt = (t_rel_arr >= 0) & (~nb[np.clip(t_rel_arr, 0, T - 1)])
    t_rel_c = np.clip(t_rel_arr, 0, T - 1)

    pres_wm = pres[t_rel_c][:, valid_ks] & valid_dt[:, None]  # (W, M)
    cand_valid[:, valid_ks] = pres_wm

    if not bool(pres_wm.any()):
        return {
            "x_time": np.nan_to_num(x_time, nan=0.0, posinf=0.0, neginf=0.0),
            "x_cand": x_cand,
            "cand_valid": cand_valid,
            "ptr_best_grid": ptr_b_grid,
            "ptr_best_ppass": np.asarray(ptr_b_ppass, dtype=np.float32),
            "ptr_anchor_grid": ptr_a_grid,
            "ptr_anchor_ppass": np.asarray(ptr_a_ppass, dtype=np.float32),
        }

    # Intervening 10 Hz windows (t_rel+1 .. t_prop-1) via backward accumulate over W frames
    # idx_rev[dt_idx] = t_prop - 1 - dt_idx (for dt_idx=0..W-1 -> t_rel = t_prop - dt_idx - 1)
    # Interior frames for dt_idx are strictly between t_rel and t_prop: indices t_prop-1 down to t_rel+1 (length dt_idx)
    mid_opp_own_max = np.zeros((W,), dtype=np.float32)
    mid_opp_own_sum = np.zeros((W,), dtype=np.float32)
    mid_opp_ctrl_max = np.zeros((W,), dtype=np.float32)
    mid_opp_ctrl_sum = np.zeros((W,), dtype=np.float32)
    mid_g_own_max = np.zeros((W,), dtype=np.float32)
    mid_g_ctrl_max = np.zeros((W,), dtype=np.float32)
    mid_to_max = np.zeros((W,), dtype=np.float32)
    mid_to_sum = np.zeros((W,), dtype=np.float32)
    mid_other_mate = np.zeros((W, M), dtype=np.float32)
    mid_free_frac = np.zeros((W,), dtype=np.float32)
    mid_rec_own_max = np.zeros((W,), dtype=np.float32)
    mid_opp_ctrl_frac = np.zeros((W,), dtype=np.float32)

    w_mate_ctrl = cache["team_sk_ctrl_max"][r_team] if r_team in (0, 1) else np.zeros((T,), dtype=np.float32)
    w_opp_gt_mate = (w_opp_ctrl > (w_mate_ctrl + 0.05)).astype(np.float32)
    w_free_p = op[:, 0]
    w_rec_own = own_pool[:, rec_slot]

    if t_prop >= 1:
        n_back = min(W - 1, t_prop - 1)
        if n_back > 0:
            # Slice [t_prop - n_back .. t_prop - 1] reversed -> index 0 is t_prop - 1, index j is t_prop - 1 - j
            sl = slice(t_prop - 1, t_prop - 1 - n_back, -1)
            mid_opp_own_max[1 : 1 + n_back] = np.maximum.accumulate(w_opp_own[sl])
            mid_opp_own_sum[1 : 1 + n_back] = np.cumsum(w_opp_own[sl])
            mid_opp_ctrl_max[1 : 1 + n_back] = np.maximum.accumulate(w_opp_ctrl[sl])
            mid_opp_ctrl_sum[1 : 1 + n_back] = np.cumsum(w_opp_ctrl[sl])
            mid_g_own_max[1 : 1 + n_back] = np.maximum.accumulate(w_any_g_own[sl])
            mid_g_ctrl_max[1 : 1 + n_back] = np.maximum.accumulate(w_any_g_ctrl[sl])
            cnt_back = np.arange(1, n_back + 1, dtype=np.float32)
            mid_free_frac[1 : 1 + n_back] = np.cumsum(w_free_p[sl]) / cnt_back
            mid_rec_own_max[1 : 1 + n_back] = np.maximum.accumulate(w_rec_own[sl])
            mid_opp_ctrl_frac[1 : 1 + n_back] = np.cumsum(w_opp_gt_mate[sl]) / cnt_back
            if M > 1:
                om_rev = np.maximum.accumulate(op[sl][:, 1 + valid_ks], axis=0)  # (n_back, M)
                top1_i = np.argmax(om_rev, axis=1)
                top1_v = om_rev[np.arange(n_back), top1_i]
                om_tmp = om_rev.copy()
                om_tmp[np.arange(n_back), top1_i] = -1.0
                top2_v = om_tmp.max(axis=1)
                m_grid = np.arange(M)[None, :] == top1_i[:, None]
                mid_other_mate[1 : 1 + n_back] = np.where(m_grid, top2_v[:, None], top1_v[:, None])
        if n_back < W - 1 and n_back > 0:
            mid_opp_own_max[1 + n_back :] = mid_opp_own_max[n_back]
            mid_opp_own_sum[1 + n_back :] = mid_opp_own_sum[n_back]
            mid_opp_ctrl_max[1 + n_back :] = mid_opp_ctrl_max[n_back]
            mid_opp_ctrl_sum[1 + n_back :] = mid_opp_ctrl_sum[n_back]
            mid_g_own_max[1 + n_back :] = mid_g_own_max[n_back]
            mid_g_ctrl_max[1 + n_back :] = mid_g_ctrl_max[n_back]
            mid_free_frac[1 + n_back :] = mid_free_frac[n_back]
            mid_rec_own_max[1 + n_back :] = mid_rec_own_max[n_back]
            mid_opp_ctrl_frac[1 + n_back :] = mid_opp_ctrl_frac[n_back]
            mid_other_mate[1 + n_back :] = mid_other_mate[n_back]

    # Turnovers from t_rel+1 .. min(T-1, t_prop+1)
    to_tail_max = float(tp[t_prop : min(T, t_prop + 2)].max()) if t_prop < T else 0.0
    to_tail_sum = float(tp[t_prop : min(T, t_prop + 2)].sum()) if t_prop < T else 0.0
    mid_to_max[0] = to_tail_max
    mid_to_sum[0] = to_tail_sum
    if t_prop >= 1:
        n_back = min(W - 1, t_prop - 1)
        if n_back > 0:
            sl = slice(t_prop - 1, t_prop - 1 - n_back, -1)
            mid_to_max[1 : 1 + n_back] = np.maximum(to_tail_max, np.maximum.accumulate(tp[sl]))
            mid_to_sum[1 : 1 + n_back] = to_tail_sum + np.cumsum(tp[sl])
        if n_back < W - 1 and n_back > 0:
            mid_to_max[1 + n_back :] = mid_to_max[n_back]
            mid_to_sum[1 + n_back :] = mid_to_sum[n_back]

    # Receiver ownership right before t_rel: max own_pool[t_rel-2 .. t_rel, rec_slot]
    rec_own_before = np.maximum(
        own_pool[t_rel_c, rec_slot],
        np.maximum(
            own_pool[np.maximum(0, t_rel_c - 1), rec_slot],
            own_pool[np.maximum(0, t_rel_c - 2), rec_slot],
        ),
    )  # (W,)

    # Pairwise geometry (W, M)
    px_r = pxy[t_rel_c][:, valid_ks, 0]
    py_r = pxy[t_rel_c][:, valid_ks, 1]
    sx_r = stick_xy[t_rel_c][:, valid_ks, 0]
    sy_r = stick_xy[t_rel_c][:, valid_ks, 1]
    dx_r = rec_px - px_r
    dy_r = rec_py - py_r
    dist_r = np.hypot(dx_r, dy_r)
    abs_dy = np.abs(dy_r)
    in_oz = (
        ((px_r <= BLUE_LINE_LEFT_IN) & (rec_px <= BLUE_LINE_LEFT_IN))
        | ((px_r >= BLUE_LINE_RIGHT_IN) & (rec_px >= BLUE_LINE_RIGHT_IN))
    )
    cross_rr = in_oz & (((py_r - CENTER_Y_IN) * (rec_py - CENTER_Y_IN)) < 0.0)
    is_cross = cross_rr | (abs_dy >= CROSS_ICE_DY_IN)
    flight_s = np.maximum(0.1, dt_arr.astype(np.float32) * 0.1)[:, None]  # (W, 1)

    # 30 Hz flight-path verification vectorized across all (W, M) via prefix sums & backward extrema!
    i30_rel_arr = tau_idx30[t_rel_c]  # (W,)
    has_seg30 = (L30 > 0) and (i30_rec >= 0)
    seg_valid_w = (i30_rel_arr >= 0) & (i30_rel_arr <= i30_rec) & valid_dt if has_seg30 else np.zeros((W,), dtype=bool)

    seg_em_frac = np.zeros((W,), dtype=np.float32)
    seg_mean_p24 = np.zeros((W,), dtype=np.float32)
    seg_max_dh = np.zeros((W,), dtype=np.float32)
    seg_max_spd = np.zeros((W,), dtype=np.float32)
    seg_mean_spd = np.zeros((W,), dtype=np.float32)
    seg_peak_acc = np.zeros((W,), dtype=np.float32)
    seg_ratio = np.zeros((W,), dtype=np.float32)
    seg_min_opp_d = np.full((W,), 600.0, dtype=np.float32)
    seg_min_opp_g_d = np.full((W,), 600.0, dtype=np.float32)
    seg_min_own_g_d = np.full((W,), 600.0, dtype=np.float32)
    seg_start_d = np.full((W, M), 600.0, dtype=np.float32)
    seg_cos = np.zeros((W, M), dtype=np.float32)
    seg_vcos = np.zeros((W, M), dtype=np.float32)
    seg_vcos_first = np.zeros((W, M), dtype=np.float32)
    seg_vcos_second = np.zeros((W, M), dtype=np.float32)
    seg_dir_coh = np.zeros((W,), dtype=np.float32)
    seg_opp_close_frac = np.zeros((W,), dtype=np.float32)
    seg_gl_close_frac = np.zeros((W,), dtype=np.float32)
    chord_vs_dist = np.zeros((W, M), dtype=np.float32)
    seg_perp = np.full((W, M), 600.0, dtype=np.float32)

    cum_opp_close = cache["cum_sk_close_30"][opp_team] if opp_team in (0, 1) else np.zeros((L30 + 1,), dtype=np.float32)
    cum_gl_close = cache["cum_any_gl_close_30"]

    if bool(seg_valid_w.any()):
        vw = np.where(seg_valid_w)[0]
        i30_v = i30_rel_arr[vw]  # <= i30_rec
        lo30 = int(i30_v.min())
        # Backward accumulate from i30_rec down to lo30 (single <= 115-elem slice!)
        span30 = i30_rec - lo30 + 1
        rev_idx = i30_rec - i30_v  # offset from i30_rec in [0 .. span30-1]
        sl30 = slice(i30_rec, lo30 - 1 if lo30 > 0 else None, -1)

        seg_max_dh[vw] = np.maximum.accumulate(dh30[sl30])[rev_idx]
        seg_max_spd[vw] = np.maximum.accumulate(spd30[sl30])[rev_idx]
        seg_peak_acc[vw] = np.maximum.accumulate(acc30[sl30])[rev_idx]

        # Strictly interior 30 Hz frames for defender/goalie clearance when span >= 2
        opp_inc = np.minimum.accumulate(opp_sk_d30[sl30])[rev_idx]
        oppg_inc = np.minimum.accumulate(opp_gl_d30[sl30])[rev_idx]
        owng_inc = np.minimum.accumulate(own_gl_d30[sl30])[rev_idx]
        if i30_rec >= 1 and span30 >= 3:
            sl_int = slice(i30_rec - 1, lo30 - 1 if lo30 > 0 else None, -1)
            opp_acc_int = np.minimum.accumulate(opp_sk_d30[sl_int])
            oppg_acc_int = np.minimum.accumulate(opp_gl_d30[sl_int])
            owng_acc_int = np.minimum.accumulate(own_gl_d30[sl_int])
            has_int = (i30_rec - i30_v) >= 2
            int_off = np.clip((i30_rec - 1) - (i30_v + 1), 0, len(opp_acc_int) - 1)
            seg_min_opp_d[vw] = np.where(has_int, opp_acc_int[int_off], opp_inc)
            seg_min_opp_g_d[vw] = np.where(has_int, oppg_acc_int[int_off], oppg_inc)
            seg_min_own_g_d[vw] = np.where(has_int, owng_acc_int[int_off], owng_inc)
        else:
            seg_min_opp_d[vw] = opp_inc
            seg_min_opp_g_d[vw] = oppg_inc
            seg_min_own_g_d[vw] = owng_inc

        n_seg = (i30_rec - i30_v + 1).astype(np.float32)
        seg_em_frac[vw] = (cum_em[i30_rec + 1] - cum_em[i30_v]) / n_seg
        seg_mean_p24[vw] = (cum_p24[i30_rec + 1] - cum_p24[i30_v]) / n_seg
        seg_mean_spd[vw] = (cum_spd[i30_rec + 1] - cum_spd[i30_v]) / n_seg
        seg_path_len = cum_len[i30_rec] - cum_len[i30_v]

        xy_s = xy30[i30_v]  # (Nv, 2)
        xy_e = xy30[i30_rec]  # (2,)
        dx_pk = xy_e[0] - xy_s[:, 0]  # (Nv,)
        dy_pk = xy_e[1] - xy_s[:, 1]
        chord_pk = np.hypot(dx_pk, dy_pk)
        seg_ratio[vw] = chord_pk / np.maximum(np.maximum(seg_path_len, chord_pk), 12.0)

        sx_v = sx_r[vw]  # (Nv, M)
        sy_v = sy_r[vw]
        seg_start_d[vw] = np.hypot(xy_s[:, None, 0] - sx_v, xy_s[:, None, 1] - sy_v)
        vx_p = rec_sx - sx_v
        vy_p = rec_sy - sy_v
        L_p = np.hypot(vx_p, vy_p)
        ux = vx_p / np.maximum(1e-3, L_p)
        uy = vy_p / np.maximum(1e-3, L_p)
        ok_l = L_p > 12.0

        chord_vs_dist[vw] = np.minimum(2.0, chord_pk[:, None] / np.maximum(dist_r[vw], 36.0))
        ok_c = ok_l & (chord_pk[:, None] > 12.0)
        seg_cos[vw] = np.where(ok_c, (dx_pk[:, None] * ux + dy_pk[:, None] * uy) / np.maximum(chord_pk[:, None], 1e-3), 0.0)

        # Exact velocity alignment via prefix sums cum_vux, cum_vuy, cum_fast
        n_fast = cum_fast[i30_rec + 1] - cum_fast[i30_v]  # (Nv,)
        s_vux = cum_vux[i30_rec + 1] - cum_vux[i30_v]
        s_vuy = cum_vuy[i30_rec + 1] - cum_vuy[i30_v]
        ok_f = ok_l & (n_fast[:, None] > 0.5)
        seg_vcos[vw] = np.where(ok_f, (s_vux[:, None] * ux + s_vuy[:, None] * uy) / np.maximum(n_fast[:, None], 1.0), 0.0)
        seg_dir_coh[vw] = np.where(n_fast > 0.5, np.hypot(s_vux, s_vuy) / np.maximum(n_fast, 1.0), 0.0)

        # First-half vs second-half 30 Hz velocity alignment (deflection/rebound kink detector)
        i30_mid = (i30_v + i30_rec) // 2
        nf1 = cum_fast[i30_mid + 1] - cum_fast[i30_v]
        s1x = cum_vux[i30_mid + 1] - cum_vux[i30_v]
        s1y = cum_vuy[i30_mid + 1] - cum_vuy[i30_v]
        ok_f1 = ok_l & (nf1[:, None] > 0.5)
        seg_vcos_first[vw] = np.where(ok_f1, (s1x[:, None] * ux + s1y[:, None] * uy) / np.maximum(nf1[:, None], 1.0), seg_vcos[vw])

        nf2 = cum_fast[i30_rec + 1] - cum_fast[i30_mid]
        s2x = cum_vux[i30_rec + 1] - cum_vux[i30_mid]
        s2y = cum_vuy[i30_rec + 1] - cum_vuy[i30_mid]
        ok_f2 = ok_l & (nf2[:, None] > 0.5)
        seg_vcos_second[vw] = np.where(ok_f2, (s2x[:, None] * ux + s2y[:, None] * uy) / np.maximum(nf2[:, None], 1.0), seg_vcos[vw])

        # Opponent & goalie close-proximity fractions over 30 Hz flight frames
        seg_opp_close_frac[vw] = (cum_opp_close[i30_rec + 1] - cum_opp_close[i30_v]) / n_seg
        seg_gl_close_frac[vw] = (cum_gl_close[i30_rec + 1] - cum_gl_close[i30_v]) / n_seg

        # Exact RMS perpendicular deviation from passer->receiver line via prefix moments
        inv_n = (1.0 / n_seg).astype(np.float64)[:, None]
        mx = (cum_x[i30_rec + 1] - cum_x[i30_v])[:, None] * inv_n
        my = (cum_y[i30_rec + 1] - cum_y[i30_v])[:, None] * inv_n
        mx2 = (cum_x2[i30_rec + 1] - cum_x2[i30_v])[:, None] * inv_n
        my2 = (cum_y2[i30_rec + 1] - cum_y2[i30_v])[:, None] * inv_n
        mxy = (cum_xy[i30_rec + 1] - cum_xy[i30_v])[:, None] * inv_n
        nx = (-uy).astype(np.float64)
        ny = ux.astype(np.float64)
        c_line = sx_v.astype(np.float64) * nx + sy_v.astype(np.float64) * ny
        msq = (
            nx * nx * mx2
            + 2.0 * nx * ny * mxy
            + ny * ny * my2
            - 2.0 * c_line * (nx * mx + ny * my)
            + c_line * c_line
        )
        rms_perp = np.sqrt(np.maximum(0.0, msq)).astype(np.float32)
        seg_perp[vw] = np.where(ok_l, rms_perp, 600.0)

    # Assemble (W, M, 60) in one contiguous block and mask by pres_wm
    f = np.zeros((W, M, ALL_PASS_CAND_FEAT_DIM), dtype=np.float32)
    pa_p = ptr_a_grid[:, valid_ks]
    pb_p = ptr_b_grid[:, valid_ks]

    f[..., 0] = pa_p
    f[..., 1] = np.log(pa_p + 1e-4) / 9.21034
    f[..., 2] = ptr_a_mass[valid_ks][None, :]
    f[..., 3] = ptr_a_ppass
    f[..., 4] = pb_p
    f[..., 5] = np.log(pb_p + 1e-4) / 9.21034
    f[..., 6] = ptr_b_mass[valid_ks][None, :]
    f[..., 7] = ptr_b_ppass
    f[..., 8] = ptr_diff_grid[:, valid_ks]
    f[..., 9] = src_is_stint
    f[..., 10] = src_is_ctrl
    f[..., 11] = src_is_rec

    f[..., 12] = own_pool[t_rel_c][:, valid_ks]
    f[..., 13] = own_max3[t_rel_c][:, valid_ks]
    f[..., 14] = ctrl_pool[t_rel_c][:, valid_ks]
    f[..., 15] = rel_pool[t_rel_c][:, valid_ks]
    f[..., 16] = rel_max3[t_rel_c][:, valid_ks]
    f[..., 17] = rec_pool[t_rel_c][:, valid_ks]
    f[..., 18] = is_g[valid_ks].astype(np.float32)[None, :]
    f[..., 19] = np.minimum(1.0, fg_stick_mass[t_rel_c][:, valid_ks])
    f[..., 20] = np.minimum(5.0, player_pk_d10[t_rel_c][:, valid_ks] / 120.0)
    f[..., 21] = pas_own_post[None, :]
    f[..., 22] = pas_ctrl_post[None, :]

    f[..., 23] = np.clip(dx_r / 500.0, -4.0, 4.0)
    f[..., 24] = np.clip(dy_r / 500.0, -4.0, 4.0)
    f[..., 25] = np.minimum(4.0, dist_r / 500.0)
    f[..., 26] = np.minimum(2.5, abs_dy / 500.0)
    f[..., 27] = cross_rr.astype(np.float32)
    f[..., 28] = is_cross.astype(np.float32)
    f[..., 29] = np.minimum(1.5, flight_s / 3.5)
    f[..., 30] = np.minimum(3.0, (dist_r / flight_s) / 1200.0)
    f[..., 31] = (dist_r >= 60.0).astype(np.float32)
    f[..., 32] = np.minimum(4.0, pas_rec_sep[None, :])
    f[..., 33] = rec_post_hold_mass

    f[..., 34] = np.minimum(5.0, seg_start_d / 120.0)
    f[..., 35] = min(5.0, seg_end_d_global / 120.0)
    f[..., 36] = seg_cos
    f[..., 37] = seg_vcos
    f[..., 38] = seg_ratio[:, None]
    f[..., 39] = chord_vs_dist
    f[..., 40] = np.minimum(5.0, seg_perp / 120.0)
    f[..., 41] = np.minimum(2.5, seg_max_spd[:, None] / 1200.0)
    f[..., 42] = np.minimum(2.5, seg_mean_spd[:, None] / 1200.0)
    f[..., 43] = np.minimum(3.0, seg_peak_acc[:, None] / 2400.0)
    f[..., 44] = seg_em_frac[:, None]
    f[..., 45] = seg_mean_p24[:, None]
    f[..., 46] = np.minimum(1.5, seg_max_dh[:, None] / 60.0)
    f[..., 47] = np.minimum(5.0, seg_min_opp_d[:, None] / 120.0)

    f[..., 48] = np.minimum(5.0, seg_min_opp_g_d[:, None] / 120.0)
    f[..., 49] = np.minimum(5.0, seg_min_own_g_d[:, None] / 120.0)
    f[..., 50] = mid_opp_own_max[:, None]
    f[..., 51] = np.minimum(3.0, mid_opp_own_sum[:, None] / 5.0)
    f[..., 52] = mid_opp_ctrl_max[:, None]
    f[..., 53] = np.minimum(3.0, mid_opp_ctrl_sum[:, None] / 5.0)
    f[..., 54] = mid_g_own_max[:, None]
    f[..., 55] = mid_g_ctrl_max[:, None]
    f[..., 56] = mid_to_max[:, None]
    f[..., 57] = np.minimum(3.0, mid_to_sum[:, None] / 3.0)
    f[..., 58] = mid_other_mate
    f[..., 59] = rec_own_before[:, None]

    # v2 precision-protective 30 Hz kink, release/reception alignment & pointer margin channels (60..73)
    pas_own_now = own_pool[t_rel_c][:, valid_ks]
    pas_own_aft = (
        own_pool[np.minimum(T - 1, t_rel_c + 1)][:, valid_ks]
        + own_pool[np.minimum(T - 1, t_rel_c + 2)][:, valid_ks]
        + own_pool[np.minimum(T - 1, t_rel_c + 3)][:, valid_ks]
    ) / 3.0
    pas_own_drop = pas_own_now - pas_own_aft

    rec_pre_lo = max(0, t_prop - 3)
    rec_pre_max = float(own_pool[rec_pre_lo:t_prop, rec_slot].max()) if t_prop > rec_pre_lo else 0.0
    rec_now_hi = min(T, t_prop + 3)
    rec_now_max = float(own_pool[t_prop:rec_now_hi, rec_slot].max()) if rec_now_hi > t_prop else 0.0
    rec_own_gain = rec_now_max - rec_pre_max

    # Calibrated pointer passer concentration, margin vs runner-up, and anchor-vs-best agreement
    pb_m_v = ptr_b_mass[valid_ks]  # (M,)
    pa_m_v = ptr_a_mass[valid_ks]  # (M,)
    pb_share = pb_m_v / max(ptr_b_ppass, 1e-3) if ptr_b_ppass > 1e-3 else np.zeros_like(pb_m_v)
    if M > 1:
        top1_p = int(np.argmax(pb_m_v))
        tmp_p = pb_m_v.copy()
        tmp_p[top1_p] = -1.0
        second_p = float(tmp_p.max())
        first_p = float(pb_m_v[top1_p])
        pb_margin = np.where(np.arange(M) == top1_p, pb_m_v - second_p, pb_m_v - first_p)
    else:
        pb_margin = pb_m_v.copy()
    ptr_ab_agree = np.minimum(pa_m_v, pb_m_v)

    f[..., 60] = seg_vcos_first
    f[..., 61] = seg_vcos_second
    f[..., 62] = np.minimum(seg_vcos_first, seg_vcos_second)
    f[..., 63] = seg_dir_coh[:, None]
    f[..., 64] = seg_opp_close_frac[:, None]
    f[..., 65] = seg_gl_close_frac[:, None]
    f[..., 66] = pas_own_drop
    f[..., 67] = rec_own_gain
    f[..., 68] = mid_free_frac[:, None]
    f[..., 69] = mid_rec_own_max[:, None]
    f[..., 70] = mid_opp_ctrl_frac[:, None]
    f[..., 71] = np.clip(pb_share, 0.0, 1.5)[None, :]
    f[..., 72] = np.clip(pb_margin, -1.0, 1.0)[None, :]
    f[..., 73] = np.clip(ptr_ab_agree, 0.0, 1.0)[None, :]

    f *= pres_wm[..., None].astype(np.float32)
    x_cand[:, valid_ks, :] = f

    return {
        "x_time": np.nan_to_num(x_time, nan=0.0, posinf=0.0, neginf=0.0),
        "x_cand": np.nan_to_num(x_cand, nan=0.0, posinf=0.0, neginf=0.0),
        "cand_valid": cand_valid,
        "ptr_best_grid": ptr_b_grid,
        "ptr_best_ppass": np.asarray(ptr_b_ppass, dtype=np.float32),
        "ptr_anchor_grid": ptr_a_grid,
        "ptr_anchor_ppass": np.asarray(ptr_a_ppass, dtype=np.float32),
    }


class AllPassRefiner(nn.Module):
    """Lightweight detached 30 Hz physics and control all-play pass refiner.

    Takes the symmetric ``[-3.6 s .. +0.6 s]`` temporal context around a
    candidate reception and multi-modal candidate release features (multi-anchor
    frozen pointer posteriors, 30 Hz trajectory verification, intervening
    control/turnover/goalie veto, and carrier-split persistence cues) to emit:
      - ``slot_logits``: ``(B, 1 + W * K)`` joint ``[NO_PASS]`` + release grid
      - ``pass_logit``: ``(B,)`` calibrated binary pass logit
    """

    def __init__(self, cfg: AllPassHeadConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or AllPassHeadConfig()
        D = int(self.cfg.d_model)
        drop = float(self.cfg.dropout)

        # 1. Temporal window encoder over (W + 1 + POST) frames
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

        # Query context fuses [t_anchor, t_pre_mean, t_post_mean] -> D
        self.q_fuse = nn.Sequential(
            nn.Linear(3 * D, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(D, D),
        )

        # 2. Candidate encoder + per-passer temporal Conv1d + global competition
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

        self.cand_comp = nn.Sequential(
            nn.Linear(2 * D, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(D, D),
        )
        self.cand_out = nn.Linear(D, 1)

        # 3. [NO_PASS] logit + calibrated binary pass head
        self._phys_skip_dim = len(ALL_PASS_PHYS_SKIP_INDICES) if bool(self.cfg.use_phys_skip) else 0
        self.none_head = nn.Sequential(
            nn.Linear(2 * D + 5 + self._phys_skip_dim, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(D, 1),
        )
        self.binary_head = nn.Sequential(
            nn.Linear(2 * D + 7 + self._phys_skip_dim, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(D, 1),
        )
        self.drop = nn.Dropout(drop)

    def forward(
        self,
        x_time: torch.Tensor,      # (B, W + 1 + POST, C_time)
        x_cand: torch.Tensor,      # (B, W, K, C_cand)
        cand_valid: torch.Tensor,  # (B, W, K) bool
    ) -> dict[str, torch.Tensor]:
        B, W, K, C_c = x_cand.shape
        if not bool(self.cfg.use_ptr_input):
            x_cand = x_cand.clone()
            ptr_idxs = [i for i in ALL_PASS_PTR_CHAN_INDICES if i < C_c]
            x_cand[..., ptr_idxs] = 0.0

        t = self.time_in(x_time)
        for conv, norm in ((self.tconv1, self.tnorm1), (self.tconv2, self.tnorm2), (self.tconv3, self.tnorm3)):
            c = F.gelu(conv(t.transpose(1, 2))).transpose(1, 2)
            t = norm(t + self.drop(c))
        t_ctx = self.time_attn(t)

        t_anchor = t_ctx[:, W, :]
        t_pre_mean = t_ctx[:, : W + 1, :].mean(dim=1)
        t_post_mean = t_ctx[:, W:, :].mean(dim=1)
        q_ctx = self.q_fuse(torch.cat([t_anchor, t_pre_mean, t_post_mean], dim=-1))

        # Align pre-reception temporal context with dt_idx (dt_idx=0 -> tau=t_prop-1 -> idx W-1)
        t_for_dt = torch.flip(t_ctx[:, :W, :], dims=[1])

        c_emb = self.cand_in(x_cand) + t_for_dt[:, :, None, :] + q_ctx[:, None, None, :]
        m_f = cand_valid.unsqueeze(-1).to(c_emb.dtype)
        c_emb = c_emb * m_f

        ct = c_emb.permute(0, 2, 3, 1).reshape(B * K, -1, W)
        ct = self.cand_dt_pw(F.gelu(self.cand_dt_dw(ct)))
        ct = ct.reshape(B, K, -1, W).permute(0, 3, 1, 2)
        c_emb = self.cand_dt_norm(c_emb + self.drop(ct)) * m_f

        has_any = cand_valid.reshape(B, -1).any(dim=-1)
        c_masked = c_emb.masked_fill(~cand_valid.unsqueeze(-1), -1e4)
        c_max = c_masked.reshape(B, W * K, -1).max(dim=1).values
        c_max = torch.where(has_any[:, None], c_max, torch.zeros_like(c_max))

        c_ref = c_emb + self.cand_comp(
            torch.cat([c_emb, c_max[:, None, None, :].expand_as(c_emb)], dim=-1)
        ) * m_f
        cand_logits_wk = self.cand_out(c_ref).squeeze(-1).masked_fill(~cand_valid, -1e4)
        cand_flat = cand_logits_wk.reshape(B, W * K)

        c_lse = torch.where(
            has_any,
            torch.logsumexp(cand_flat.float(), dim=-1),
            torch.full((B,), -10.0, device=x_cand.device),
        )
        c_top1 = torch.where(
            has_any,
            cand_flat.float().max(dim=-1).values,
            torch.full((B,), -10.0, device=x_cand.device),
        )
        passer_max = cand_logits_wk.float().max(dim=1).values
        top2_p = torch.topk(passer_max, k=min(2, K), dim=-1).values
        p_gap = (
            (top2_p[:, 0] - top2_p[:, 1]).clamp(-10.0, 10.0)
            if top2_p.shape[1] >= 2
            else torch.zeros_like(c_top1)
        )

        valid_f = cand_valid.float()
        ptr_a_p = (x_cand[..., 3] * valid_f).reshape(B, -1).max(dim=-1).values
        ptr_b_p = (x_cand[..., 7] * valid_f).reshape(B, -1).max(dim=-1).values
        ptr_ab_gap = ptr_a_p - ptr_b_p

        cand_w = torch.softmax(cand_flat.float(), dim=-1).to(c_ref.dtype)
        cand_w = torch.where(has_any[:, None], cand_w, torch.zeros_like(cand_w))
        c_att = (c_ref.reshape(B, W * K, -1) * cand_w.unsqueeze(-1)).sum(dim=1)

        if self._phys_skip_dim > 0:
            phys_sel = x_cand[..., list(ALL_PASS_PHYS_SKIP_INDICES)].reshape(B, W * K, self._phys_skip_dim).to(c_ref.dtype)
            c_phys = (phys_sel * cand_w.unsqueeze(-1)).sum(dim=1)
            none_parts = [
                q_ctx,
                c_att,
                c_phys,
                torch.stack([c_lse / 5.0, c_top1 / 5.0, ptr_a_p, ptr_b_p, ptr_ab_gap], dim=-1).to(q_ctx.dtype),
            ]
        else:
            none_parts = [
                q_ctx,
                c_att,
                torch.stack([c_lse / 5.0, c_top1 / 5.0, ptr_a_p, ptr_b_p, ptr_ab_gap], dim=-1).to(q_ctx.dtype),
            ]
        none_logit = self.none_head(torch.cat(none_parts, dim=-1))
        slot_logits = torch.cat([none_logit, cand_flat], dim=1)

        slot_margin = (c_lse - none_logit.squeeze(-1).float()).clamp(-15.0, 15.0)
        bin_scalars = torch.stack(
            [
                slot_margin / 5.0,
                c_lse / 5.0,
                c_top1 / 5.0,
                p_gap / 5.0,
                ptr_a_p,
                ptr_b_p,
                ptr_ab_gap,
            ],
            dim=-1,
        ).to(q_ctx.dtype)
        bin_parts = [q_ctx, c_att, c_phys, bin_scalars] if self._phys_skip_dim > 0 else [q_ctx, c_att, bin_scalars]
        pass_logit = self.binary_head(torch.cat(bin_parts, dim=-1)).squeeze(-1)
        return {
            "slot_logits": slot_logits,
            "pass_logit": pass_logit,
        }


def load_all_pass_heads(
    checkpoints: Sequence[Path],
    device: str | torch.device = "cpu",
) -> list[AllPassRefiner]:
    """Load an ensemble of AllPassRefiner checkpoints (casting fp16 to fp32)."""
    from deephockeyvision.model_io import load_checkpoint

    dev = torch.device(device) if isinstance(device, str) else device
    heads: list[AllPassRefiner] = []
    for p in checkpoints:
        p = Path(p)
        if not p.is_file():
            continue
        raw = load_checkpoint(p, map_location=dev)
        cfg = AllPassHeadConfig(**raw["config"])
        m = AllPassRefiner(cfg).to(dev)
        sd = {k: (v.float() if v.dtype == torch.float16 else v) for k, v in raw["state_dict"].items()}
        m.load_state_dict(sd, strict=True)
        m.eval()
        heads.append(m)
    return heads


def pack_all_pass_checkpoint(
    src_state_dict: dict[str, torch.Tensor],
    cfg: AllPassHeadConfig,
    dst_path: Path,
    *,
    prop_cfg: AllPassProposalConfig | None = None,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Pack an AllPassRefiner checkpoint in compact fp16 format."""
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
    if prop_cfg is not None:
        payload["proposal_config"] = prop_cfg.to_dict()
    if meta:
        payload["meta"] = meta
    torch.save(payload, dst_path)
    return dst_path


@torch.no_grad()
def infer_all_pass_heads_batch(
    heads: Sequence[AllPassRefiner],
    x_time_b: np.ndarray,
    x_cand_b: np.ndarray,
    cand_valid_b: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run batched ensemble inference over ``B`` candidate reception proposals.

    Returns ``(slot_probs, bin_probs)`` with shapes ``(B, 1 + W * K)`` and ``(B,)``.
    """
    B = int(x_time_b.shape[0])
    W, K = int(cand_valid_b.shape[1]), int(cand_valid_b.shape[2])
    if B == 0 or not heads:
        return np.zeros((B, 1 + W * K), dtype=np.float32), np.zeros((B,), dtype=np.float32)

    xt = torch.from_numpy(np.array(x_time_b, dtype=np.float32, copy=True)).to(device)
    xc = torch.from_numpy(np.array(x_cand_b, dtype=np.float32, copy=True)).to(device)
    cv = torch.from_numpy(np.array(cand_valid_b, dtype=bool, copy=True)).to(device)

    slot_sum = None
    bin_sum = None
    for hd in heads:
        out = hd(xt, xc, cv)
        sp = torch.softmax(out["slot_logits"].float(), dim=-1).cpu().numpy()
        bp = torch.sigmoid(out["pass_logit"].float()).cpu().numpy()
        slot_sum = sp if slot_sum is None else (slot_sum + sp)
        bin_sum = bp if bin_sum is None else (bin_sum + bp)

    inv = 1.0 / float(len(heads))
    assert slot_sum is not None and bin_sum is not None
    return (slot_sum * inv).astype(np.float32), (bin_sum * inv).astype(np.float32)


@torch.no_grad()
def decode_window_passes_refined(
    models: Sequence[EntityPuckTransformer],
    out_list: Sequence[dict[str, torch.Tensor]],
    all_pass_heads: Sequence[AllPassRefiner],
    win: dict[str, Any],
    own_probs: np.ndarray,
    rel_probs: np.ndarray,
    rec_probs: np.ndarray,
    stick_off: np.ndarray,
    times: np.ndarray,
    device: torch.device,
    *,
    free_grid_probs: np.ndarray | None = None,
    ctrl_probs: np.ndarray | None = None,
    to_probs: np.ndarray | None = None,
    traj3d_30hz: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None = None,
    prop_cfg: AllPassProposalConfig = DEFAULT_ALL_PASS_PROP_CFG,
    head_cfg: AllPassHeadConfig | None = None,
    keep_lo_local: int = 0,
    keep_hi_local: int | None = None,
    global_frame_offset: int = 0,
) -> list[dict[str, Any]]:
    """Decode all-play passes in one window/tile using ``AllPassRefiner``.

    Runs one batched frozen ``score_pass_queries`` call per backbone model and
    one batched ``AllPassRefiner`` forward pass across all candidate reception
    proposals in the tile, keeping passes whose reception index lies in
    ``[keep_lo_local, keep_hi_local)``.
    """
    T = int(win["T"])
    k_act = int(win["K_act"])
    if T < 2 or k_act <= 0 or not models or not out_list or not all_pass_heads:
        return []

    k_hi = T if keep_hi_local is None else min(T, int(keep_hi_local))
    k_lo = max(0, int(keep_lo_local))
    if k_lo >= k_hi:
        return []

    hcfg = head_cfg or all_pass_heads[0].cfg
    pids: list[str] = list(win["player_ids"])
    pxy: np.ndarray = win["player_xy"]
    pres: np.ndarray = win["player_present"]
    team: np.ndarray = win["player_team"]
    is_g: np.ndarray = win["player_is_goalie"]
    non_bc: np.ndarray = win["non_broadcast"]

    props = propose_all_pass_candidates(
        own_probs,
        rec_probs,
        pres,
        team,
        is_g,
        non_bc,
        pids,
        k_act,
        ctrl_probs=ctrl_probs,
        cfg=prop_cfg,
    )
    props = [(tp, rs, sb) for tp, rs, sb in props if k_lo <= tp < k_hi]
    if not props:
        return []

    # 1. Single batched frozen PassPointerHead forward across all onset queries
    q_set: set[tuple[int, int]] = set()
    for t_prop, r_slot, _sb in props:
        lo_q = max(1, t_prop - prop_cfg.onset_lo)
        hi_q = min(T - 1, t_prop + prop_cfg.onset_hi)
        for tq in range(lo_q, hi_q + 1):
            if bool(pres[tq, r_slot]):
                q_set.add((tq, r_slot))
    if not q_set:
        return []

    q_list = sorted(q_set)
    xy_t = torch.from_numpy(pxy).unsqueeze(0).to(device)
    pm_t = torch.from_numpy(pres).unsqueeze(0).to(device)
    tm_t = torch.from_numpy(team).long().unsqueeze(0).to(device)
    queries = torch.tensor([[0, tq, rs] for tq, rs in q_list], dtype=torch.long, device=device)

    need_diff = any(bool(hd.cfg.use_ptr_input) for hd in all_pass_heads)
    prob_sum: np.ndarray | None = None
    diff_sum: np.ndarray | None = None
    n_valid = 0
    n_diff = 0
    for m, out in zip(models, out_list):
        logits, valid_full = m.score_pass_queries(out, xy_t, pm_t, tm_t, queries, blend_stage1=True)
        if logits.shape[0] == 0:
            continue
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        has_any = valid_full[:, 1:].any(dim=-1).cpu().numpy()
        probs[~has_any, 0] = 1.0
        probs[~has_any, 1:] = 0.0
        prob_sum = probs if prob_sum is None else (prob_sum + probs)
        n_valid += 1
        if need_diff and "stage1" in out:
            l2, _ = m.score_pass_queries(out, xy_t, pm_t, tm_t, queries, blend_stage1=False)
            l1, _ = m.score_pass_queries(out["stage1"], xy_t, pm_t, tm_t, queries, blend_stage1=False)
            d12 = np.abs(
                torch.softmax(l2.float(), dim=-1).cpu().numpy()
                - torch.softmax(l1.float(), dim=-1).cpu().numpy()
            )
            diff_sum = d12 if diff_sum is None else (diff_sum + d12)
            n_diff += 1
    if n_valid == 0 or prob_sum is None:
        return []

    probs_avg = (prob_sum / float(n_valid)).astype(np.float32)
    ptr_map: dict[tuple[int, int], np.ndarray] = {q_key: probs_avg[idx] for idx, q_key in enumerate(q_list)}
    diff_map: dict[tuple[int, int], np.ndarray] = (
        {q_key: (diff_sum[idx] / float(n_diff)).astype(np.float32) for idx, q_key in enumerate(q_list)}
        if (diff_sum is not None and n_diff > 0)
        else {}
    )

    # 2. Vectorized per-tile cache + per-proposal feature extraction
    cache = build_allpass_tile_cache(
        player_xy=pxy,
        player_present=pres,
        player_team=team,
        player_is_goalie=is_g,
        non_broadcast=non_bc,
        video_times=times,
        own_probs=own_probs,
        rel_probs=rel_probs,
        rec_probs=rec_probs,
        stick_off=stick_off,
        player_ids=pids,
        k_act=k_act,
        free_grid_probs=free_grid_probs,
        ctrl_probs=ctrl_probs,
        to_probs=to_probs,
        traj3d_30hz=traj3d_30hz,
        puck_xy_10hz=win.get("raw_puck_xy"),
        puck_state_10hz=win.get("raw_puck_state"),
    )

    xt_list: list[np.ndarray] = []
    xc_list: list[np.ndarray] = []
    cv_list: list[np.ndarray] = []
    meta_list: list[dict[str, Any]] = []

    for t_prop, r_slot, src_bits in props:
        r_team_i = int(team[r_slot])
        if r_team_i not in (0, 1):
            continue
        lo_q = max(1, t_prop - prop_cfg.onset_lo)
        hi_q = min(T - 1, t_prop + prop_cfg.onset_hi)
        best_q = t_prop
        best_pp = -1.0
        best_probs: np.ndarray | None = None
        for tq in range(lo_q, hi_q + 1):
            pv = ptr_map.get((tq, r_slot))
            if pv is None:
                continue
            pp = float(1.0 - pv[0])
            if pp > best_pp:
                best_pp = pp
                best_q = tq
                best_probs = pv
        if best_probs is None:
            continue
        anchor_probs = ptr_map.get((t_prop, r_slot), best_probs)
        diff_probs = diff_map.get((t_prop, r_slot))

        qf = extract_allpass_proposal_features(
            cache,
            t_prop=t_prop,
            rec_slot=r_slot,
            src_bits=src_bits,
            ptr_anchor_probs=anchor_probs,
            ptr_best_probs=best_probs,
            ptr_best_tq=best_q,
            ptr_s1_s2_diff=diff_probs,
            lookback=hcfg.lookback,
            post_frames=hcfg.post_frames,
        )
        if not bool(qf["cand_valid"].any()):
            continue
        xt_list.append(qf["x_time"])
        xc_list.append(qf["x_cand"])
        cv_list.append(qf["cand_valid"])
        meta_list.append({
            "t_prop": t_prop,
            "r_slot": r_slot,
            "src_bits": src_bits,
            "r_team": "home" if r_team_i == 0 else "away",
            "ptr_best_grid": qf["ptr_best_grid"],
            "ptr_best_ppass": float(qf["ptr_best_ppass"]),
        })

    if not xt_list:
        return []

    # 3. Single batched GPU forward pass through AllPassRefiner ensemble
    slot_probs_b, bin_probs_b = infer_all_pass_heads_batch(
        all_pass_heads,
        np.stack(xt_list, axis=0),
        np.stack(xc_list, axis=0),
        np.stack(cv_list, axis=0),
        device,
    )

    by_key_slots = cache["by_key_slots"]
    W = int(hcfg.lookback)
    K = int(pxy.shape[1])
    pw = float(hcfg.ptr_weight)
    blend = float(hcfg.binary_blend)
    thresh = float(hcfg.pass_thresh)
    thresh_rec_only = (
        float(hcfg.pass_thresh_rec_only)
        if hcfg.pass_thresh_rec_only is not None
        else thresh
    )

    cands: list[dict[str, Any]] = []
    for idx_m, m_info in enumerate(meta_list):
        t_prop = int(m_info["t_prop"])
        r_slot = int(m_info["r_slot"])
        r_team = str(m_info["r_team"])
        r_pid = str(pids[r_slot]) if pids[r_slot] else ""
        sb_m = int(m_info["src_bits"])
        eff_thresh = thresh_rec_only if sb_m == 4 else thresh

        sp = slot_probs_b[idx_m]
        bp = float(bin_probs_b[idx_m])
        slot_pp = float(1.0 - sp[0])
        p_ref = (1.0 - blend) * slot_pp + blend * bp
        grid = sp[1:].reshape(W, K).copy()

        if pw > 0.0:
            p_ptr = float(m_info["ptr_best_ppass"])
            pass_prob = (1.0 - pw) * p_ref + pw * p_ptr
            grid = (1.0 - pw) * grid + pw * m_info["ptr_best_grid"]
        else:
            pass_prob = p_ref

        if pass_prob < eff_thresh:
            continue

        # Mask out self-player_id and invalid slots
        cv_m = cv_list[idx_m]
        grid = np.where(cv_m, grid, 0.0)
        for k in range(k_act):
            if k == r_slot or (r_pid and str(pids[k]) == r_pid):
                grid[:, k] = 0.0

        eff_grid_sum = float(grid.sum())
        if eff_grid_sum <= 1e-6:
            continue

        # Pool passer probability mass across duplicate player_id tracklets
        cand_keys = [ky for ky, ks in by_key_slots.items() if float(grid[:, ks].sum()) > 1e-6]
        if not cand_keys:
            continue
        best_key = max(cand_keys, key=lambda ky: float(grid[:, by_key_slots[ky]].sum()))
        ks = by_key_slots[best_key]
        sub = grid[:, ks]
        passer_mass = float(sub.sum())
        flat_idx = int(np.argmax(sub))
        dt_idx = flat_idx // len(ks)
        p_slot = ks[flat_idx % len(ks)]
        peak_prob = float(sub[dt_idx, flat_idx % len(ks)])

        i_rel = t_prop - (dt_idx + 1)
        i_rec = t_prop
        if i_rel < 0 or i_rel >= i_rec:
            continue
        if bool(non_bc[i_rel]) or bool(non_bc[i_rec]):
            continue
        if not bool(pres[i_rel, p_slot]) or not bool(pres[i_rec, r_slot]):
            continue

        t_rel = float(times[i_rel])
        t_rec = float(times[i_rec])
        flight_s = t_rec - t_rel
        if not (hcfg.min_flight_s - 1e-6 <= flight_s <= hcfg.max_flight_s + 1e-6):
            continue

        ox, oy = float(pxy[i_rel, p_slot, 0]), float(pxy[i_rel, p_slot, 1])
        dx_p, dy_p = float(pxy[i_rec, r_slot, 0]), float(pxy[i_rec, r_slot, 1])
        dist_in = math.hypot(dx_p - ox, dy_p - oy)
        if dist_in < hcfg.min_dist_in:
            continue
        if dist_in / max(flight_s, 0.1) > hcfg.max_speed_in_s:
            continue

        dy = abs(dy_p - oy)
        in_oz = (
            (ox <= BLUE_LINE_LEFT_IN and dx_p <= BLUE_LINE_LEFT_IN)
            or (ox >= BLUE_LINE_RIGHT_IN and dx_p >= BLUE_LINE_RIGHT_IN)
        )
        crosses_rr = in_oz and ((oy - CENTER_Y_IN) * (dy_p - CENTER_Y_IN) < 0)

        r_slots = by_key_slots.get(_canonical_key(pids[r_slot], r_slot), [r_slot])
        hold_f = 1
        for tt in range(i_rec + 1, T):
            p_hold = sum(float(own_probs[tt, 1 + k]) for k in r_slots if bool(pres[tt, k]))
            if p_hold >= 0.35:
                hold_f += 1
            else:
                break

        sb = int(m_info["src_bits"])
        src_name = "stint" if (sb & 1) else ("ctrl" if (sb & 2) else "rec")

        cands.append({
            "passer_id": str(pids[p_slot]) if pids[p_slot] else f"trk_slot{p_slot}",
            "receiver_id": str(pids[r_slot]) if pids[r_slot] else f"trk_slot{r_slot}",
            "team": r_team,
            "i_release": int(global_frame_offset + i_rel),
            "i_receive": int(global_frame_offset + i_rec),
            "t_release": round(t_rel, 3),
            "t_receive": round(t_rec, 3),
            "origin_player_xy": [round(ox, 1), round(oy, 1)],
            "dest_player_xy": [round(dx_p, 1), round(dy_p, 1)],
            "flight_s": round(flight_s, 3),
            "dist_in": round(dist_in, 1),
            "lateral_dy_in": round(dy, 1),
            "crosses_royal_road": bool(crosses_rr),
            "is_cross_ice": bool(crosses_rr or dy >= CROSS_ICE_DY_IN),
            "receiver_hold_s": round(hold_f * 0.1, 3),
            "is_one_timer_recv": bool(hold_f <= 3),
            "pass_prob": round(float(pass_prob), 4),
            "refiner_slot_prob": round(float(slot_pp), 4),
            "refiner_bin_prob": round(float(bp), 4),
            "passer_mass": round(float(passer_mass), 4),
            "pointer_peak_prob": round(float(peak_prob), 4),
            "proposal_source": src_name,
        })

    return nms_passes(cands, nms_tol_s=hcfg.nms_tol_s, nms_same_recv_s=hcfg.nms_same_recv_s)
