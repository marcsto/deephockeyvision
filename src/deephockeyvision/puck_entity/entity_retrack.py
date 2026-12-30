"""Entity-guided Pass-2 30 Hz puck re-tracking.

Uses the learned 2D spatial puck posterior (``free_grid_probs``, optionally
sharpened with continuous-space carried-stick density from ``own_probs`` +
``stick_offset``, velocity-advected 10 Hz -> 30 Hz grid interpolation, and
ballistic pass corridors between consecutive carriers) produced by
``EntityPuckTransformer`` to Bayesian-reweight raw 30 Hz puck-detector
candidates across the extracted top-K pool (e.g. K=15..50) before running
``tracking.puck_track.track_clip``.

The module performs a pure CPU pass over already-extracted candidates and
already-computed entity posteriors (zero extra video decode or GPU inference).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter

from deephockeyvision.tracking.puck_track import (
    PuckCandidateObs,
    PuckTrackConfig,
    PuckTrackFrame,
    PuckTrackResult,
    track_clip,
)

RINK_LENGTH_IN = 2400.0
RINK_WIDTH_IN = 1020.0
RINK_AREA_IN2 = RINK_LENGTH_IN * RINK_WIDTH_IN

# Promoted default (2026-12-15, Tier A auto-promote).
# Set HOCKEYVISION_RETRACK_STATIC_JUMP_GUARD=0 to roll back bit-identically.
DEFAULT_RETRACK_STATIC_JUMP_GUARD: bool = True

# Entity-consistent 30 Hz false-lock guard (peak-relative skirt suppression,
# on-peak faint-puck rescue, entity-consistent coast gate, and dangling weak-tail trim).
# Set HOCKEYVISION_RETRACK_ENTITY_LOCK_GUARD=0 to roll back bit-identically.
DEFAULT_RETRACK_ENTITY_LOCK_GUARD: bool = True


def retrack_static_jump_guard_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether the 30 Hz static-mark inter-segment teleport guard is enabled."""
    if explicit is not None:
        return bool(explicit)
    env = os.environ.get("HOCKEYVISION_RETRACK_STATIC_JUMP_GUARD")
    if env is not None and env.strip() != "":
        return env.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_RETRACK_STATIC_JUMP_GUARD)


def retrack_entity_lock_guard_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether the 30 Hz entity-consistent false-lock guard is enabled."""
    if explicit is not None:
        return bool(explicit)
    env = os.environ.get("HOCKEYVISION_RETRACK_ENTITY_LOCK_GUARD")
    if env is not None and env.strip() != "":
        return env.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_RETRACK_ENTITY_LOCK_GUARD)


@dataclass(frozen=True)
class EntityRetrackConfig:
    """Parameters for Bayesian entity-guided 30 Hz candidate re-scoring & tracking."""

    # Candidate pool expansion (already saved in puck_candidates/*.json up to K=50)
    cand_pool_k: int = 15                 # inspect up to top-K raw detector peaks per frame
    raw_min_score: float = 0.02           # raw floor before entity Bayesian boost
    track_k: int = 6                      # top candidates by s_eff passed to Viterbi DP
    keep_raw_top: int = 2                 # always retain top raw peaks >= raw_preserve_score
    raw_preserve_score: float = 0.25

    # Spatial posterior preprocessing on the (34, 80) 30-in rink grid
    grid_smooth_sigma_cells: float = 0.20  # mild Gaussian smoothing for sub-cell alignment
    advect_interp: bool = True             # optimal-transport peak-advected 10 Hz -> 30 Hz interpolation
    advect_min_conf: float = 0.35          # require confident endpoints to advect
    advect_max_speed_in_s: float = 2400.0  # physical speed cap on advection displacement

    # Grid-level carried-stick blend (legacy) and continuous-inch carried-stick fusion
    stick_blend_weight: float = 0.0
    stick_sigma_in: float = 22.0
    stick_min_own_prob: float = 0.45
    continuous_stick_weight: float = 0.40  # continuous-space (zero 30-in quantization) stick Gaussian
    continuous_stick_sigma_in: float = 20.0
    continuous_stick_min_prob: float = 0.08

    # Continuous-space ballistic pass corridor between consecutive carriers
    pass_corridor_weight: float = 0.0
    pass_corridor_sigma_in: float = 34.0
    pass_corridor_own_thresh: float = 0.55
    pass_corridor_max_gap_sec: float = 1.50
    pass_corridor_max_speed_in_s: float = 1800.0

    # Bayesian log-odds update:
    #   logit(s_eff) = logit(s_raw) + alpha_pos * max(0, log_lr) + alpha_neg * min(0, log_lr)
    # where log_lr = clip(log(R_total / ref_ratio), -neg_cap, +pos_cap)
    # scaled by frame posterior confidence when conf_power > 0.
    ref_ratio: float = 48.0               # neutral density ratio (p / uniform)
    alpha_pos: float = 0.65               # boost strength inside entity support
    alpha_neg: float = 1.55               # suppression strength outside entity support
    pos_cap: float = 3.2                  # max positive log-ratio nats
    neg_cap: float = 4.0                  # max negative log-ratio nats
    conf_power: float = 0.5               # scale suppression by (puck_conf ** conf_power)
    min_raw_for_boost: float = 0.001      # don't boost ultra-tiny numerical zeros
    high_raw_protect_score: float = 0.65  # damp negative penalty for very strong raw detections
    high_raw_neg_scale: float = 0.35

    # Post-smoothing entity consistency gate on coasted frames
    coast_entity_gate: bool = True
    coast_suppress_max_ratio: float = 1.0     # suppress coasted frame if R_total < this...
    coast_suppress_min_conf: float = 0.65     # ...and entity posterior is confident
    coast_keep_min_ratio: float = 80.0        # relax coast sigma cut only when strongly on-peak
    coast_keep_max_sigma_in: float = 15.0

    # Optional DP config overrides (None = keep production PuckTrackConfig values)
    dp_min_score: float | None = None
    dp_min_mean_score: float | None = None
    dp_birth_cost: float | None = None
    dp_min_support: int | None = None

    # Post-retrack static-mark inter-segment teleport suppression
    # (None resolves via HOCKEYVISION_RETRACK_STATIC_JUMP_GUARD / DEFAULT_RETRACK_STATIC_JUMP_GUARD).
    static_jump_guard: bool | None = None
    static_jump_min_frames: int = 15
    static_jump_min_span_sec: float = 1.2
    static_jump_max_p90_radius_in: float = 24.0
    static_jump_max_median_step_in: float = 5.0
    static_jump_max_gap_sec: float = 0.25
    static_jump_min_dist_in: float = 400.0

    # Entity-consistent 30 Hz false-lock guard
    # (None resolves via HOCKEYVISION_RETRACK_ENTITY_LOCK_GUARD / DEFAULT_RETRACK_ENTITY_LOCK_GUARD).
    entity_lock_guard: bool | None = None
    skirt_ref_beta: float = 0.60            # peak-relative negative ref: max(ref_ratio, beta * grid_pk_ratio * conf_scale)
    skirt_protect_raw_min: float = 0.15     # protect crisp airborne pucks (>=0.15) in the R>=ref_ratio halo for Traj3D
    peak_boost_min_rel_ratio: float = 0.85  # ratio / grid_pk_ratio bar for on-peak faint-puck rescue
    peak_boost_alpha_pos: float = 0.95      # positive boost slope right on the entity peak
    peak_boost_pos_cap: float = 3.8         # positive log-ratio cap right on the entity peak
    peak_boost_min_raw: float = 0.05        # minimum raw detector score for enhanced on-peak boost
    coast_rel_min_ratio: float = 0.38       # suppress coasted frame when conf>=min_conf and ratio/grid_pk_ratio < this
    coast_hi_sigma_in: float = 20.0         # elevated smoother sigma threshold for stricter entity alignment
    coast_hi_sigma_min_rel_ratio: float = 0.68
    coast_hard_max_sigma_in: float = 30.0   # blind long-gap coast uncertainty ceiling (except fast on-peak flights)
    coast_hard_protect_grid_rel: float = 0.70      # pure free-grid ratio/peak needed to protect fast >30 in coasting
    coast_hard_protect_min_speed_in_s: float = 120.0  # minimum speed (in/s) for fast on-peak coast survival
    coast_abs_max_sigma_in: float = 45.0    # unconditional ceiling on coast uncertainty
    coast_rel_min_conf: float = 0.60
    weak_tail_anchor_raw_min: float = 0.12  # raw score required for a tracked segment anchor
    weak_tail_max_raw: float = 0.10         # all tracked frames in a dangling tail must lie below this
    weak_tail_min_span_sec: float = 0.45    # minimum time span of a dangling weak coast-tail suffix/prefix
    weak_tail_min_coasted: int = 8          # minimum coasted frames inside the dangling tail
    weak_tail_max_tracked: int = 5          # maximum weak tracked frames inside the dangling tail


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def prepare_entity_grids(
    free_grid_probs: np.ndarray,
    *,
    cfg: EntityRetrackConfig,
    own_probs: np.ndarray | None = None,
    stick_off: np.ndarray | None = None,
    player_xy: np.ndarray | None = None,
    player_present: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prepare smoothed 2D entity posterior grids (T, H, W), confidence (T,), and peaks (T, 2).

    Returns
    -------
    grids : float32 (T, H, W), each frame sums to 1.0
    confs : float32 (T,), mass within ~75 in (5x5 neighborhood) of the MAP peak
    peaks : float32 (T, 2), sub-cell refined (x_in, y_in) peak location per frame
    """
    fg = np.asarray(free_grid_probs, dtype=np.float32)
    T, H, W = fg.shape
    grids = np.empty((T, H, W), dtype=np.float32)
    confs = np.empty((T,), dtype=np.float32)
    peaks = np.empty((T, 2), dtype=np.float32)

    cell_x = RINK_LENGTH_IN / W
    cell_y = RINK_WIDTH_IN / H
    xs_c = (np.arange(W, dtype=np.float32) + 0.5) * cell_x
    ys_c = (np.arange(H, dtype=np.float32) + 0.5) * cell_y

    use_stick = (
        cfg.stick_blend_weight > 0.0
        and own_probs is not None
        and stick_off is not None
        and player_xy is not None
        and player_present is not None
    )
    inv2_s = -0.5 / max(1.0, cfg.stick_sigma_in * cfg.stick_sigma_in)

    for t in range(T):
        g = np.maximum(fg[t], 0.0)
        s = float(g.sum())
        if s > 0.0 and math.isfinite(s):
            g = g / s
        else:
            g = np.full((H, W), 1.0 / (H * W), dtype=np.float32)

        if use_stick:
            op_t = own_probs[t]
            best_k = int(np.argmax(op_t[1:]))
            best_p = float(op_t[1 + best_k])
            if best_p >= cfg.stick_min_own_prob and bool(player_present[t, best_k]):
                sx = float(player_xy[t, best_k, 0] + stick_off[t, best_k, 0])
                sy = float(player_xy[t, best_k, 1] + stick_off[t, best_k, 1])
                gx = np.exp(((xs_c - sx) ** 2) * inv2_s)
                gy = np.exp(((ys_c - sy) ** 2) * inv2_s)
                gs = np.outer(gy, gx).astype(np.float32)
                gs_s = float(gs.sum())
                if gs_s > 0.0:
                    gs /= gs_s
                    w_s = float(cfg.stick_blend_weight) * min(1.0, best_p)
                    g = (1.0 - w_s) * g + w_s * gs

        if cfg.grid_smooth_sigma_cells > 0.0:
            g = gaussian_filter(g, sigma=cfg.grid_smooth_sigma_cells, mode="nearest")
            gs2 = float(g.sum())
            if gs2 > 0.0:
                g = g / gs2

        grids[t] = g
        flat_pk = int(np.argmax(g))
        py, px = divmod(flat_pk, W)
        y0, y1 = max(0, py - 2), min(H, py + 3)
        x0, x1 = max(0, px - 2), min(W, px + 3)
        confs[t] = float(g[y0:y1, x0:x1].sum())

        # Local 3x3 center-of-mass peak refinement for smooth advection vectors
        ly0, ly1 = max(0, py - 1), min(H, py + 2)
        lx0, lx1 = max(0, px - 1), min(W, px + 2)
        patch = g[ly0:ly1, lx0:lx1]
        ps = float(patch.sum())
        if ps > 0.0:
            peaks[t, 0] = float((patch.sum(axis=0) * xs_c[lx0:lx1]).sum() / ps)
            peaks[t, 1] = float((patch.sum(axis=1) * ys_c[ly0:ly1]).sum() / ps)
        else:
            peaks[t, 0] = float(xs_c[px])
            peaks[t, 1] = float(ys_c[py])

    return grids, confs, peaks


def _build_pass_corridors(
    entity_times: np.ndarray,
    own_probs: np.ndarray,
    stick_off: np.ndarray,
    player_xy: np.ndarray,
    player_present: np.ndarray,
    non_broadcast: np.ndarray | None,
    cfg: EntityRetrackConfig,
) -> list[tuple[float, float, float, float, float, float]]:
    """Build list of ballistic pass corridors (t0, t1, x0, y0, x1, y1) between consecutive carriers."""
    T = len(entity_times)
    anchors: list[tuple[float, int, float, float]] = []
    for t in range(T):
        if non_broadcast is not None and bool(non_broadcast[t]):
            continue
        op = own_probs[t]
        k = int(np.argmax(op[1:]))
        p = float(op[1 + k])
        if p >= cfg.pass_corridor_own_thresh and bool(player_present[t, k]):
            sx = float(player_xy[t, k, 0] + stick_off[t, k, 0])
            sy = float(player_xy[t, k, 1] + stick_off[t, k, 1])
            anchors.append((float(entity_times[t]), k, sx, sy))

    corridors: list[tuple[float, float, float, float, float, float]] = []
    for (ta, ka, xa, ya), (tb, kb, xb, yb) in zip(anchors, anchors[1:]):
        dt = tb - ta
        if dt <= 0.12 or dt > cfg.pass_corridor_max_gap_sec:
            continue
        if ka == kb:
            continue
        dist = math.hypot(xb - xa, yb - ya)
        if dist < 36.0 or (dist / dt) > cfg.pass_corridor_max_speed_in_s:
            continue
        corridors.append((ta, tb, xa, ya, xb, yb))
    return corridors


def _eval_grid_bilinear(grid: np.ndarray, x_in: float, y_in: float) -> float:
    H, W = grid.shape
    cx = float(np.clip(x_in / (RINK_LENGTH_IN / W) - 0.5, 0.0, W - 1.0))
    cy = float(np.clip(y_in / (RINK_WIDTH_IN / H) - 0.5, 0.0, H - 1.0))
    x0 = int(cx)
    y0 = int(cy)
    x1 = min(W - 1, x0 + 1)
    y1 = min(H - 1, y0 + 1)
    wx = cx - x0
    wy = cy - y0
    return float(
        (1.0 - wy) * ((1.0 - wx) * grid[y0, x0] + wx * grid[y0, x1])
        + wy * ((1.0 - wx) * grid[y1, x0] + wx * grid[y1, x1])
    )


class _EntityPosteriorEvaluator:
    """Fast per-frame evaluator of R_total(x, y, t) = P_entity(x, y | t) / uniform."""

    def __init__(
        self,
        entity_times: np.ndarray,
        grids: np.ndarray,
        confs: np.ndarray,
        peaks: np.ndarray,
        *,
        cfg: EntityRetrackConfig,
        own_probs: np.ndarray | None = None,
        stick_off: np.ndarray | None = None,
        player_xy: np.ndarray | None = None,
        player_present: np.ndarray | None = None,
        rink_sticks_per_frame: Sequence[Sequence[tuple[int, float, float, float]]] | None = None,
        non_broadcast: np.ndarray | None = None,
    ) -> None:
        self.ts = np.asarray(entity_times, dtype=np.float64)
        self.grids = grids
        self.confs = confs
        self.peaks = peaks
        self.cfg = cfg
        self.nb = non_broadcast
        self.H, self.W = grids.shape[1], grids.shape[2]
        self.unif = 1.0 / float(self.H * self.W)
        # Pure grid peak density ratio per 10 Hz frame (unaffected by sharp continuous-stick spikes)
        self.grid_peak_ratios = (
            np.max(grids, axis=(1, 2)).astype(np.float64) / self.unif
            if grids.shape[0] > 0
            else np.zeros((0,), dtype=np.float64)
        )

        self.rink_sticks = rink_sticks_per_frame
        self.use_cstick = cfg.continuous_stick_weight > 0.0 and (
            rink_sticks_per_frame is not None
            or (
                own_probs is not None
                and stick_off is not None
                and player_xy is not None
                and player_present is not None
            )
        )
        self.own_probs = own_probs
        self.stick_off = stick_off
        self.player_xy = player_xy
        self.player_present = player_present
        self.cstick_norm = RINK_AREA_IN2 / (2.0 * math.pi * max(1.0, cfg.continuous_stick_sigma_in) ** 2)
        self.cstick_inv2 = -0.5 / (max(1.0, cfg.continuous_stick_sigma_in) ** 2)

        self.corridors: list[tuple[float, float, float, float, float, float]] = []
        if (
            cfg.pass_corridor_weight > 0.0
            and own_probs is not None
            and stick_off is not None
            and player_xy is not None
            and player_present is not None
        ):
            self.corridors = _build_pass_corridors(
                self.ts, own_probs, stick_off, player_xy, player_present, non_broadcast, cfg
            )
        self.corr_norm = RINK_AREA_IN2 / (2.0 * math.pi * max(1.0, cfg.pass_corridor_sigma_in) ** 2)
        self.corr_inv2 = -0.5 / (max(1.0, cfg.pass_corridor_sigma_in) ** 2)

    def frame_context(self, t_sec: float, max_time_gap_sec: float = 0.35) -> dict[str, Any] | None:
        T = len(self.ts)
        if T == 0:
            return None
        if t_sec < float(self.ts[0]) - max_time_gap_sec or t_sec > float(self.ts[-1]) + max_time_gap_sec:
            return None

        idx = int(np.searchsorted(self.ts, t_sec))
        if idx <= 0:
            if self.nb is not None and bool(self.nb[0]):
                return None
            i0, i1, w = 0, 0, 0.0
        elif idx >= T:
            if self.nb is not None and bool(self.nb[T - 1]):
                return None
            i0, i1, w = T - 1, T - 1, 0.0
        else:
            t0, t1 = float(self.ts[idx - 1]), float(self.ts[idx])
            nb0 = bool(self.nb[idx - 1]) if self.nb is not None else False
            nb1 = bool(self.nb[idx]) if self.nb is not None else False
            if nb0 and nb1:
                return None
            if nb0:
                if abs(t1 - t_sec) > max_time_gap_sec:
                    return None
                i0, i1, w = idx, idx, 0.0
            elif nb1:
                if abs(t_sec - t0) > max_time_gap_sec:
                    return None
                i0, i1, w = idx - 1, idx - 1, 0.0
            elif t1 - t0 > 2.0 * max_time_gap_sec:
                if abs(t_sec - t0) <= max_time_gap_sec:
                    i0, i1, w = idx - 1, idx - 1, 0.0
                elif abs(t1 - t_sec) <= max_time_gap_sec:
                    i0, i1, w = idx, idx, 0.0
                else:
                    return None
            else:
                i0, i1 = idx - 1, idx
                w = (t_sec - t0) / max(1e-6, t1 - t0)

        conf = (1.0 - w) * float(self.confs[i0]) + w * float(self.confs[i1])
        # Advection displacement between i0 and i1 (optimal-transport peak shift)
        dx = dy = 0.0
        do_adv = False
        if self.cfg.advect_interp and i0 != i1:
            dt = float(self.ts[i1] - self.ts[i0])
            if (
                float(self.confs[i0]) >= self.cfg.advect_min_conf
                and float(self.confs[i1]) >= self.cfg.advect_min_conf
                and dt > 1e-4
            ):
                cand_dx = float(self.peaks[i1, 0] - self.peaks[i0, 0])
                cand_dy = float(self.peaks[i1, 1] - self.peaks[i0, 1])
                if math.hypot(cand_dx, cand_dy) <= self.cfg.advect_max_speed_in_s * dt:
                    dx, dy = cand_dx, cand_dy
                    do_adv = True

        # Continuous carried-stick components at t_sec
        sticks: list[tuple[float, float, float]] = []
        p_owned = 0.0
        if self.use_cstick and self.rink_sticks is not None:
            m0 = {tid: (p, sx, sy) for tid, p, sx, sy in self.rink_sticks[i0]}
            m1 = {tid: (p, sx, sy) for tid, p, sx, sy in self.rink_sticks[i1]} if i1 != i0 else m0
            for tid in (set(m0) | set(m1)):
                v0 = m0.get(tid)
                v1 = m1.get(tid)
                if v0 is not None and v1 is not None:
                    pk = (1.0 - w) * v0[0] + w * v1[0]
                    sx = (1.0 - w) * v0[1] + w * v1[1]
                    sy = (1.0 - w) * v0[2] + w * v1[2]
                elif v0 is not None:
                    pk = (1.0 - w) * v0[0]
                    sx, sy = v0[1], v0[2]
                else:
                    assert v1 is not None
                    pk = w * v1[0]
                    sx, sy = v1[1], v1[2]
                if pk >= self.cfg.continuous_stick_min_prob:
                    sticks.append((pk, sx, sy))
                    p_owned += pk
        elif self.use_cstick:
            assert self.own_probs is not None and self.stick_off is not None
            assert self.player_xy is not None and self.player_present is not None
            op = (1.0 - w) * self.own_probs[i0].astype(np.float32) + w * self.own_probs[i1].astype(np.float32)
            K = op.shape[0] - 1
            for k in range(K):
                pk = float(op[1 + k])
                if pk < self.cfg.continuous_stick_min_prob:
                    continue
                pr0 = bool(self.player_present[i0, k])
                pr1 = bool(self.player_present[i1, k])
                if pr0 and pr1:
                    sx = (1.0 - w) * float(self.player_xy[i0, k, 0] + self.stick_off[i0, k, 0]) + w * float(self.player_xy[i1, k, 0] + self.stick_off[i1, k, 0])
                    sy = (1.0 - w) * float(self.player_xy[i0, k, 1] + self.stick_off[i0, k, 1]) + w * float(self.player_xy[i1, k, 1] + self.stick_off[i1, k, 1])
                elif pr0:
                    sx = float(self.player_xy[i0, k, 0] + self.stick_off[i0, k, 0])
                    sy = float(self.player_xy[i0, k, 1] + self.stick_off[i0, k, 1])
                elif pr1:
                    sx = float(self.player_xy[i1, k, 0] + self.stick_off[i1, k, 0])
                    sy = float(self.player_xy[i1, k, 1] + self.stick_off[i1, k, 1])
                else:
                    continue
                sticks.append((pk, sx, sy))
                p_owned += pk

        # Active ballistic pass corridor point (if t_sec lies inside one)
        corr_pt: tuple[float, float] | None = None
        if self.corridors:
            for ta, tb, xa, ya, xb, yb in self.corridors:
                if ta < t_sec < tb:
                    u = (t_sec - ta) / max(1e-6, tb - ta)
                    corr_pt = (xa + u * (xb - xa), ya + u * (yb - ya))
                    break

        return {
            "i0": i0,
            "i1": i1,
            "w": w,
            "conf": conf,
            "do_adv": do_adv,
            "dx": dx,
            "dy": dy,
            "sticks": sticks,
            "p_owned": min(1.0, p_owned),
            "corr_pt": corr_pt,
        }

    def _grid_prob_at(self, ctx: dict[str, Any], x_in: float, y_in: float) -> float:
        i0, i1, w = ctx["i0"], ctx["i1"], ctx["w"]
        if i0 == i1:
            return _eval_grid_bilinear(self.grids[i0], x_in, y_in)
        if ctx["do_adv"]:
            dx, dy = ctx["dx"], ctx["dy"]
            p0 = _eval_grid_bilinear(self.grids[i0], x_in - w * dx, y_in - w * dy)
            p1 = _eval_grid_bilinear(self.grids[i1], x_in + (1.0 - w) * dx, y_in + (1.0 - w) * dy)
            return (1.0 - w) * p0 + w * p1
        p0 = _eval_grid_bilinear(self.grids[i0], x_in, y_in)
        p1 = _eval_grid_bilinear(self.grids[i1], x_in, y_in)
        return (1.0 - w) * p0 + w * p1

    def grid_only_ratio_at(self, ctx: dict[str, Any], x_in: float, y_in: float) -> float:
        """Pure free-grid density ratio ``p_fg / uniform`` without continuous-stick inflation."""
        return max(self._grid_prob_at(ctx, x_in, y_in) / self.unif, 1e-4)

    def ratio_at(self, ctx: dict[str, Any], x_in: float, y_in: float) -> float:
        p_fg = self._grid_prob_at(ctx, x_in, y_in)
        r_total = p_fg / self.unif

        if self.use_cstick and ctx["sticks"]:
            r_stick = 0.0
            for pk, sx, sy in ctx["sticks"]:
                d2 = (x_in - sx) ** 2 + (y_in - sy) ** 2
                if d2 < 25000.0:  # within ~158 in
                    r_stick += pk * self.cstick_norm * math.exp(d2 * self.cstick_inv2)
            w_st = self.cfg.continuous_stick_weight * ctx["p_owned"]
            r_total = (1.0 - w_st) * r_total + w_st * (r_stick / max(1e-4, ctx["p_owned"]))

        if ctx["corr_pt"] is not None and self.cfg.pass_corridor_weight > 0.0:
            cx, cy = ctx["corr_pt"]
            d2 = (x_in - cx) ** 2 + (y_in - cy) ** 2
            if d2 < 40000.0:
                r_corr = self.corr_norm * math.exp(d2 * self.corr_inv2)
                w_c = self.cfg.pass_corridor_weight * (1.0 - ctx["p_owned"])
                r_total = (1.0 - w_c) * r_total + w_c * r_corr

        return max(r_total, 1e-4)

    def grid_peak_ratio(self, ctx: dict[str, Any]) -> float:
        """Pure grid-peak density ratio ``max(free_grid_probs) / uniform`` at ``ctx``."""
        i0, i1, w = ctx["i0"], ctx["i1"], ctx["w"]
        if i0 == i1:
            return max(1e-4, float(self.grid_peak_ratios[i0]))
        return max(
            1e-4,
            (1.0 - w) * float(self.grid_peak_ratios[i0]) + w * float(self.grid_peak_ratios[i1]),
        )


def rescore_candidates_with_entity(
    candidates_per_frame: Sequence[tuple[int, float, Sequence[PuckCandidateObs]]],
    evaluator: _EntityPosteriorEvaluator,
    *,
    cfg: EntityRetrackConfig,
) -> list[tuple[int, float, list[PuckCandidateObs]]]:
    """Re-score & prune 30 Hz puck candidates using EntityPuck's 2D spatial posterior."""
    log_ref = math.log(max(cfg.ref_ratio, 1e-6))
    use_lock_guard = retrack_entity_lock_guard_enabled(cfg.entity_lock_guard)

    out: list[tuple[int, float, list[PuckCandidateObs]]] = []
    for fi, t_sec, cands in candidates_per_frame:
        pool = list(cands[: cfg.cand_pool_k])
        if not pool:
            out.append((int(fi), float(t_sec), []))
            continue

        ctx = evaluator.frame_context(float(t_sec))
        if ctx is None:
            out.append((int(fi), float(t_sec), pool[: min(5, len(pool))]))
            continue

        conf = float(ctx["conf"])
        conf_scale = (max(0.0, min(1.0, conf)) ** cfg.conf_power) if cfg.conf_power > 0.0 else 1.0
        if use_lock_guard:
            gpkr = evaluator.grid_peak_ratio(ctx)
            eff_ref_neg = max(cfg.ref_ratio, cfg.skirt_ref_beta * gpkr * conf_scale)
            log_ref_neg = math.log(max(eff_ref_neg, 1e-6))
        else:
            gpkr = 1.0
            log_ref_neg = log_ref

        scored: list[tuple[float, int, PuckCandidateObs]] = []
        for rank_idx, c in enumerate(pool):
            s_raw = float(c.score)
            if s_raw < cfg.raw_min_score:
                continue
            ratio = evaluator.ratio_at(ctx, float(c.x_in), float(c.y_in))
            if use_lock_guard:
                log_lr_pos = math.log(ratio) - log_ref
                log_lr_neg = math.log(ratio) - log_ref_neg
                if log_lr_pos < 0.0:
                    neg_mult = cfg.alpha_neg * conf_scale
                    if s_raw >= cfg.high_raw_protect_score:
                        neg_mult *= cfg.high_raw_neg_scale
                    delta = neg_mult * max(log_lr_neg, -cfg.neg_cap)
                elif log_lr_neg < 0.0 and s_raw < cfg.skirt_protect_raw_min:
                    # Only suppress weaker halo false locks (<0.15) inside R>=ref_ratio so
                    # crisp airborne pucks shifted along the camera ray survive for Traj3D.
                    neg_mult = cfg.alpha_neg * conf_scale
                    delta = neg_mult * max(log_lr_neg, -cfg.neg_cap)
                elif log_lr_pos >= 0.0:
                    if (
                        cfg.peak_boost_min_rel_ratio > 0.0
                        and (ratio / gpkr) >= cfg.peak_boost_min_rel_ratio
                        and s_raw >= cfg.peak_boost_min_raw
                    ):
                        delta = cfg.peak_boost_alpha_pos * min(log_lr_pos, cfg.peak_boost_pos_cap)
                    else:
                        delta = cfg.alpha_pos * min(log_lr_pos, cfg.pos_cap)
                    if s_raw < cfg.min_raw_for_boost:
                        delta = 0.0
                else:
                    delta = 0.0
            else:
                log_lr = math.log(ratio) - log_ref
                if log_lr >= 0.0:
                    delta = cfg.alpha_pos * min(log_lr, cfg.pos_cap)
                    if s_raw < cfg.min_raw_for_boost:
                        delta = 0.0
                else:
                    neg_mult = cfg.alpha_neg * conf_scale
                    if s_raw >= cfg.high_raw_protect_score:
                        neg_mult *= cfg.high_raw_neg_scale
                    delta = neg_mult * max(log_lr, -cfg.neg_cap)
            s_eff = _sigmoid(_logit(s_raw) + delta)
            scored.append((s_eff, rank_idx, replace(c, score=s_eff)))

        scored.sort(key=lambda item: item[0], reverse=True)
        chosen: list[PuckCandidateObs] = [item[2] for item in scored[: cfg.track_k]]
        chosen_ranks = {item[1] for item in scored[: cfg.track_k]}

        if cfg.keep_raw_top > 0:
            for item in scored[cfg.track_k :]:
                if item[1] < cfg.keep_raw_top and float(pool[item[1]].score) >= cfg.raw_preserve_score:
                    if item[1] not in chosen_ranks:
                        chosen.append(item[2])
                        chosen_ranks.add(item[1])

        out.append((int(fi), float(t_sec), chosen))
    return out


def retrack_clip_with_entity(
    candidates_per_frame: Sequence[tuple[int, float, Sequence[PuckCandidateObs]]],
    entity_times: np.ndarray,
    free_grid_probs: np.ndarray,
    *,
    base_track_cfg: PuckTrackConfig | None = None,
    retrack_cfg: EntityRetrackConfig | None = None,
    own_probs: np.ndarray | None = None,
    stick_off: np.ndarray | None = None,
    player_xy: np.ndarray | None = None,
    player_present: np.ndarray | None = None,
    rink_sticks_per_frame: Sequence[Sequence[tuple[int, float, float, float]]] | None = None,
    non_broadcast: np.ndarray | None = None,
    blocked_frame_indices: Sequence[int] = (),
) -> PuckTrackResult:
    """Run Pass-2 entity-guided 30 Hz Viterbi tracking + RTS smoothing on one clip."""
    rcfg = retrack_cfg or EntityRetrackConfig()
    tcfg = base_track_cfg or PuckTrackConfig()

    overrides: dict[str, Any] = {}
    if rcfg.dp_min_score is not None:
        overrides["min_score"] = float(rcfg.dp_min_score)
    if rcfg.dp_min_mean_score is not None:
        overrides["min_mean_score"] = float(rcfg.dp_min_mean_score)
    if rcfg.dp_birth_cost is not None:
        overrides["birth_cost"] = float(rcfg.dp_birth_cost)
    if rcfg.dp_min_support is not None:
        overrides["min_support"] = int(rcfg.dp_min_support)
    if rcfg.coast_entity_gate and rcfg.coast_keep_max_sigma_in > tcfg.coast_emission_max_sigma_in:
        overrides["coast_emission_max_sigma_in"] = float(rcfg.coast_keep_max_sigma_in)
    if overrides:
        tcfg = replace(tcfg, **overrides)

    grids, confs, peaks = prepare_entity_grids(
        free_grid_probs,
        cfg=rcfg,
        own_probs=own_probs,
        stick_off=stick_off,
        player_xy=player_xy,
        player_present=player_present,
    )
    evaluator = _EntityPosteriorEvaluator(
        entity_times,
        grids,
        confs,
        peaks,
        cfg=rcfg,
        own_probs=own_probs,
        stick_off=stick_off,
        player_xy=player_xy,
        player_present=player_present,
        rink_sticks_per_frame=rink_sticks_per_frame,
        non_broadcast=non_broadcast,
    )
    rescored = rescore_candidates_with_entity(
        candidates_per_frame,
        evaluator,
        cfg=rcfg,
    )
    result = track_clip(rescored, tcfg, blocked_frame_indices=blocked_frame_indices)
    use_lock_guard = retrack_entity_lock_guard_enabled(rcfg.entity_lock_guard)

    if use_lock_guard and result.frames:
        raw_by_fi = {
            int(fi): list(cands[: rcfg.cand_pool_k])
            for fi, _t_sec, cands in candidates_per_frame
        }
        result.frames = _trim_weak_coast_tails(
            result.frames,
            raw_by_fi,
            anchor_raw_min=rcfg.weak_tail_anchor_raw_min,
            tail_raw_max=rcfg.weak_tail_max_raw,
            min_tail_span_sec=rcfg.weak_tail_min_span_sec,
            min_tail_coasted=rcfg.weak_tail_min_coasted,
            max_tail_tracked=rcfg.weak_tail_max_tracked,
        )

    if rcfg.coast_entity_gate and result.frames:
        orig_sigma_cut = (base_track_cfg or PuckTrackConfig()).coast_emission_max_sigma_in
        kept: list[PuckTrackFrame] = []
        for fr in result.frames:
            if fr.state != "coasted":
                kept.append(fr)
                continue
            if use_lock_guard and fr.sigma_in > rcfg.coast_abs_max_sigma_in:
                continue
            ctx = evaluator.frame_context(float(fr.t_sec))
            if ctx is None:
                if fr.sigma_in <= orig_sigma_cut:
                    kept.append(fr)
                continue
            ratio = evaluator.ratio_at(ctx, float(fr.x_in), float(fr.y_in))
            conf = float(ctx["conf"])
            if conf >= rcfg.coast_suppress_min_conf and ratio < rcfg.coast_suppress_max_ratio:
                continue
            if fr.sigma_in > orig_sigma_cut and ratio < rcfg.coast_keep_min_ratio:
                continue
            if use_lock_guard:
                gpkr = evaluator.grid_peak_ratio(ctx)
                grel = ratio / gpkr
                if fr.sigma_in > rcfg.coast_hard_max_sigma_in:
                    pgrel = evaluator.grid_only_ratio_at(ctx, float(fr.x_in), float(fr.y_in)) / gpkr
                    spd = math.hypot(float(fr.vx_in_s), float(fr.vy_in_s))
                    if (
                        conf < rcfg.coast_rel_min_conf
                        or pgrel < rcfg.coast_hard_protect_grid_rel
                        or spd < rcfg.coast_hard_protect_min_speed_in_s
                    ):
                        continue
                if conf >= rcfg.coast_rel_min_conf:
                    if grel < rcfg.coast_rel_min_ratio:
                        continue
                    if fr.sigma_in > rcfg.coast_hi_sigma_in and grel < rcfg.coast_hi_sigma_min_rel_ratio:
                        continue
            kept.append(fr)
        result.frames = kept

    if retrack_static_jump_guard_enabled(rcfg.static_jump_guard) and result.frames:
        result.frames = _suppress_static_teleport_segments(
            result.frames,
            min_frames=rcfg.static_jump_min_frames,
            min_span_sec=rcfg.static_jump_min_span_sec,
            max_p90_radius_in=rcfg.static_jump_max_p90_radius_in,
            max_median_step_in=rcfg.static_jump_max_median_step_in,
            max_gap_sec=rcfg.static_jump_max_gap_sec,
            min_jump_in=rcfg.static_jump_min_dist_in,
        )

    return result


def _matched_raw_score(
    fr: PuckTrackFrame,
    raw_by_fi: dict[int, list[PuckCandidateObs]],
    max_match_in: float = 24.0,
) -> float:
    """Return raw detector score of the candidate nearest to ``fr``, or 0.0."""
    cands = raw_by_fi.get(int(fr.frame_index))
    if not cands:
        return 0.0
    fx, fy = float(fr.x_in), float(fr.y_in)
    best_d = max_match_in + 1.0
    best_sc = 0.0
    for c in cands:
        d = math.hypot(float(c.x_in) - fx, float(c.y_in) - fy)
        if d < best_d:
            best_d = d
            best_sc = float(c.score)
    return best_sc if best_d <= max_match_in else 0.0


def _trim_weak_coast_tails(
    frames: Sequence[PuckTrackFrame],
    raw_by_fi: dict[int, list[PuckCandidateObs]],
    *,
    anchor_raw_min: float = 0.12,
    tail_raw_max: float = 0.10,
    min_tail_span_sec: float = 0.35,
    min_tail_coasted: int = 4,
    max_tail_tracked: int = 5,
) -> list[PuckTrackFrame]:
    """Trim trailing/leading weak-raw noise suffixes bridged by coasting at segment ends.

    Entity log-odds boosting can lift ultra-weak end-wall/netting noise peaks
    (raw < 0.10) above Viterbi's ``weak_gap_max_score=0.15`` guard, allowing a
    multi-frame coast bridge to attach a short noise tail onto the end of a real
    segment (e.g. 2025021169_seg0024 f242354..f242386). Legitimate visible puck
    tracks either exceed ``tail_raw_max`` or contain continuous tracked frames
    without a ``>=min_tail_coasted`` coast bridge and are untouched.
    """
    if not frames:
        return []
    out: list[PuckTrackFrame] = []
    i = 0
    n = len(frames)
    while i < n:
        sid = frames[i].segment_id
        j = i + 1
        while j < n and frames[j].segment_id == sid and sid is not None:
            j += 1
        seg = list(frames[i:j])
        raws = [_matched_raw_score(f, raw_by_fi) if f.state == "tracked" else -1.0 for f in seg]
        anchors = [k for k, r in enumerate(raws) if r >= anchor_raw_min]
        if anchors:
            last_a = anchors[-1]
            if last_a < len(seg) - 1:
                suf = seg[last_a + 1 :]
                suf_raws = [raws[k] for k in range(last_a + 1, len(seg)) if seg[k].state == "tracked"]
                n_co = sum(1 for f in suf if f.state == "coasted")
                span = float(suf[-1].t_sec) - float(seg[last_a].t_sec)
                if (
                    span >= min_tail_span_sec
                    and n_co >= min_tail_coasted
                    and len(suf_raws) <= max_tail_tracked
                    and all(r < tail_raw_max for r in suf_raws)
                ):
                    seg = seg[: last_a + 1]
                    raws = raws[: last_a + 1]
            first_a = anchors[0]
            if 0 < first_a < len(seg):
                pre = seg[:first_a]
                pre_raws = [raws[k] for k in range(0, first_a) if seg[k].state == "tracked"]
                n_co = sum(1 for f in pre if f.state == "coasted")
                span = float(seg[first_a].t_sec) - float(pre[0].t_sec)
                if (
                    span >= min_tail_span_sec
                    and n_co >= min_tail_coasted
                    and len(pre_raws) <= max_tail_tracked
                    and all(r < tail_raw_max for r in pre_raws)
                ):
                    seg = seg[first_a:]
        out.extend(seg)
        i = j
    return out


def _suppress_static_teleport_segments(
    frames: Sequence[PuckTrackFrame],
    *,
    min_frames: int = 15,
    min_span_sec: float = 1.2,
    max_p90_radius_in: float = 24.0,
    max_median_step_in: float = 5.0,
    max_gap_sec: float = 0.25,
    min_jump_in: float = 400.0,
) -> list[PuckTrackFrame]:
    """Suppress frozen static-mark 30 Hz segments that teleport >min_jump_in across a <=max_gap_sec gap.

    Targets stationary board/ice/graphic locks that break an active track into a
    physically impossible >400 in jump in <=0.25 s while staying frozen within
    max_p90_radius_in for >=min_span_sec (e.g. 2025030127_seg0036 seg 2 & seg 5).
    Legitimate stationary pucks (faceoffs/scrums) never teleport >400 in across
    a <=0.25 s gap and are untouched.
    """
    if not frames:
        return []
    groups: list[tuple[int | None, list[PuckTrackFrame]]] = []
    for fr in frames:
        sid = fr.segment_id
        if groups and groups[-1][0] == sid and sid is not None:
            groups[-1][1].append(fr)
        else:
            groups.append((sid, [fr]))
    if len(groups) < 2:
        return list(frames)

    is_static: list[bool] = []
    for sid, seg_frs in groups:
        if sid is None or len(seg_frs) < min_frames:
            is_static.append(False)
            continue
        span_s = float(seg_frs[-1].t_sec) - float(seg_frs[0].t_sec)
        if span_s < min_span_sec:
            is_static.append(False)
            continue
        xs = np.fromiter((float(f.x_in) for f in seg_frs), dtype=np.float64, count=len(seg_frs))
        ys = np.fromiter((float(f.y_in) for f in seg_frs), dtype=np.float64, count=len(seg_frs))
        mx = float(np.median(xs))
        my = float(np.median(ys))
        p90_rad = float(np.percentile(np.hypot(xs - mx, ys - my), 90.0))
        med_step = float(np.median(np.hypot(np.diff(xs), np.diff(ys)))) if len(xs) > 1 else 0.0
        is_static.append(p90_rad <= max_p90_radius_in and med_step <= max_median_step_in)

    drop_idx: set[int] = set()
    for i, (_sid, seg_frs) in enumerate(groups):
        if not is_static[i]:
            continue
        teleported = False
        if i > 0:
            prev_f = groups[i - 1][1][-1]
            dt = float(seg_frs[0].t_sec) - float(prev_f.t_sec)
            if 0.0 <= dt <= max_gap_sec:
                if math.hypot(float(seg_frs[0].x_in) - float(prev_f.x_in), float(seg_frs[0].y_in) - float(prev_f.y_in)) > min_jump_in:
                    teleported = True
        if not teleported and i + 1 < len(groups):
            next_f = groups[i + 1][1][0]
            dt = float(next_f.t_sec) - float(seg_frs[-1].t_sec)
            if 0.0 <= dt <= max_gap_sec:
                if math.hypot(float(next_f.x_in) - float(seg_frs[-1].x_in), float(next_f.y_in) - float(seg_frs[-1].y_in)) > min_jump_in:
                    teleported = True
        if teleported:
            drop_idx.add(i)

    if not drop_idx:
        return list(frames)
    return [fr for i, (_sid, seg_frs) in enumerate(groups) if i not in drop_idx for fr in seg_frs]


ENTITY_RETRACK_CONTRACT = "puck_entity_retrack_v001"


def load_candidate_frames_for_retrack(
    cand_path: Path,
) -> tuple[list[tuple[int, float, list[PuckCandidateObs]]], list[int]]:
    """Load 30 Hz raw candidates JSON into ``(candidates_per_frame, camera_blocked_frames)``."""
    raw = json.loads(cand_path.read_text(encoding="utf-8"))
    blocked = [int(x) for x in ((raw.get("meta") or {}).get("camera_blocked_frames") or [])]
    out: list[tuple[int, float, list[PuckCandidateObs]]] = []
    for fr in raw.get("frames") or []:
        fi = int(fr["fi"])
        t_sec = float(fr["t"])
        cands = [
            PuckCandidateObs(
                frame_index=int(x.get("frame_index", fi)),
                t_sec=float(x.get("t_sec", t_sec)),
                x_in=float(x["x_in"]),
                y_in=float(x["y_in"]),
                score=float(x["score"]),
                u=None if x.get("u") is None else float(x["u"]),
                v=None if x.get("v") is None else float(x["v"]),
                nearest_player_in=(
                    None if x.get("nearest_player_in") is None else float(x["nearest_player_in"])
                ),
            )
            for x in (fr.get("candidates") or [])
        ]
        out.append((fi, t_sec, cands))
    return out, blocked


def sample_retracked_10hz(
    frames: Sequence[PuckTrackFrame],
    video_times: np.ndarray,
    *,
    tol_sec: float = 0.055,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample 30 Hz ``PuckTrackFrame``s onto the 10 Hz ``video_times`` lattice."""
    T = int(len(video_times))
    xy = np.full((T, 2), np.nan, dtype=np.float32)
    st = np.zeros((T,), dtype=np.int8)
    if not frames or T == 0:
        return xy, st
    fts = np.asarray([float(f.t_sec) for f in frames], dtype=np.float64)
    for t_i in range(T):
        tv = float(video_times[t_i])
        j = int(np.searchsorted(fts, tv))
        best_k = None
        best_dt = float(tol_sec)
        for cj in (j - 1, j):
            if 0 <= cj < len(fts):
                dt = abs(float(fts[cj]) - tv)
                if dt < best_dt:
                    best_dt = dt
                    best_k = cj
        if best_k is not None:
            fr = frames[best_k]
            xy[t_i, 0] = float(fr.x_in)
            xy[t_i, 1] = float(fr.y_in)
            st[t_i] = 1 if fr.state == "tracked" else 2
    return xy, st


def serialize_retracked_frames(frames: Sequence[PuckTrackFrame]) -> list[dict[str, Any]]:
    """Serialize ``PuckTrackFrame``s into the compact production ``.puck.json`` frame format."""
    return [
        {
            "fi": int(f.frame_index),
            "t": round(float(f.t_sec), 4),
            "x": round(float(f.x_in), 1),
            "y": round(float(f.y_in), 1),
            "vx": round(float(f.vx_in_s), 1),
            "vy": round(float(f.vy_in_s), 1),
            "sigma": round(float(f.sigma_in), 1),
            "state": str(f.state),
            "score": None if f.score is None else round(float(f.score), 3),
            "seg": f.segment_id,
        }
        for f in frames
    ]


def retrack_result_to_puck_doc(
    result: PuckTrackResult,
    base_pdoc: dict[str, Any],
    *,
    model_version: str,
    model_sha256: str,
    retrack_cfg: EntityRetrackConfig | None = None,
) -> dict[str, Any]:
    """Build a standalone 30 Hz re-tracked ``.puck.json`` document preserving segment metadata."""
    rcfg = retrack_cfg or EntityRetrackConfig()
    out: dict[str, Any] = {
        "contract": ENTITY_RETRACK_CONTRACT,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "clip_id": base_pdoc.get("clip_id"),
        "segment": base_pdoc.get("segment"),
        "window_sec": base_pdoc.get("window_sec"),
        "camera_fingerprint": base_pdoc.get("camera_fingerprint"),
        "source_puck_checkpoint_sha256": base_pdoc.get("checkpoint_sha256"),
        "entity_puck_model_version": model_version,
        "entity_puck_model_sha256": model_sha256,
        "retrack_config": asdict(rcfg),
        "n_segments": int(result.n_segments),
        "frames": serialize_retracked_frames(result.frames),
    }
    return out
