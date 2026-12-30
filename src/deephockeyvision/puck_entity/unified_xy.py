"""Unified entity-guided 2D rink posterior and ballistic pass/shot tracker.

Reconstructs continuous 10 Hz hidden-puck XY coordinates and calibrated 72-inch
confidence on tracker-silent frames by fusing:
1. EntityPuck ownership probabilities + player-relative stick offsets
2. Tracked / coasted v012 puck anchors + owned-stick anchors
3. Ballistic straight-line AND 1-bounce board-reflection bridges refined in
   closed form by 30 Hz raw weak ``puck_net_v012`` candidates (``score >= 0.02``)
4. Full 2D ``ClipMaps`` occupancy smoother probability grids (12 in cells)
5. Optional learned player-splatted 2D free-ice density maps (``free_grid``)
6. Optional entity-adaptive 2D forward-backward smoothing on the rink grid.
"""

from __future__ import annotations

import bisect
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import gaussian_filter, zoom

from deephockeyvision.possession.occupancy_who import ClipMaps
from deephockeyvision.puck.occupancy_smoother import (
    OccupancyConfig,
    RINK_LENGTH_IN,
    RINK_WIDTH_IN,
    RinkGrid,
    estimate as occ_estimate,
)

DEFAULT_GRID = RinkGrid.build(12.0, RINK_LENGTH_IN, RINK_WIDTH_IN)  # (85, 200)
DEFAULT_EST_CFG = OccupancyConfig(cell_in=12.0, refine_cells=3, confidence_radius_in=72.0)

# Default True in production (2026-12-13, Tier A auto-promote); HOCKEYVISION_VITERBI_10HZ=0 rolls back.
DEFAULT_VITERBI_PATH_GATE: bool = True

# Promoted default (2026-12-14, Tier A auto-promote; bkl-20261214-080148-302d & bkl-20261214-120613-221e).
# Set HOCKEYVISION_GOAL_CAGE_GUARD=0 to roll back bit-identically.
DEFAULT_GOAL_CAGE_GUARD: bool = True

# Promoted default (2026-12-15, Tier A auto-promote).
# Set HOCKEYVISION_SEAM_CONTINUITY_GUARD=0 to roll back bit-identically.
DEFAULT_SEAM_CONTINUITY_GUARD: bool = True

# Promoted default (2026-12-16, Tier A auto-promote): rounded-rink corner cell mask & interior XY projection.
# Set HOCKEYVISION_ROUNDED_RINK_XY=0 to roll back bit-identically.
DEFAULT_ROUNDED_RINK_XY: bool = True
RINK_CORNER_RADIUS_IN: float = 336.0
DEFAULT_ROUNDED_RINK_MARGIN_IN: float = 0.5

# Promoted default (2026-12-17, Tier A auto-promote): eliminates mid-gap silent-to-silent 10 Hz
# teleports (180-359 in/0.1s) and low-confidence empty-ice drift/zigzags via
# confidence-adaptive mode-locking 2D Viterbi and interior silent-run continuity.
# Set HOCKEYVISION_SILENT_TELEPORT_GUARD=0 to roll back bit-identically.
DEFAULT_SILENT_TELEPORT_GUARD: bool = True

# NHL regulation goal-cage geometry in rink inches (2400 x 1020 in).
# Goal lines at x=132 (left) and x=2268 (right), posts at y=510 +/- 36 ([474, 546]),
# solid back/side netting extending 44 in behind each goal line (front mouth is open).
GOAL_LINE_LEFT_X: float = 132.0
GOAL_LINE_RIGHT_X: float = 2268.0
GOAL_CAGE_DEPTH_IN: float = 44.0
GOAL_POST_Y_LO: float = 474.0
GOAL_POST_Y_HI: float = 546.0
GOAL_CENTER_Y: float = 510.0


def resolve_viterbi_path_gate(cfg_flag: bool | None = None) -> bool:
    """Resolve effective 2D Viterbi continuous-path & post-blend continuity guard toggle."""
    env = os.environ.get("HOCKEYVISION_VITERBI_10HZ")
    if env is not None and env.strip() != "":
        return env.strip().lower() not in ("0", "false", "no", "off")
    if cfg_flag is not None:
        return bool(cfg_flag)
    return bool(DEFAULT_VITERBI_PATH_GATE)


def goal_cage_guard_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether the physical goal-cage barrier & cross-mesh ownership guard is enabled."""
    if explicit is not None:
        return bool(explicit)
    env = os.environ.get("HOCKEYVISION_GOAL_CAGE_GUARD")
    if env is not None and env.strip() != "":
        return env.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_GOAL_CAGE_GUARD)


def seam_continuity_guard_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether the 10 Hz tracked<->silent seam continuity & discordant-stub guard is enabled."""
    if explicit is not None:
        return bool(explicit)
    env = os.environ.get("HOCKEYVISION_SEAM_CONTINUITY_GUARD")
    if env is not None and env.strip() != "":
        return env.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_SEAM_CONTINUITY_GUARD)


def rounded_rink_xy_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether rounded-rink corner cell masking & interior XY projection is enabled."""
    if explicit is not None:
        return bool(explicit)
    env = os.environ.get("HOCKEYVISION_ROUNDED_RINK_XY")
    if env is not None and env.strip() != "":
        return env.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_ROUNDED_RINK_XY)


def silent_teleport_guard_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether the mid-gap silent-frame teleport & low-conf empty-ice drift guard is enabled."""
    if explicit is not None:
        return bool(explicit)
    env = os.environ.get("HOCKEYVISION_SILENT_TELEPORT_GUARD")
    if env is not None and env.strip() != "":
        return env.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_SILENT_TELEPORT_GUARD)


@lru_cache(maxsize=8)
def _rounded_rink_cell_mask(H: int, W: int) -> np.ndarray:
    """Boolean mask ``(H, W)`` True iff the grid cell intersects the R=336 in rounded NHL rink.

    Cells whose area partially overlaps the curved corner boards (distance outside the arc
    ``<= 0.5 * hypot(cell_x, cell_y)``) are retained so legitimate corner-board puck mass is
    never zeroed out into a distant secondary lobe, while strictly-exterior spectator cells
    are masked to zero and final continuous XY is projected inside the physical rounded rink.
    """
    cell_x = RINK_LENGTH_IN / float(W)
    cell_y = RINK_WIDTH_IN / float(H)
    cell_half_diag = 0.5 * math.hypot(cell_x, cell_y)
    xs = (np.arange(W, dtype=np.float32) + 0.5) * cell_x
    ys = (np.arange(H, dtype=np.float32) + 0.5) * cell_y
    xx = xs[None, :]
    yy = ys[:, None]
    r = float(RINK_CORNER_RADIUS_IN)
    dx = np.maximum(0.0, np.maximum(r - xx, xx - (float(RINK_LENGTH_IN) - r)))
    dy = np.maximum(0.0, np.maximum(r - yy, yy - (float(RINK_WIDTH_IN) - r)))
    out_d = np.where((dx > 0.0) & (dy > 0.0), np.hypot(dx, dy) - r, -1.0)
    return (out_d <= cell_half_diag)


def project_point_to_rounded_rink(
    x: float,
    y: float,
    *,
    margin_in: float = DEFAULT_ROUNDED_RINK_MARGIN_IN,
) -> tuple[float, float]:
    """Exact Euclidean projection of ``(x, y)`` onto the rounded NHL rink interior."""
    if not (math.isfinite(x) and math.isfinite(y)):
        return x, y
    r = float(RINK_CORNER_RADIUS_IN)
    r_eff = max(1.0, r - float(margin_in))
    cx = min(float(RINK_LENGTH_IN) - r, max(r, float(x)))
    cy = min(float(RINK_WIDTH_IN) - r, max(r, float(y)))
    dx = float(x) - cx
    dy = float(y) - cy
    dist = math.hypot(dx, dy)
    if dist > r_eff and dist > 1e-9:
        sc = r_eff / dist
        return cx + dx * sc, cy + dy * sc
    return float(x), float(y)


def project_xy_array_to_rounded_rink(
    xy: np.ndarray,
    *,
    margin_in: float = DEFAULT_ROUNDED_RINK_MARGIN_IN,
) -> np.ndarray:
    """Vectorized Euclidean projection of ``(..., 2)`` coordinates onto the rounded NHL rink interior."""
    arr = np.asarray(xy, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()
    r = float(RINK_CORNER_RADIUS_IN)
    r_eff = max(1.0, r - float(margin_in))
    x = arr[..., 0]
    y = arr[..., 1]
    finite = np.isfinite(x) & np.isfinite(y)
    cx = np.clip(x, r, float(RINK_LENGTH_IN) - r)
    cy = np.clip(y, r, float(RINK_WIDTH_IN) - r)
    dx = x - cx
    dy = y - cy
    dist = np.hypot(dx, dy)
    scale = np.where(dist > r_eff, r_eff / np.maximum(dist, 1e-6), 1.0).astype(np.float32)
    px = np.where(finite, cx + dx * scale, x).astype(np.float32)
    py = np.where(finite, cy + dy * scale, y).astype(np.float32)
    return np.stack([px, py], axis=-1)


def _segments_intersect(
    ax: float, ay: float, bx: float, by: float,
    cx: float, cy: float, dx: float, dy: float,
) -> bool:
    """True if closed 2D segments AB and CD intersect (including endpoints)."""
    if (
        max(ax, bx) < min(cx, dx) - 1e-9
        or max(cx, dx) < min(ax, bx) - 1e-9
        or max(ay, by) < min(cy, dy) - 1e-9
        or max(cy, dy) < min(ay, by) - 1e-9
    ):
        return False

    def _orient(px: float, py: float, qx: float, qy: float, rx: float, ry: float) -> float:
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)

    o1 = _orient(ax, ay, bx, by, cx, cy)
    o2 = _orient(ax, ay, bx, by, dx, dy)
    o3 = _orient(cx, cy, dx, dy, ax, ay)
    o4 = _orient(cx, cy, dx, dy, bx, by)
    if (o1 > 0.0) != (o2 > 0.0) and (o3 > 0.0) != (o4 > 0.0):
        return True
    eps = 1e-9
    if abs(o1) <= eps and min(ax, bx) - eps <= cx <= max(ax, bx) + eps and min(ay, by) - eps <= cy <= max(ay, by) + eps:
        return True
    if abs(o2) <= eps and min(ax, bx) - eps <= dx <= max(ax, bx) + eps and min(ay, by) - eps <= dy <= max(ay, by) + eps:
        return True
    if abs(o3) <= eps and min(cx, dx) - eps <= ax <= max(cx, dx) + eps and min(cy, dy) - eps <= ay <= max(cy, dy) + eps:
        return True
    if abs(o4) <= eps and min(cx, dx) - eps <= bx <= max(cx, dx) + eps and min(cy, dy) - eps <= by <= max(cy, dy) + eps:
        return True
    return False


def segment_crosses_goal_cage(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    post_pad_in: float = 0.0,
) -> bool:
    """True if the 2D rink segment ``(x1,y1)->(x2,y2)`` intersects the solid back or
    side netting of either NHL goal cage.

    The open front goal mouth (at ``x=132`` left and ``x=2268`` right, ``y in [474,546]``)
    is NOT blocked, so shots into the net and rebounds out of the crease pass freely,
    while wraparounds outside the posts and behind-the-net plays remain unrestricted.
    """
    y_lo = GOAL_POST_Y_LO - post_pad_in
    y_hi = GOAL_POST_Y_HI + post_pad_in
    if max(y1, y2) < y_lo - 1e-6 or min(y1, y2) > y_hi + 1e-6:
        return False
    # Left goal cage solid walls: back (x=88), top side (y=y_lo), bottom side (y=y_hi)
    if min(x1, x2) <= GOAL_LINE_LEFT_X + 1e-6:
        x_back_l = GOAL_LINE_LEFT_X - GOAL_CAGE_DEPTH_IN
        if (
            _segments_intersect(x1, y1, x2, y2, x_back_l, y_lo, x_back_l, y_hi)
            or _segments_intersect(x1, y1, x2, y2, x_back_l, y_lo, GOAL_LINE_LEFT_X, y_lo)
            or _segments_intersect(x1, y1, x2, y2, x_back_l, y_hi, GOAL_LINE_LEFT_X, y_hi)
        ):
            return True
    # Right goal cage solid walls: back (x=2312), top side (y=y_lo), bottom side (y=y_hi)
    if max(x1, x2) >= GOAL_LINE_RIGHT_X - 1e-6:
        x_back_r = GOAL_LINE_RIGHT_X + GOAL_CAGE_DEPTH_IN
        if (
            _segments_intersect(x1, y1, x2, y2, x_back_r, y_lo, x_back_r, y_hi)
            or _segments_intersect(x1, y1, x2, y2, GOAL_LINE_RIGHT_X, y_lo, x_back_r, y_lo)
            or _segments_intersect(x1, y1, x2, y2, GOAL_LINE_RIGHT_X, y_hi, x_back_r, y_hi)
        ):
            return True
    return False


def is_cross_mesh_owner(
    puck_x: float,
    puck_y: float,
    player_x: float,
    player_y: float,
    is_goalie: bool = False,
    *,
    puck_dh_in: float | None = None,
    max_dh_in: float = 42.0,
) -> bool:
    """True when assigning ownership of ``(puck_x, puck_y)`` to a player at
    ``(player_x, player_y)`` physically crosses a solid goal-cage mesh.

    Preserves:
    - goalies skating behind the goal line into the trapezoid to play a dump-in;
    - skaters wrapping around the post outside the net mesh;
    - saves/goals inside the front mouth of the net (``x in [88, 132]`` or
      ``[2268, 2312]``, ``y in [474, 546]``);
    - airborne pucks clearing the 48-inch NHL crossbar (``puck_dh_in >= max_dh_in``,
      default 42 in) or high 2D un-lifted shots projected past the end boards
      (``x < 0`` / ``x > 2400``).
    """
    if not (
        math.isfinite(puck_x)
        and math.isfinite(puck_y)
        and math.isfinite(player_x)
        and math.isfinite(player_y)
    ):
        return False
    if puck_dh_in is not None and math.isfinite(puck_dh_in) and puck_dh_in >= max_dh_in:
        return False
    # Ignore out-of-rink past-end-boards projections (high airborne shots projected past boards)
    if puck_x < 0.0 or puck_x > RINK_LENGTH_IN:
        return False
    x_back_l = GOAL_LINE_LEFT_X - GOAL_CAGE_DEPTH_IN
    x_back_r = GOAL_LINE_RIGHT_X + GOAL_CAGE_DEPTH_IN
    # Left end: puck behind left goal line (outside net interior), player strictly in front
    if puck_x < GOAL_LINE_LEFT_X - 6.0 and player_x > GOAL_LINE_LEFT_X + 6.0:
        in_cage_interior = (puck_x >= x_back_l) and (GOAL_POST_Y_LO <= puck_y <= GOAL_POST_Y_HI)
        if not in_cage_interior and segment_crosses_goal_cage(puck_x, puck_y, player_x, player_y):
            return True
    # Right end: puck behind right goal line (outside net interior), player strictly in front
    if puck_x > GOAL_LINE_RIGHT_X + 6.0 and player_x < GOAL_LINE_RIGHT_X - 6.0:
        in_cage_interior = (puck_x <= x_back_r) and (GOAL_POST_Y_LO <= puck_y <= GOAL_POST_Y_HI)
        if not in_cage_interior and segment_crosses_goal_cage(puck_x, puck_y, player_x, player_y):
            return True
    return False


@dataclass(frozen=True)
class HMMCorridorConfig:
    """Parameters for confidence-adaptive 2D HMM corridor gating on silent frames.

    Runs a coarse-grid forward-backward Gaussian-transition HMM strictly over
    contiguous tracker-silent runs anchored by flanking tracked/coasted frames.
    Builds a flat-top reachability corridor gate (``1.0`` everywhere the
    smoothed reachability exceeds ``tau_rel`` of its peak) and adaptively
    blends weak/ambiguous single-frame posteriors toward the HMM posterior
    while preserving crisp high-confidence local peaks.
    """

    sigma_carried_in: float = 48.0
    sigma_free_in: float = 180.0
    teleport: float = 1e-12
    obs_floor_rel: float = 0.02
    corridor_blur_in: float = 105.0
    tau_rel: float = 0.03
    gate_floor: float = 1e-4
    peak_lo: float = 0.015
    peak_hi: float = 0.045
    smooth_max_weight: float = 1.0
    cam_free_radius_in: float = 750.0
    cam_sigma_in: float = 450.0
    cam_floor: float = 0.05
    # Default True in production (2026-12-11, Tier A auto-promote): physics-grounded
    # guard for unanchored pre-non_broadcast / segment-boundary silent tails and
    # isolated physically-impossible 10 Hz teleports (>400 in / 0.1 s = >227 mph).
    # Set False to roll back.
    boundary_guard: bool = True
    boundary_window_frames: int = 3
    boundary_max_step_in: float = 400.0
    interior_spike_dist_in: float = 450.0
    interior_chord_max_in: float = 360.0
    boundary_decay_conf: float = 0.35
    # Physics-constrained 2D Viterbi continuous-path decoding & unified post-blend
    # continuity guard (default True in production, 2026-12-13, Tier A auto-promote;
    # env HOCKEYVISION_VITERBI_10HZ=0 or viterbi_path_gate=False rolls back bit-identically).
    viterbi_path_gate: bool = DEFAULT_VITERBI_PATH_GATE
    viterbi_sigma_carried_in: float = 48.0
    viterbi_sigma_free_in: float = 160.0
    viterbi_max_step_in: float = 270.0
    viterbi_obs_floor_rel: float = 0.02
    viterbi_anchor_floor_rel: float = 1e-4
    viterbi_gate_flat_in: float = 90.0
    viterbi_gate_sigma_in: float = 105.0
    viterbi_gate_floor: float = 1e-4
    viterbi_trigger_step_in: float = 320.0
    viterbi_anchor_max_disagree_in: float = 360.0
    continuity_max_step_in: float = 360.0
    continuity_bridge_step_in: float = 220.0
    continuity_boomerang_dist_in: float = 360.0
    boundary_tail_max_frames: int = 16
    continuity_anchor_gap_max_frames: int = 3
    continuity_anchor_gap_max_step_in: float = 280.0
    traj3d_gate_min: float = 0.05
    # Physical goal-cage barrier for behind-net silent 10 Hz paths & cross-mesh
    # ownership (None resolves via HOCKEYVISION_GOAL_CAGE_GUARD / DEFAULT_GOAL_CAGE_GUARD).
    goal_cage_guard: bool | None = None
    goal_cage_barrier_penalty: float = 25.0
    # 10 Hz tracked<->silent seam continuity & 2-frame discordant-stub guard
    # (None resolves via HOCKEYVISION_SEAM_CONTINUITY_GUARD / DEFAULT_SEAM_CONTINUITY_GUARD).
    seam_continuity_guard: bool | None = None
    seam_max_step_in: float = 360.0
    seam_bridge_step_in: float = 220.0
    seam_max_span_frames: int = 12
    seam_tail_hold_max_frames: int = 4
    # Rounded-rink corner cell mask & interior projection (None resolves via
    # HOCKEYVISION_ROUNDED_RINK_XY / DEFAULT_ROUNDED_RINK_XY).
    rounded_rink_xy: bool | None = None
    # Mid-gap silent-frame teleport & low-confidence empty-ice drift guard
    # (None resolves via HOCKEYVISION_SILENT_TELEPORT_GUARD / DEFAULT_SILENT_TELEPORT_GUARD).
    silent_teleport_guard: bool | None = None
    silent_viterbi_trigger_step_in: float = 120.0
    silent_viterbi_low_peak_trigger: float = 0.025
    silent_viterbi_max_step_in: float = 180.0
    silent_viterbi_sigma_free_in: float = 120.0
    silent_viterbi_sigma_low_in: float = 85.0
    silent_viterbi_lock_dev_in: float = 120.0
    silent_viterbi_lock_low_peak: float = 0.015
    silent_viterbi_tight_flat_in: float = 45.0
    silent_viterbi_tight_sigma_in: float = 42.0
    silent_step_low_conf_max_in: float = 175.0
    silent_step_hi_conf_max_in: float = 215.0
    silent_low_conf_thresh: float = 0.45
    silent_bridge_step_in: float = 130.0
    silent_continuity_bridge_step_in: float = 145.0
    silent_boomerang_dist_in: float = 165.0
    silent_boomerang_chord_in: float = 190.0
    silent_zigzag_conf_thresh: float = 0.35
    silent_zigzag_cos_max: float = 0.2
    silent_zigzag_alpha: float = 0.65


DEFAULT_HMM_CORRIDOR_CFG = HMMCorridorConfig()


@dataclass(frozen=True)
class UnifiedXYConfig:
    # Anchor construction
    own_anchor_thresh: float = 0.55
    own_soft_min: float = 0.03
    use_tracked_anchors: bool = True
    use_coasted_anchors: bool = True

    # Ballistic & board-bounce bridging
    max_bridge_gap: int = 22                  # up to 2.2 s at 10 Hz
    max_bridge_speed_short: float = 1800.0    # in/s for dt <= 0.5 s
    max_bridge_speed_long: float = 1400.0     # in/s for dt > 0.5 s
    use_weak_cand_corridor: bool = True
    use_board_bounce: bool = True
    cand_min_score: float = 0.02
    cand_perp_tol_in: float = 78.0
    cand_mid_lambda: float = 1.5
    board_margin_in: float = 300.0
    board_bonus_margin: float = 1.5           # nats required to prefer 1-bounce over straight

    # Bridge Gaussian geometry & blending
    bridge_base_sigma_in: float = 30.0
    bridge_mid_sigma_in: float = 66.0
    bridge_cand_tighten: float = 0.65
    bridge_weight_base: float = 0.85
    bridge_occ_gamma: float = 0.45
    bridge_grid_gamma: float = 0.45
    bridge_map_floor_rel: float = 0.25        # floor relative to uniform cell density

    # Non-bridge 2D posterior fusion
    sigma_stick_in: float = 34.0
    alpha_occ: float = 1.0
    alpha_grid: float = 1.0
    beta_occ_on_mix: float = 0.0
    poe_occ_gamma: float = 0.85               # Bayesian PoE refinement of carried stick by ClipMaps
    poe_occ_floor_rel: float = 0.50           # floor relative to uniform (protects against stale ClipMaps)
    poe_grid_gamma: float = 0.35              # Bayesian PoE refinement by learned free_grid
    # free_grid-primary bounded-ratio PoE (active when free_grid_probs is supplied)
    fg_primary_mode: bool = True
    fg_occ_gamma: float = 0.05
    fg_occ_floor_rel: float = 4.0
    fg_cand_gain: float = 2.0
    fg_bridge_boost: float = 0.25             # mild boost for 30Hz-corroborated bridges
    cand_frame_gain: float = 5.0
    cand_frame_sigma_in: float = 24.0
    cand_frame_tol_s: float = 0.055

    # Optional entity-adaptive 2D forward-backward smoothing (fine grid)
    smooth_2d: bool = False
    smooth_sigma_carried_in: float = 24.0
    smooth_sigma_free_in: float = 108.0
    smooth_teleport: float = 1e-4

    # Confidence-adaptive coarse-grid 2D HMM corridor gating on silent runs
    hmm_corridor_gate: bool = True
    hmm_corridor_cfg: HMMCorridorConfig = DEFAULT_HMM_CORRIDOR_CFG

    # High-confidence continuous stick point refinement (off when PoE preserves pixel-level occ peaks)
    direct_carried_override: bool = False
    direct_carried_max_disagree_in: float = 180.0
    direct_same_owner_carry: bool = True


DEFAULT_UNIFIED_CFG = UnifiedXYConfig()


def _normalize(arr: np.ndarray) -> np.ndarray:
    s = float(arr.sum())
    if s > 0.0 and math.isfinite(s):
        return arr / s
    return np.full_like(arr, 1.0 / arr.size)


def _gauss_2d(grid: RinkGrid, x: float, y: float, sigma: float) -> np.ndarray:
    inv2 = -0.5 / (sigma * sigma)
    gx = np.exp(((grid.x_in[0, :] - x) ** 2) * inv2)
    gy = np.exp(((grid.y_in[:, 0] - y) ** 2) * inv2)
    g = np.outer(gy, gx).astype(np.float32)
    return _normalize(g)


def _resample_to_grid(prob_map: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    if prob_map.shape == target_shape:
        return prob_map.astype(np.float32, copy=False)
    zy = target_shape[0] / float(prob_map.shape[0])
    zx = target_shape[1] / float(prob_map.shape[1])
    out = zoom(prob_map.astype(np.float32, copy=False), (zy, zx), order=1)
    out = np.maximum(out, 0.0)
    return _normalize(out)


def _eval_map_at_xy(prob_map: np.ndarray, x: float, y: float, cell_in: float) -> float:
    h, w = prob_map.shape
    col = int(np.clip(round(x / cell_in - 0.5), 0, w - 1))
    row = int(np.clip(round(y / cell_in - 0.5), 0, h - 1))
    return float(prob_map[row, col])


def _reflect_point(p: tuple[float, float], wall: str) -> tuple[float, float]:
    x, y = p
    if wall == "y0":
        return (x, -y)
    if wall == "y1":
        return (x, 2.0 * RINK_WIDTH_IN - y)
    if wall == "x0":
        return (-x, y)
    if wall == "x1":
        return (2.0 * RINK_LENGTH_IN - x, y)
    return p


def _fold_point(x: float, y: float, wall: str | None) -> tuple[float, float]:
    if wall == "y0":
        y = abs(y)
    elif wall == "y1":
        if y > RINK_WIDTH_IN:
            y = 2.0 * RINK_WIDTH_IN - y
    elif wall == "x0":
        x = abs(x)
    elif wall == "x1":
        if x > RINK_LENGTH_IN:
            x = 2.0 * RINK_LENGTH_IN - x
    return (
        float(np.clip(x, 6.0, RINK_LENGTH_IN - 6.0)),
        float(np.clip(y, 6.0, RINK_WIDTH_IN - 6.0)),
    )


def _path_xy_at_u(
    pa: tuple[float, float],
    pb_virtual: tuple[float, float],
    u: float,
    wall: str | None,
    delta_mid: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float]:
    phi = 4.0 * u * (1.0 - u)
    vx = (1.0 - u) * pa[0] + u * pb_virtual[0] + phi * delta_mid[0]
    vy = (1.0 - u) * pa[1] + u * pb_virtual[1] + phi * delta_mid[1]
    return _fold_point(vx, vy, wall)


def _collect_gap_candidates(
    cand_ts: list[float],
    cand_lists: list[list[tuple[float, float, float]]],
    t_a: float,
    t_b: float,
    min_score: float,
) -> list[tuple[float, list[tuple[float, float, float]]]]:
    if not cand_ts or t_b <= t_a:
        return []
    i0 = bisect.bisect_right(cand_ts, t_a + 1e-4)
    i1 = bisect.bisect_left(cand_ts, t_b - 1e-4)
    out = []
    for idx in range(i0, i1):
        pts = [c for c in cand_lists[idx] if c[2] >= min_score]
        if pts:
            out.append((cand_ts[idx], pts))
    return out


def _fit_bridge_hypothesis(
    *,
    pa: tuple[float, float],
    pb: tuple[float, float],
    ta: int,
    tb: int,
    video_times: np.ndarray,
    wall: str | None,
    gap_cands: list[tuple[float, list[tuple[float, float, float]]]],
    occ_maps_list: list[np.ndarray | None],
    grid_maps_list: list[np.ndarray | None],
    cell_in: float,
    cfg: UnifiedXYConfig,
) -> dict[str, Any]:
    """Score one ballistic path (straight or 1-bounce) and refine with 30 Hz weak candidates."""
    pb_virt = _reflect_point(pb, wall) if wall is not None else pb
    dist = math.hypot(pb_virt[0] - pa[0], pb_virt[1] - pa[1])
    t_va = float(video_times[ta])
    t_vb = float(video_times[tb])
    dt_v = max(t_vb - t_va, 1e-4)
    gap = tb - ta

    # Unit tangent in virtual space for perpendicular distance
    ux = (pb_virt[0] - pa[0]) / max(dist, 1.0)
    uy = (pb_virt[1] - pa[1]) / max(dist, 1.0)

    # 1. Match 30 Hz weak candidates along the corridor (top-1 per frame)
    inliers: list[tuple[float, float, float, float]] = []  # (u, rx, ry, weight)
    cand_score_total = 0.0
    inlier_times: list[float] = []
    if cfg.use_weak_cand_corridor and gap_cands:
        time_tol = max(96.0, 0.32 * dist)
        for tc, pts in gap_cands:
            u = (tc - t_va) / dt_v
            if u <= 0.02 or u >= 0.98:
                continue
            px0, py0 = _path_xy_at_u(pa, pb_virt, u, wall)
            best_w = 0.0
            best_res = (0.0, 0.0)
            for cx, cy, sc in pts:
                d_time = math.hypot(cx - px0, cy - py0)
                if d_time > time_tol:
                    continue
                if wall is None:
                    # Exact perpendicular distance to segment
                    rel_x = cx - pa[0]
                    rel_y = cy - pa[1]
                    proj = rel_x * ux + rel_y * uy
                    if proj < -48.0 or proj > dist + 48.0:
                        continue
                    d_perp = abs(rel_x * (-uy) + rel_y * ux)
                else:
                    # Compare against folded trajectory directly
                    d_perp = d_time
                if d_perp > cfg.cand_perp_tol_in:
                    continue
                w = (
                    math.log1p(25.0 * sc)
                    * math.exp(-0.5 * (d_perp / 36.0) ** 2)
                    * math.exp(-0.5 * (d_time / max(90.0, 0.25 * dist)) ** 2)
                )
                if w > best_w:
                    best_w = w
                    best_res = (cx - px0, cy - py0)
            if best_w > 0.05:
                inliers.append((u, best_res[0], best_res[1], best_w))
                cand_score_total += best_w
                inlier_times.append(tc)

    # 2. Closed-form regularized parabolic midpoint refinement: p(u) = p0(u) + 4*u*(1-u)*delta_mid
    delta_mid = (0.0, 0.0)
    corroborated = len(inliers) >= 2 and (max(inlier_times) - min(inlier_times)) >= 0.05
    if corroborated and wall is None:
        num_x = 0.0
        num_y = 0.0
        den = cfg.cand_mid_lambda
        for u, rx, ry, w in inliers:
            phi = 4.0 * u * (1.0 - u)
            num_x += w * phi * rx
            num_y += w * phi * ry
            den += w * phi * phi
        dx_m = num_x / den
        dy_m = num_y / den
        mag = math.hypot(dx_m, dy_m)
        max_dev = min(180.0, 0.35 * dist + 48.0)
        if mag > max_dev and mag > 1e-6:
            scale = max_dev / mag
            dx_m *= scale
            dy_m *= scale
        delta_mid = (dx_m, dy_m)

    # 3. Evaluate occupancy + free_grid map log-likelihood along path
    map_ll = 0.0
    n_map_steps = 0
    uni = 1.0 / float(DEFAULT_GRID.x_in.size)
    path_pts: dict[int, tuple[float, float]] = {}
    for t in range(ta + 1, tb):
        u = (t - ta) / float(gap)
        px, py = _path_xy_at_u(pa, pb_virt, u, wall, delta_mid)
        path_pts[t] = (px, py)
        om = occ_maps_list[t]
        if om is not None:
            v = _eval_map_at_xy(om, px, py, cell_in)
            map_ll += math.log(max(v, 0.05 * uni) / uni)
            n_map_steps += 1
        gm = grid_maps_list[t]
        if gm is not None:
            v = _eval_map_at_xy(gm, px, py, cell_in)
            map_ll += 0.75 * math.log(max(v, 0.05 * uni) / uni)

    total_score = 1.2 * cand_score_total + (map_ll / max(n_map_steps, 1)) * min(n_map_steps, 5) * 0.4
    return {
        "wall": wall,
        "dist": dist,
        "delta_mid": delta_mid,
        "path_pts": path_pts,
        "n_inliers": len(inliers),
        "cand_score": cand_score_total,
        "corroborated": corroborated,
        "total_score": total_score,
    }


def _gauss_2d_axes(
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    x: float,
    y: float,
    sigma: float,
) -> np.ndarray:
    inv2 = -0.5 / (sigma * sigma)
    gx = np.exp(((x_centers - x) ** 2) * inv2)
    gy = np.exp(((y_centers - y) ** 2) * inv2)
    return _normalize(np.outer(gy, gx).astype(np.float32))


def _segments_intersect_vec(
    ax: np.ndarray, ay: np.ndarray, bx: np.ndarray, by: np.ndarray,
    cx: float, cy: float, dx: float, dy: float,
) -> np.ndarray:
    """Vectorized segment-segment intersection for broadcastable arrays A, B vs scalar wall CD."""
    min_cdx, max_cdx = (cx, dx) if cx <= dx else (dx, cx)
    min_cdy, max_cdy = (cy, dy) if cy <= dy else (dy, cy)
    bbox_ok = (
        (np.maximum(ax, bx) >= min_cdx - 1e-6)
        & (np.minimum(ax, bx) <= max_cdx + 1e-6)
        & (np.maximum(ay, by) >= min_cdy - 1e-6)
        & (np.minimum(ay, by) <= max_cdy + 1e-6)
    )
    o1 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    o2 = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax)
    o3 = (dx - cx) * (ay - cy) - (dy - cy) * (ax - cx)
    o4 = (dx - cx) * (by - cy) - (dy - cy) * (bx - cx)
    cross = ((o1 > 0.0) != (o2 > 0.0)) & ((o3 > 0.0) != (o4 > 0.0))
    eps = 1e-6
    col = (
        ((np.abs(o1) <= eps) & (np.minimum(ax, bx) - eps <= cx) & (cx <= np.maximum(ax, bx) + eps) & (np.minimum(ay, by) - eps <= cy) & (cy <= np.maximum(ay, by) + eps))
        | ((np.abs(o2) <= eps) & (np.minimum(ax, bx) - eps <= dx) & (dx <= np.maximum(ax, bx) + eps) & (np.minimum(ay, by) - eps <= dy) & (dy <= np.maximum(ay, by) + eps))
        | ((np.abs(o3) <= eps) & (min_cdx - eps <= ax) & (ax <= max_cdx + eps) & (min_cdy - eps <= ay) & (ay <= max_cdy + eps))
        | ((np.abs(o4) <= eps) & (min_cdx - eps <= bx) & (bx <= max_cdx + eps) & (min_cdy - eps <= by) & (by <= max_cdy + eps))
    )
    return bbox_ok & (cross | col)


def _segment_crosses_end_cage_vec(
    x1: np.ndarray, y1: np.ndarray, x2: np.ndarray, y2: np.ndarray, *, left: bool
) -> np.ndarray:
    y_lo = GOAL_POST_Y_LO
    y_hi = GOAL_POST_Y_HI
    if left:
        x_gl = GOAL_LINE_LEFT_X
        x_bk = x_gl - GOAL_CAGE_DEPTH_IN
        return (
            _segments_intersect_vec(x1, y1, x2, y2, x_bk, y_lo, x_bk, y_hi)
            | _segments_intersect_vec(x1, y1, x2, y2, x_bk, y_lo, x_gl, y_lo)
            | _segments_intersect_vec(x1, y1, x2, y2, x_bk, y_hi, x_gl, y_hi)
        )
    x_gl = GOAL_LINE_RIGHT_X
    x_bk = x_gl + GOAL_CAGE_DEPTH_IN
    return (
        _segments_intersect_vec(x1, y1, x2, y2, x_bk, y_lo, x_bk, y_hi)
        | _segments_intersect_vec(x1, y1, x2, y2, x_gl, y_lo, x_bk, y_lo)
        | _segments_intersect_vec(x1, y1, x2, y2, x_gl, y_hi, x_bk, y_hi)
    )


@lru_cache(maxsize=8)
def _goal_cage_end_masks(
    H: int,
    W: int,
    rx: int,
    ry: int,
) -> tuple[
    tuple[int, int, int, int, np.ndarray],
    tuple[int, int, int, int, np.ndarray],
]:
    """Precompute exact 2D transition goal-cage crossing masks for left and right ends."""
    cell_x = RINK_LENGTH_IN / float(W)
    cell_y = RINK_WIDTH_IN / float(H)
    x_centers = (np.arange(W, dtype=np.float32) + 0.5) * cell_x
    y_centers = (np.arange(H, dtype=np.float32) + 0.5) * cell_y

    r_lo = max(0, int(math.floor(GOAL_POST_Y_LO / cell_y)) - ry - 1)
    r_hi = min(H, int(math.ceil(GOAL_POST_Y_HI / cell_y)) + ry + 1)
    c_lo_l = 0
    c_hi_l = min(W, int(math.ceil(GOAL_LINE_LEFT_X / cell_x)) + rx + 1)
    c_lo_r = max(0, int(math.floor(GOAL_LINE_RIGHT_X / cell_x)) - rx - 1)
    c_hi_r = W

    off_y = np.arange(-ry, ry + 1, dtype=np.int32)
    off_x = np.arange(-rx, rx + 1, dtype=np.int32)
    r_idx = np.arange(r_lo, r_hi, dtype=np.int32)
    rp_idx = r_idx[:, None] + off_y[None, :]
    valid_r = (rp_idx >= 0) & (rp_idx < H)
    rp_clip = np.clip(rp_idx, 0, H - 1)
    y_cur = y_centers[r_idx][:, None, None, None]
    y_prev = y_centers[rp_clip][:, None, :, None]

    def _build_patch(c_lo: int, c_hi: int, *, left: bool) -> np.ndarray:
        c_idx = np.arange(c_lo, c_hi, dtype=np.int32)
        cp_idx = c_idx[:, None] + off_x[None, :]
        valid_c = (cp_idx >= 0) & (cp_idx < W)
        cp_clip = np.clip(cp_idx, 0, W - 1)
        x_cur = x_centers[c_idx][None, :, None, None]
        x_prev = x_centers[cp_clip][None, :, None, :]
        hit = _segment_crosses_end_cage_vec(x_prev, y_prev, x_cur, y_cur, left=left)
        # Preserve sharp-angle front-of-goal-line shots entering the open goal mouth
        # (only block when at least one endpoint is behind the back mesh OR the step
        # straddles the goal line while intersecting the solid cage walls).
        if left:
            x_gl, x_bk = GOAL_LINE_LEFT_X, GOAL_LINE_LEFT_X - GOAL_CAGE_DEPTH_IN
            behind_bk = (x_prev < x_bk) | (x_cur < x_bk)
            straddle_gl = ((x_prev < x_gl) & (x_cur > x_gl)) | ((x_cur < x_gl) & (x_prev > x_gl))
        else:
            x_gl, x_bk = GOAL_LINE_RIGHT_X, GOAL_LINE_RIGHT_X + GOAL_CAGE_DEPTH_IN
            behind_bk = (x_prev > x_bk) | (x_cur > x_bk)
            straddle_gl = ((x_prev > x_gl) & (x_cur < x_gl)) | ((x_cur > x_gl) & (x_prev < x_gl))
        return hit & (behind_bk | straddle_gl) & valid_r[:, None, :, None] & valid_c[None, :, None, :]

    return (
        (r_lo, r_hi, c_lo_l, c_hi_l, _build_patch(c_lo_l, c_hi_l, left=True)),
        (r_lo, r_hi, c_lo_r, c_hi_r, _build_patch(c_lo_r, c_hi_r, left=False)),
    )


def _cage_visibility_mask(
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    vx: float,
    vy: float,
) -> np.ndarray | None:
    """Boolean mask ``(H, W)`` True where segment ``(vx, vy) -> (x_c, y_c)`` crosses a goal cage."""
    near_l = vx <= GOAL_LINE_LEFT_X + 240.0
    near_r = vx >= GOAL_LINE_RIGHT_X - 240.0
    if not (near_l or near_r):
        return None
    H = len(y_centers)
    W = len(x_centers)
    cell_x = RINK_LENGTH_IN / float(W)
    cell_y = RINK_WIDTH_IN / float(H)
    r0 = max(0, int(math.floor((GOAL_POST_Y_LO - 240.0) / cell_y)))
    r1 = min(H, int(math.ceil((GOAL_POST_Y_HI + 240.0) / cell_y)) + 1)
    if near_l:
        c0, c1 = 0, min(W, int(math.ceil((GOAL_LINE_LEFT_X + 300.0) / cell_x)) + 1)
    else:
        c0, c1 = max(0, int(math.floor((GOAL_LINE_RIGHT_X - 300.0) / cell_x))), W
    xc = x_centers[c0:c1][None, :]
    yc = y_centers[r0:r1][:, None]
    sub = _segment_crosses_end_cage_vec(
        np.float32(vx), np.float32(vy), xc, yc, left=near_l
    )
    if not bool(sub.any()):
        return None
    blocked = np.zeros((H, W), dtype=bool)
    blocked[r0:r1, c0:c1] = sub
    return blocked


def _decode_viterbi_path_2d(
    log_obs: np.ndarray,
    p_free_run: np.ndarray,
    cell_x: float,
    cell_y: float,
    *,
    sigma_carried_in: float,
    sigma_free_in: float,
    rx_max: int,
    ry_max: int,
    cage_barrier_ends: tuple[bool, bool] = (False, False),
    cage_barrier_penalty: float = 25.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact separable 2D max-sum Viterbi path over ``(L, H, W)`` coarse grid.

    Uses exact quadratic L2 transition cost ``-(dx^2 + dy^2) / (2 * sigma_t^2)``
    bounded by ``(|dc| <= rx_max, |dr| <= ry_max)``. When ``cage_barrier_ends``
    flags the left and/or right goal zone, transitions inside that end-zone patch
    use exact 2D neighborhood max-sum with ``-cage_barrier_penalty`` on any
    transition crossing a solid goal-cage wall (back/side netting; front mouth
    remains open). Returns ``(path_r, path_c)`` of shape ``(L,)`` int32.
    """
    L, H, W = log_obs.shape
    rx = min(max(int(rx_max), 1), W - 1)
    ry = min(max(int(ry_max), 1), H - 1)
    off_x = np.arange(-rx, rx + 1, dtype=np.int32)
    off_y = np.arange(-ry, ry + 1, dtype=np.int32)
    dx2_half = -0.5 * ((off_x.astype(np.float32) * float(cell_x)) ** 2)
    dy2_half = -0.5 * ((off_y.astype(np.float32) * float(cell_y)) ** 2)
    r_grid = np.arange(H, dtype=np.int32)[:, None]
    c_grid = np.arange(W, dtype=np.int32)[None, :]

    use_cage_l, use_cage_r = bool(cage_barrier_ends[0]), bool(cage_barrier_ends[1])
    use_cage = (use_cage_l or use_cage_r) and cage_barrier_penalty > 0.0
    cage_patches: list[tuple[int, int, int, int, np.ndarray]] = []
    if use_cage:
        left_p, right_p = _goal_cage_end_masks(H, W, rx, ry)
        if use_cage_l:
            cage_patches.append(left_p)
        if use_cage_r:
            cage_patches.append(right_p)
        win_w = 2 * rx + 1
        pen_2d_base = (dy2_half[:, None] + dx2_half[None, :]).astype(np.float32)
        cage_pen_f32 = np.float32(cage_barrier_penalty)

    prev_r = np.empty((L, H, W), dtype=np.uint8)
    prev_c = np.empty((L, H, W), dtype=np.uint8)
    dp = log_obs[0].astype(np.float32, copy=True)
    dp -= float(dp.max())
    neg_inf = np.float32(-1e12)

    for k in range(1, L):
        pf = float(np.clip(p_free_run[k], 0.0, 1.0))
        sig = max((1.0 - pf) * sigma_carried_in + pf * sigma_free_in, 12.0)
        inv_sig2 = np.float32(1.0 / (sig * sig))

        # 1D max-sum along x (columns)
        pen_x = dx2_half * inv_sig2
        pad_x = np.pad(dp, ((0, 0), (rx, rx)), mode="constant", constant_values=neg_inf)
        win_x = sliding_window_view(pad_x, 2 * rx + 1, axis=1)  # (H, W, 2*rx+1)
        sc_x = win_x + pen_x
        ix = np.argmax(sc_x, axis=2)
        mx = np.take_along_axis(sc_x, ix[..., None], axis=2)[..., 0]
        best_c_for_r = np.clip(c_grid + (ix - rx), 0, W - 1)

        # 1D max-sum along y (rows) -> exact 2D joint argmax
        pen_y = dy2_half * inv_sig2
        pad_y = np.pad(mx, ((ry, ry), (0, 0)), mode="constant", constant_values=neg_inf)
        win_y = sliding_window_view(pad_y, 2 * ry + 1, axis=0)  # (H, W, 2*ry+1)
        sc_y = win_y + pen_y
        iy = np.argmax(sc_y, axis=2)
        my = np.take_along_axis(sc_y, iy[..., None], axis=2)[..., 0]

        pr = np.clip(r_grid + (iy - ry), 0, H - 1)
        pc = best_c_for_r[pr, c_grid]

        # Exact 2D goal-cage barrier override on end-zone patch(es)
        if use_cage:
            pad_2d = np.pad(dp, ((ry, ry), (rx, rx)), mode="constant", constant_values=neg_inf)
            win_2d_all = sliding_window_view(pad_2d, (2 * ry + 1, 2 * rx + 1))
            pen_2d = pen_2d_base * inv_sig2
            for r_lo, r_hi, c_lo, c_hi, bmask in cage_patches:
                sub = win_2d_all[r_lo:r_hi, c_lo:c_hi] + pen_2d
                sub = np.where(bmask, sub - cage_pen_f32, sub)
                hr_p, wc_p = r_hi - r_lo, c_hi - c_lo
                flat = sub.reshape(hr_p, wc_p, -1)
                ib = np.argmax(flat, axis=2)
                my[r_lo:r_hi, c_lo:c_hi] = np.take_along_axis(flat, ib[..., None], axis=2)[..., 0]
                dr_b = (ib // win_w) - ry
                dc_b = (ib % win_w) - rx
                pr[r_lo:r_hi, c_lo:c_hi] = np.clip(r_grid[r_lo:r_hi, :] + dr_b, 0, H - 1)
                pc[r_lo:r_hi, c_lo:c_hi] = np.clip(c_grid[:, c_lo:c_hi] + dc_b, 0, W - 1)

        prev_r[k] = pr.astype(np.uint8)
        prev_c[k] = pc.astype(np.uint8)

        dp = my + log_obs[k]
        dp -= float(dp.max())

    path_r = np.empty((L,), dtype=np.int32)
    path_c = np.empty((L,), dtype=np.int32)
    r_cur, c_cur = np.unravel_index(int(np.argmax(dp)), (H, W))
    path_r[L - 1] = int(r_cur)
    path_c[L - 1] = int(c_cur)
    for k in range(L - 1, 0, -1):
        nr = int(prev_r[k, r_cur, c_cur])
        nc = int(prev_c[k, r_cur, c_cur])
        r_cur, c_cur = nr, nc
        path_r[k - 1] = r_cur
        path_c[k - 1] = c_cur
    return path_r, path_c


def compute_hmm_corridor_gates(
    fg_probs: np.ndarray,
    raw_puck_state: np.ndarray,
    raw_puck_xy: np.ndarray,
    non_broadcast: np.ndarray,
    p_free: np.ndarray,
    *,
    cam_target_xy: np.ndarray | None = None,
    cfg: HMMCorridorConfig = DEFAULT_HMM_CORRIDOR_CFG,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute confidence-adaptive 2D HMM gated posteriors and flat-top corridor gates.

    Operates directly on the coarse ``(T, H, W)`` learned spatial posterior
    (typically ``34 x 80``, ``30 in`` cells) strictly over contiguous
    tracker-silent runs anchored by flanking tracked/coasted frames.

    Returns ``(fg_gated, gates)``, both ``(T, H, W)`` float32 arrays.
    ``gates[t]`` lies in ``[cfg.gate_floor, 1.0]`` with a flat top of ``1.0``
    everywhere the temporally smoothed HMM reachability exceeds ``cfg.tau_rel``
    of its frame peak (further modulated by the soft far-off-camera plausibility
    weight when ``cam_target_xy`` is supplied).
    """
    T, H, W = fg_probs.shape
    cell_x = RINK_LENGTH_IN / float(W)
    cell_y = RINK_WIDTH_IN / float(H)
    x_centers = (np.arange(W, dtype=np.float32) + 0.5) * cell_x
    y_centers = (np.arange(H, dtype=np.float32) + 0.5) * cell_y
    uni = 1.0 / float(H * W)
    valid = ~np.asarray(non_broadcast, dtype=bool)
    pf_arr = p_free[:, 0] if p_free.ndim == 2 else p_free

    fg_out = np.asarray(fg_probs, dtype=np.float32).copy()
    gates = np.ones((T, H, W), dtype=np.float32)
    silent_mask = valid & (np.asarray(raw_puck_state) == 0)
    if T == 0 or not bool(silent_mask.any()):
        return fg_out, gates

    use_rounded = rounded_rink_xy_enabled(cfg.rounded_rink_xy)
    rink_mask = _rounded_rink_cell_mask(H, W) if use_rounded else None
    rink_zero = np.float32(0.0)

    # Pre-build coarse emissions and optional soft camera-FOV weights
    em = np.zeros((T, H, W), dtype=np.float32)
    cam_w_arr: list[np.ndarray | None] = [None] * T
    has_cam = cam_target_xy is not None and len(cam_target_xy) == T
    for t in range(T):
        if not bool(valid[t]):
            continue
        rps = int(raw_puck_state[t])
        if rps in (1, 2) and np.isfinite(raw_puck_xy[t, 0]) and np.isfinite(raw_puck_xy[t, 1]):
            sig = 24.0 if rps == 1 else 42.0
            em_a = _gauss_2d_axes(x_centers, y_centers, float(raw_puck_xy[t, 0]), float(raw_puck_xy[t, 1]), sig)
            em[t] = _normalize(np.where(rink_mask, em_a, rink_zero)) if rink_mask is not None else em_a
            continue
        p = fg_out[t]
        if not (float(p.sum()) > 0.0 and np.all(np.isfinite(p))):
            p = np.full((H, W), uni, dtype=np.float32)
        else:
            p = p.copy()
        if rink_mask is not None:
            p = np.where(rink_mask, p, rink_zero)
            fg_out[t] = _normalize(p)
        if has_cam and np.isfinite(cam_target_xy[t, 0]):
            cx = float(cam_target_xy[t, 0])
            excess = np.maximum(0.0, np.abs(x_centers - cx) - cfg.cam_free_radius_in)
            if float(excess.max()) > 0.0:
                w_x = np.maximum(
                    cfg.cam_floor,
                    np.exp(-0.5 * (excess / cfg.cam_sigma_in) ** 2),
                ).astype(np.float32)
                cam_w_arr[t] = w_x
                p = p * w_x[None, :]
        em[t] = _normalize(p)

    def _blur(prob: np.ndarray, p_free_t: float) -> np.ndarray:
        sig = (1.0 - p_free_t) * cfg.sigma_carried_in + p_free_t * cfg.sigma_free_in
        b = gaussian_filter(prob, sigma=(sig / cell_y, sig / cell_x), mode="reflect")
        if cfg.teleport > 0.0:
            return (1.0 - cfg.teleport) * b + cfg.teleport * uni
        return b

    obs_floor = cfg.obs_floor_rel * uni
    blur_sig = (cfg.corridor_blur_in / cell_y, cfg.corridor_blur_in / cell_x)
    tau_rel = max(float(cfg.tau_rel), 1e-6)
    peak_span = cfg.peak_hi - cfg.peak_lo
    use_vit = resolve_viterbi_path_gate(cfg.viterbi_path_gate)
    use_cage = goal_cage_guard_enabled(cfg.goal_cage_guard)
    use_sil_guard = silent_teleport_guard_enabled(cfg.silent_teleport_guard)
    if use_vit or use_cage:
        xx_grid = x_centers[None, :]
        yy_grid = y_centers[:, None]
        vit_obs_floor = float(cfg.viterbi_obs_floor_rel) * uni
        vit_anc_floor = float(cfg.viterbi_anchor_floor_rel) * uni
        vit_max_step_eff = (
            float(cfg.silent_viterbi_max_step_in)
            if (use_vit and use_sil_guard)
            else float(cfg.viterbi_max_step_in)
        )
        vit_rx_base = max(1, int(round(vit_max_step_eff / cell_x)))
        vit_ry_base = max(1, int(round(vit_max_step_eff / cell_y)))
        vit_flat = float(max(cfg.viterbi_gate_flat_in, 0.0))
        vit_gsig = float(max(cfg.viterbi_gate_sigma_in, 12.0))
        vit_gfloor = float(cfg.viterbi_gate_floor)

    t = 0
    while t < T:
        if not bool(silent_mask[t]):
            t += 1
            continue
        t_s = t
        while t < T and bool(silent_mask[t]):
            t += 1
        t_e = t

        lo = t_s - 1 if (t_s > 0 and bool(valid[t_s - 1])) else t_s
        hi = t_e + 1 if (t_e < T and bool(valid[t_e])) else t_e
        L = hi - lo
        if L < 2:
            if cam_w_arr[t_s] is not None:
                g = np.broadcast_to(cam_w_arr[t_s][None, :], (H, W)).astype(np.float32).copy()
                gates[t_s] = g
                fg_out[t_s] = _normalize(fg_out[t_s] * g)
            continue

        has_left_anchor = lo < t_s
        has_right_anchor = hi > t_e
        bwin = int(max(cfg.boundary_window_frames, 0))
        bmax_step = float(cfg.boundary_max_step_in)

        def _grid_peak_xy(prob: np.ndarray) -> tuple[float, float]:
            r_pk, c_pk = np.unravel_index(int(np.argmax(prob)), (H, W))
            return float(x_centers[c_pk]), float(y_centers[r_pk])

        fwd = np.empty((L, H, W), dtype=np.float32)
        cur = em[lo]
        fwd[0] = cur
        for k in range(1, L):
            g_k = lo + k
            pf = float(np.clip(pf_arr[g_k], 0.0, 1.0))
            pred = _blur(cur, pf)
            skip_em = False
            if (
                cfg.boundary_guard
                and has_left_anchor
                and not has_right_anchor
                and bwin > 0
                and g_k >= t_e - bwin
            ):
                px, py = _grid_peak_xy(pred)
                ex, ey = _grid_peak_xy(em[g_k])
                if math.hypot(ex - px, ey - py) > bmax_step:
                    skip_em = True
            cur = _normalize(pred) if skip_em else _normalize(pred * (em[g_k] + obs_floor))
            fwd[k] = cur

        bwd = np.ones((L, H, W), dtype=np.float32)
        cur = np.full((H, W), uni, dtype=np.float32)
        for k in range(L - 1, -1, -1):
            bwd[k] = cur
            if k > 0:
                g_k = lo + k
                pf = float(np.clip(pf_arr[g_k], 0.0, 1.0))
                skip_em = False
                if (
                    cfg.boundary_guard
                    and has_right_anchor
                    and not has_left_anchor
                    and bwin > 0
                    and g_k < t_s + bwin
                    and k < L - 1
                ):
                    px, py = _grid_peak_xy(cur)
                    ex, ey = _grid_peak_xy(em[g_k])
                    if math.hypot(ex - px, ey - py) > bmax_step:
                        skip_em = True
                cur = _blur(cur if skip_em else _normalize(cur * (em[g_k] + obs_floor)), pf)

        for g_t in range(t_s, t_e):
            k = g_t - lo
            s_post = _normalize(fwd[k] * bwd[k])
            if cfg.corridor_blur_in > 0.0:
                s_broad = gaussian_filter(s_post, sigma=blur_sig, mode="reflect")
            else:
                s_broad = s_post
            s_max = float(s_broad.max())
            if s_max > 0.0:
                gate = np.clip((s_broad / s_max) / tau_rel, cfg.gate_floor, 1.0).astype(np.float32)
            else:
                gate = np.ones((H, W), dtype=np.float32)
            if cam_w_arr[g_t] is not None:
                gate = gate * cam_w_arr[g_t][None, :]
            gates[g_t] = gate

            raw_fg = fg_out[g_t]
            raw_gated = raw_fg * gate
            fg_g = _normalize(raw_gated)
            on_unanchored_boundary = (
                cfg.boundary_guard
                and bwin > 0
                and (
                    (has_left_anchor and not has_right_anchor and g_t >= t_e - bwin)
                    or (has_right_anchor and not has_left_anchor and g_t < t_s + bwin)
                    or (not has_left_anchor and not has_right_anchor and (g_t >= t_e - bwin or g_t < t_s + bwin))
                )
            )
            if on_unanchored_boundary:
                # Measure peak confidence INSIDE the reachable corridor on unanchored
                # boundary frames so a crisp out-of-corridor crease spike cannot bypass
                # gate_floor with lam=0, while leaving interior silent frames untouched.
                fg_pk = float(raw_gated.max()) if raw_gated.size > 0 else 0.0
            else:
                fg_pk = float(raw_fg.max()) if raw_fg.size > 0 else 0.0
            if cfg.smooth_max_weight > 0.0 and peak_span > 0.0:
                lam = cfg.smooth_max_weight * float(np.clip((cfg.peak_hi - fg_pk) / peak_span, 0.0, 1.0))
            else:
                lam = 0.0
            if lam > 0.0:
                fg_m = (1.0 - lam) * fg_g + lam * s_post
            else:
                fg_m = fg_g
            if rink_mask is not None:
                fg_m = np.where(rink_mask, fg_m, rink_zero)
            fg_out[g_t] = _normalize(fg_m)

        if (use_vit or use_cage) and L >= 2:
            # Decide whether left/right tracked anchors are consistent with confident silent peaks
            # (uses HMM-gated fg_out peak so a distant ungated secondary lobe cannot drop a real
            # tracked anchor like 2025021014_seg0031 i=99->100, while false raw anchors >360 in
            # away from a confident peak still do not drag the silent run).
            use_l_anc = has_left_anchor
            if use_l_anc and t_s < t_e:
                raw_pk_s = float(fg_probs[t_s].max()) if fg_probs[t_s].size > 0 else 0.0
                if raw_pk_s >= cfg.peak_lo:
                    sx_pk, sy_pk = _grid_peak_xy(fg_out[t_s])
                    lx, ly = float(raw_puck_xy[lo, 0]), float(raw_puck_xy[lo, 1])
                    if math.isfinite(lx) and math.isfinite(ly):
                        if math.hypot(sx_pk - lx, sy_pk - ly) > float(cfg.viterbi_anchor_max_disagree_in):
                            use_l_anc = False
            use_r_anc = has_right_anchor
            if use_r_anc and t_s < t_e:
                raw_pk_e = float(fg_probs[t_e - 1].max()) if fg_probs[t_e - 1].size > 0 else 0.0
                if raw_pk_e >= cfg.peak_lo:
                    ex_pk, ey_pk = _grid_peak_xy(fg_out[t_e - 1])
                    rx_a, ry_a = float(raw_puck_xy[hi - 1, 0]), float(raw_puck_xy[hi - 1, 1])
                    if math.isfinite(rx_a) and math.isfinite(ry_a):
                        if math.hypot(ex_pk - rx_a, ey_pk - ry_a) > float(cfg.viterbi_anchor_max_disagree_in):
                            use_r_anc = False

            v_lo = lo if use_l_anc else t_s
            v_hi = hi if use_r_anc else t_e
            v_L = v_hi - v_lo

            run_vit = use_vit and v_L >= 2
            cage_l = False
            cage_r = False
            cage_crossed = False
            trig = float(cfg.viterbi_trigger_step_in)
            if v_L >= 2 and ((run_vit and trig > 0.0) or use_cage):
                max_pk_step = 0.0
                max_sil_step = 0.0
                min_raw_pk = 1.0
                prev_px: float | None = None
                prev_py: float | None = None
                prev_is_sil = False
                for g_k in range(v_lo, v_hi):
                    is_sil_k = t_s <= g_k < t_e
                    if not is_sil_k:
                        px, py = float(raw_puck_xy[g_k, 0]), float(raw_puck_xy[g_k, 1])
                    else:
                        px, py = _grid_peak_xy(fg_out[g_k])
                        if use_sil_guard and fg_probs[g_k].size > 0:
                            rpk_k = float(fg_probs[g_k].max())
                            if rpk_k < min_raw_pk:
                                min_raw_pk = rpk_k
                    if math.isfinite(px) and math.isfinite(py):
                        if use_cage:
                            if px <= GOAL_LINE_LEFT_X + 60.0 and abs(py - GOAL_CENTER_Y) <= 180.0:
                                cage_l = True
                            if px >= GOAL_LINE_RIGHT_X - 60.0 and abs(py - GOAL_CENTER_Y) <= 180.0:
                                cage_r = True
                        if prev_px is not None and prev_py is not None:
                            d_pk = math.hypot(px - prev_px, py - prev_py)
                            if d_pk > max_pk_step:
                                max_pk_step = d_pk
                            if is_sil_k and prev_is_sil and d_pk > max_sil_step:
                                max_sil_step = d_pk
                            if use_cage and not cage_crossed:
                                if segment_crosses_goal_cage(prev_px, prev_py, px, py):
                                    cage_crossed = True
                    prev_px, prev_py = px, py
                    prev_is_sil = is_sil_k
                if run_vit and trig > 0.0:
                    if use_sil_guard:
                        run_vit = (
                            (max_pk_step > trig)
                            or (max_sil_step > float(cfg.silent_viterbi_trigger_step_in))
                            or (min_raw_pk < float(cfg.silent_viterbi_low_peak_trigger))
                        )
                    else:
                        run_vit = max_pk_step > trig

            # Trigger cage-aware Viterbi strictly when the peak path actually crosses
            # a solid goal-cage wall OR both anchors sit behind the same goal line and
            # a silent peak drifts in front of that goal line.
            silent_front_l = False
            silent_front_r = False
            if use_cage and (cage_l or cage_r) and not cage_crossed:
                for g_k in range(t_s, t_e):
                    sx_k, sy_k = _grid_peak_xy(fg_out[g_k])
                    if sx_k > GOAL_LINE_LEFT_X and sx_k < GOAL_LINE_LEFT_X + 180.0 and abs(sy_k - GOAL_CENTER_Y) <= 120.0:
                        silent_front_l = True
                    if sx_k < GOAL_LINE_RIGHT_X and sx_k > GOAL_LINE_RIGHT_X - 180.0 and abs(sy_k - GOAL_CENTER_Y) <= 120.0:
                        silent_front_r = True
            cage_anchor_behind_l = (
                use_cage
                and silent_front_l
                and use_l_anc
                and use_r_anc
                and math.isfinite(float(raw_puck_xy[v_lo, 0]))
                and math.isfinite(float(raw_puck_xy[v_hi - 1, 0]))
                and float(raw_puck_xy[v_lo, 0]) < GOAL_LINE_LEFT_X - 6.0
                and float(raw_puck_xy[v_hi - 1, 0]) < GOAL_LINE_LEFT_X - 6.0
            )
            cage_anchor_behind_r = (
                use_cage
                and silent_front_r
                and use_l_anc
                and use_r_anc
                and math.isfinite(float(raw_puck_xy[v_lo, 0]))
                and math.isfinite(float(raw_puck_xy[v_hi - 1, 0]))
                and float(raw_puck_xy[v_lo, 0]) > GOAL_LINE_RIGHT_X + 6.0
                and float(raw_puck_xy[v_hi - 1, 0]) > GOAL_LINE_RIGHT_X + 6.0
            )
            run_cage_vit = bool(
                use_cage
                and v_L >= 2
                and (cage_crossed or cage_anchor_behind_l or cage_anchor_behind_r)
                and (cage_l or cage_r)
            )

            if run_vit or run_cage_vit:
                # Physics-constrained 2D Viterbi continuous-path mode selection over [v_lo, v_hi)
                log_obs = np.empty((v_L, H, W), dtype=np.float32)
                cage_pen = np.float32(cfg.goal_cage_barrier_penalty)
                for k in range(v_L):
                    g_k = v_lo + k
                    if g_k < t_s or g_k >= t_e:
                        a_em = em[g_k]
                        c_blk_a = None
                        if run_cage_vit:
                            ax = float(raw_puck_xy[g_k, 0])
                            ay = float(raw_puck_xy[g_k, 1])
                            if math.isfinite(ax) and math.isfinite(ay):
                                c_blk_a = _cage_visibility_mask(x_centers, y_centers, ax, ay)
                                if c_blk_a is not None:
                                    a_em = _normalize(np.where(c_blk_a, np.float32(0.0), a_em))
                        lo_k = np.log(a_em + vit_anc_floor)
                        if c_blk_a is not None:
                            lo_k = np.where(c_blk_a, lo_k - cage_pen, lo_k)
                        if rink_mask is not None:
                            lo_k = np.where(rink_mask, lo_k, np.float32(-1e4))
                        log_obs[k] = lo_k
                    else:
                        lo_k = np.log(fg_out[g_k] + vit_obs_floor)
                        if rink_mask is not None:
                            lo_k = np.where(rink_mask, lo_k, np.float32(-1e4))
                        log_obs[k] = lo_k

                rx_use = vit_rx_base
                ry_use = vit_ry_base
                if use_l_anc and use_r_anc:
                    lx, ly = float(raw_puck_xy[v_lo, 0]), float(raw_puck_xy[v_lo, 1])
                    rx_a, ry_a = float(raw_puck_xy[v_hi - 1, 0]), float(raw_puck_xy[v_hi - 1, 1])
                    if math.isfinite(lx) and math.isfinite(ly) and math.isfinite(rx_a) and math.isfinite(ry_a):
                        steps = max(v_L - 1, 1)
                        req_x = int(math.ceil(abs(rx_a - lx) / (steps * cell_x))) + 1
                        req_y = int(math.ceil(abs(ry_a - ly) / (steps * cell_y))) + 1
                        rx_use = max(rx_use, req_x)
                        ry_use = max(ry_use, req_y)

                if use_sil_guard and run_vit:
                    vit_sig_c = float(cfg.viterbi_sigma_carried_in)
                    vit_sig_f = float(cfg.silent_viterbi_sigma_free_in)
                    vit_sig_lo = float(cfg.silent_viterbi_sigma_low_in)
                    pf_vit = np.empty((v_L,), dtype=np.float32)
                    sig_span = max(vit_sig_f - vit_sig_c, 1e-6)
                    for k in range(v_L):
                        g_k = v_lo + k
                        pf_k = float(np.clip(pf_arr[g_k], 0.0, 1.0))
                        if t_s <= g_k < t_e and vit_sig_lo < vit_sig_f and peak_span > 0.0:
                            rpk_k = float(fg_probs[g_k].max()) if fg_probs[g_k].size > 0 else 0.0
                            cf_k = float(np.clip((rpk_k - cfg.peak_lo) / peak_span, 0.0, 1.0))
                            sf_k = vit_sig_lo + cf_k * (vit_sig_f - vit_sig_lo)
                            st_k = (1.0 - pf_k) * vit_sig_c + pf_k * sf_k
                            pf_vit[k] = float(np.clip((st_k - vit_sig_c) / sig_span, 0.0, 1.0))
                        else:
                            pf_vit[k] = pf_k
                else:
                    vit_sig_f = float(cfg.viterbi_sigma_free_in)
                    pf_vit = pf_arr[v_lo:v_hi]

                path_r, path_c = _decode_viterbi_path_2d(
                    log_obs,
                    pf_vit,
                    cell_x,
                    cell_y,
                    sigma_carried_in=float(cfg.viterbi_sigma_carried_in),
                    sigma_free_in=vit_sig_f,
                    rx_max=rx_use,
                    ry_max=ry_use,
                    cage_barrier_ends=(cage_l, cage_r) if (use_cage and (cage_l or cage_r)) else (False, False),
                    cage_barrier_penalty=float(cfg.goal_cage_barrier_penalty),
                )
                inv2_g = -0.5 / (vit_gsig * vit_gsig)
                vit_tight_flat = float(max(cfg.silent_viterbi_tight_flat_in, 0.0))
                vit_tight_gsig = float(max(cfg.silent_viterbi_tight_sigma_in, 12.0))
                inv2_g_tight = -0.5 / (vit_tight_gsig * vit_tight_gsig)
                lock_dev = float(cfg.silent_viterbi_lock_dev_in)
                lock_low_pk = float(cfg.silent_viterbi_lock_low_peak)
                for g_t in range(t_s, t_e):
                    k = g_t - v_lo
                    vx = float(x_centers[path_c[k]])
                    vy = float(y_centers[path_r[k]])
                    # When triggered solely by goal-cage barrier (no >320 in teleport),
                    # restrict gating to frames inside the goal-cage end zone so mid-ice
                    # silent frames remain 100% untouched.
                    if not run_vit:
                        pk_x, _ = _grid_peak_xy(fg_out[g_t])
                        in_end_zone = (
                            (cage_l and (vx <= GOAL_LINE_LEFT_X + 180.0 or pk_x <= GOAL_LINE_LEFT_X + 180.0))
                            or (cage_r and (vx >= GOAL_LINE_RIGHT_X - 180.0 or pk_x >= GOAL_LINE_RIGHT_X - 180.0))
                        )
                        if not in_end_zone:
                            continue
                    dist = np.hypot(xx_grid - vx, yy_grid - vy)
                    if use_sil_guard and run_vit:
                        pk_x, pk_y = _grid_peak_xy(fg_out[g_t])
                        rpk_t = float(fg_probs[g_t].max()) if fg_probs[g_t].size > 0 else 0.0
                        use_tight = (math.hypot(pk_x - vx, pk_y - vy) > lock_dev) or (rpk_t < lock_low_pk)
                        if use_tight:
                            excess = np.maximum(0.0, dist - vit_tight_flat)
                            g_path = np.maximum(vit_gfloor, np.exp((excess * excess) * inv2_g_tight)).astype(np.float32)
                        else:
                            excess = np.maximum(0.0, dist - vit_flat)
                            g_path = np.maximum(vit_gfloor, np.exp((excess * excess) * inv2_g)).astype(np.float32)
                    else:
                        excess = np.maximum(0.0, dist - vit_flat)
                        g_path = np.maximum(vit_gfloor, np.exp((excess * excess) * inv2_g)).astype(np.float32)
                    if run_cage_vit:
                        c_blk = _cage_visibility_mask(x_centers, y_centers, vx, vy)
                        if c_blk is not None:
                            g_path = np.where(c_blk, np.float32(vit_gfloor), g_path)
                    gates[g_t] = gates[g_t] * g_path
                    fg_v = fg_out[g_t] * g_path
                    if rink_mask is not None:
                        fg_v = np.where(rink_mask, fg_v, rink_zero)
                    fg_out[g_t] = _normalize(fg_v)

    return fg_out, gates


def guard_10hz_boundary_teleports(
    puck_xy: np.ndarray,
    puck_conf: np.ndarray,
    non_broadcast: np.ndarray,
    puck_state: np.ndarray | None = None,
    *,
    cfg: HMMCorridorConfig = DEFAULT_HMM_CORRIDOR_CFG,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Suppress physically-impossible 10 Hz teleports at cutaway/segment boundaries
    and isolated 1-2 frame interior boomerang spikes.

    Operates strictly on the final 10 Hz ``puck_xy`` stream (never mutating 30 Hz
    ``puck_retracked``, ownership, possession, or pass outputs). Even the hardest
    recorded NHL slap shot (~109 mph = 192 in per 0.1 s) cannot exceed
    ``cfg.boundary_max_step_in`` (400 in / 0.1 s = 227 mph) in a single step.
    Returns ``(xy_out, conf_out, n_repaired)``.
    """
    xy_out = np.asarray(puck_xy, dtype=np.float32).copy()
    conf_out = np.asarray(puck_conf, dtype=np.float32).copy()
    T = int(len(xy_out))
    if not cfg.boundary_guard or T < 2:
        return xy_out, conf_out, 0

    nb = np.asarray(non_broadcast, dtype=bool)
    valid = (~nb) & np.isfinite(xy_out[:, 0]) & np.isfinite(xy_out[:, 1])
    pst = np.asarray(puck_state, dtype=np.int8) if puck_state is not None else np.zeros((T,), dtype=np.int8)
    use_vit = resolve_viterbi_path_gate(cfg.viterbi_path_gate)
    use_seam = seam_continuity_guard_enabled(cfg.seam_continuity_guard)
    use_sil_guard = silent_teleport_guard_enabled(cfg.silent_teleport_guard)
    pst_eff = pst.copy() if use_seam else pst
    bwin = int(max(cfg.boundary_window_frames, 0))
    bmax = float(cfg.boundary_max_step_in)
    ispike = float(cfg.continuity_boomerang_dist_in if use_vit else cfg.interior_spike_dist_in)
    ichord = float(cfg.interior_chord_max_in)
    dconf = float(cfg.boundary_decay_conf)
    cmax = float(cfg.continuity_max_step_in)
    cbridge = float(
        cfg.silent_continuity_bridge_step_in
        if (use_vit and use_sil_guard)
        else cfg.continuity_bridge_step_in
    )
    tail_max = int(max(cfg.boundary_tail_max_frames, bwin))
    smax = float(cfg.seam_max_step_in)
    sbridge = float(cfg.seam_bridge_step_in)
    s_span = int(max(cfg.seam_max_span_frames, 2))
    shold = int(max(cfg.seam_tail_hold_max_frames, 0))
    repaired = 0

    t = 0
    while t < T:
        if not bool(valid[t]):
            t += 1
            continue
        r0 = t
        while t < T and bool(valid[t]):
            t += 1
        r1 = t
        if r1 - r0 < 2:
            continue

        # 1. Interior 1-frame physically-impossible boomerang spikes (before boundary holds
        # so spikes inside the leading/trailing window get midpoint interpolation instead of hold)
        for idx in range(r0 + 1, r1 - 1):
            d_chord = math.hypot(
                float(xy_out[idx + 1, 0] - xy_out[idx - 1, 0]),
                float(xy_out[idx + 1, 1] - xy_out[idx - 1, 1]),
            )
            if d_chord > ichord:
                continue
            d_prev = math.hypot(
                float(xy_out[idx, 0] - xy_out[idx - 1, 0]),
                float(xy_out[idx, 1] - xy_out[idx - 1, 1]),
            )
            d_next = math.hypot(
                float(xy_out[idx + 1, 0] - xy_out[idx, 0]),
                float(xy_out[idx + 1, 1] - xy_out[idx, 1]),
            )
            if min(d_prev, d_next) > ispike:
                xy_out[idx] = 0.5 * (xy_out[idx - 1] + xy_out[idx + 1])
                conf_out[idx] = min(float(conf_out[idx]), dconf)
                if use_seam and int(pst_eff[idx - 1]) == 0 and int(pst_eff[idx + 1]) == 0:
                    pst_eff[idx] = 0
                repaired += 1

        # 2. Interior 2-frame silent boomerang spikes (and, when seam guard is active,
        # 2-frame discordant tracked/coasted boomerang stubs strictly flanked by silent frames)
        for idx in range(r0 + 1, r1 - 2):
            is_sil_pair = int(pst_eff[idx]) == 0 and int(pst_eff[idx + 1]) == 0
            is_stub_pair = (
                use_seam
                and (not is_sil_pair)
                and int(pst_eff[idx - 1]) == 0
                and int(pst_eff[idx + 2]) == 0
            )
            if not is_sil_pair and not is_stub_pair:
                continue
            d_chord = math.hypot(
                float(xy_out[idx + 2, 0] - xy_out[idx - 1, 0]),
                float(xy_out[idx + 2, 1] - xy_out[idx - 1, 1]),
            )
            if d_chord > ichord * 1.35:
                continue
            d0a = math.hypot(float(xy_out[idx, 0] - xy_out[idx - 1, 0]), float(xy_out[idx, 1] - xy_out[idx - 1, 1]))
            d0b = math.hypot(float(xy_out[idx, 0] - xy_out[idx + 2, 0]), float(xy_out[idx, 1] - xy_out[idx + 2, 1]))
            d1a = math.hypot(float(xy_out[idx + 1, 0] - xy_out[idx - 1, 0]), float(xy_out[idx + 1, 1] - xy_out[idx - 1, 1]))
            d1b = math.hypot(float(xy_out[idx + 1, 0] - xy_out[idx + 2, 0]), float(xy_out[idx + 1, 1] - xy_out[idx + 2, 1]))
            thr_2f = ispike if is_sil_pair else bmax
            if min(d0a, d0b) > thr_2f and min(d1a, d1b) > thr_2f:
                xy_out[idx] = (2.0 / 3.0) * xy_out[idx - 1] + (1.0 / 3.0) * xy_out[idx + 2]
                xy_out[idx + 1] = (1.0 / 3.0) * xy_out[idx - 1] + (2.0 / 3.0) * xy_out[idx + 2]
                conf_out[idx] = min(float(conf_out[idx]), dconf)
                conf_out[idx + 1] = min(float(conf_out[idx + 1]), dconf)
                if is_stub_pair:
                    pst_eff[idx] = 0
                    pst_eff[idx + 1] = 0
                repaired += 2

        # 3. Trailing boundary window (immediately before non_broadcast=True or segment end)
        if bwin > 0:
            tail_start = max(r0 + 1, r1 - bwin)
            if use_vit and tail_max > bwin:
                # Extend across contiguous silent-to-silent frames touching r1 up to tail_max
                s_tail = r1
                lim_tail = max(r0 + 1, r1 - tail_max)
                while s_tail > lim_tail and int(pst_eff[s_tail - 1]) == 0:
                    s_tail -= 1
                # Require prev frame to also be silent outside the strict bwin window
                # so a distant false anchor cannot hold a crisp unanchored silent run.
                ext_start = max(r0 + 1, s_tail + (1 if s_tail > r0 and int(pst_eff[s_tail - 1]) != 0 else 0))
                tail_start = min(tail_start, ext_start)
            for idx in range(tail_start, r1):
                thr = cmax if (use_vit and int(pst_eff[idx]) == 0) else bmax
                d = math.hypot(
                    float(xy_out[idx, 0] - xy_out[idx - 1, 0]),
                    float(xy_out[idx, 1] - xy_out[idx - 1, 1]),
                )
                if d > thr:
                    xy_out[idx] = xy_out[idx - 1]
                    conf_out[idx] = min(float(conf_out[idx]), dconf)
                    repaired += 1

            # 4. Leading boundary window (immediately after non_broadcast=True or segment start)
            head_end = min(r1 - 1, r0 + bwin)
            if use_vit and tail_max > bwin:
                s_head = r0
                lim_head = min(r1 - 1, r0 + tail_max)
                while s_head < lim_head and int(pst_eff[s_head]) == 0:
                    s_head += 1
                ext_end = min(r1 - 1, s_head - (1 if s_head < r1 and int(pst_eff[s_head]) != 0 else 0))
                head_end = max(head_end, ext_end)
            for idx in range(head_end - 1, r0 - 1, -1):
                thr = cmax if (use_vit and int(pst_eff[idx]) == 0) else bmax
                d = math.hypot(
                    float(xy_out[idx, 0] - xy_out[idx + 1, 0]),
                    float(xy_out[idx, 1] - xy_out[idx + 1, 1]),
                )
                if d > thr:
                    xy_out[idx] = xy_out[idx + 1]
                    conf_out[idx] = min(float(conf_out[idx]), dconf)
                    repaired += 1

        # 5. Post-blend silent-run & short flanked anchor-transition continuity guard
        if use_vit:
            anc_gap_max = int(max(cfg.continuity_anchor_gap_max_frames, 0))
            anc_gap_step = float(cfg.continuity_anchor_gap_max_step_in)
            s = r0
            while s < r1:
                if int(pst_eff[s]) != 0:
                    s += 1
                    continue
                s0 = s
                while s < r1 and int(pst_eff[s]) == 0:
                    s += 1
                s1 = s
                has_l = s0 > r0
                has_r = s1 < r1
                # Short 2-sided flanked silent gap whose anchors are physically reachable
                # across a large displacement (d_anc > cmax, e.g. fast cross-ice play in
                # 2025020845_seg0031 i=11..14) where a single step absorbed >cmax:
                # prevents false raw-anchor sandwiches (small d_anc) from clobbering real silent play.
                bridge_short_flanked = False
                if has_l and has_r and (s1 - s0) <= anc_gap_max:
                    d_anc = math.hypot(
                        float(xy_out[s1, 0] - xy_out[s0 - 1, 0]),
                        float(xy_out[s1, 1] - xy_out[s0 - 1, 1]),
                    )
                    if (
                        d_anc > cmax
                        and (d_anc / float(s1 - s0 + 1)) <= anc_gap_step
                        and float(np.min(conf_out[s0:s1])) < 0.65
                    ):
                        bridge_short_flanked = True
                if bridge_short_flanked:
                    has_bad_step = False
                    for j_chk in range(s0, s1 + 1):
                        if math.hypot(
                            float(xy_out[j_chk, 0] - xy_out[j_chk - 1, 0]),
                            float(xy_out[j_chk, 1] - xy_out[j_chk - 1, 1]),
                        ) > cmax:
                            has_bad_step = True
                            break
                    if has_bad_step:
                        span = float(s1 - (s0 - 1))
                        for k in range(s0, s1):
                            frac = (k - (s0 - 1)) / span
                            xy_out[k] = (1.0 - frac) * xy_out[s0 - 1] + frac * xy_out[s1]
                            conf_out[k] = min(float(conf_out[k]), dconf)
                            repaired += 1
                        continue

                lo_lim = s0 - 1 if has_l else s0
                hi_lim = s1 if has_r else (s1 - 1)
                j = s0 + 1
                while j < s1:
                    d_step = math.hypot(
                        float(xy_out[j, 0] - xy_out[j - 1, 0]),
                        float(xy_out[j, 1] - xy_out[j - 1, 1]),
                    )
                    if d_step <= cmax:
                        j += 1
                        continue
                    # Expand minimal silent bridge [u, v] around (j-1, j) without mutating anchors
                    u = j - 1
                    v = j
                    max_span = 12
                    while (v - u) < max_span:
                        avg = math.hypot(
                            float(xy_out[v, 0] - xy_out[u, 0]),
                            float(xy_out[v, 1] - xy_out[u, 1]),
                        ) / float(v - u)
                        if avg <= cbridge:
                            break
                        can_l = u > lo_lim and int(pst_eff[u]) == 0
                        can_r = v < hi_lim and int(pst_eff[v]) == 0
                        if not can_l and not can_r:
                            break
                        if can_l and can_r:
                            avg_l = math.hypot(
                                float(xy_out[v, 0] - xy_out[u - 1, 0]),
                                float(xy_out[v, 1] - xy_out[u - 1, 1]),
                            ) / float(v - (u - 1))
                            avg_r = math.hypot(
                                float(xy_out[v + 1, 0] - xy_out[u, 0]),
                                float(xy_out[v + 1, 1] - xy_out[u, 1]),
                            ) / float((v + 1) - u)
                            if avg_l <= avg_r:
                                u -= 1
                            else:
                                v += 1
                        elif can_l:
                            u -= 1
                        else:
                            v += 1

                    span_dist = math.hypot(
                        float(xy_out[v, 0] - xy_out[u, 0]),
                        float(xy_out[v, 1] - xy_out[u, 1]),
                    )
                    if v - u >= 2 and (span_dist / float(v - u)) <= cmax:
                        for k in range(u + 1, v):
                            if int(pst_eff[k]) == 0:
                                frac = (k - u) / float(v - u)
                                xy_out[k] = (1.0 - frac) * xy_out[u] + frac * xy_out[v]
                                conf_out[k] = min(float(conf_out[k]), dconf)
                                repaired += 1
                        j = max(j + 1, v)
                    elif not has_r and has_l and int(pst_eff[j]) == 0:
                        for k in range(j, s1):
                            xy_out[k] = xy_out[j - 1]
                            conf_out[k] = min(float(conf_out[k]), dconf)
                            repaired += 1
                        break
                    elif not has_l and has_r and int(pst_eff[j - 1]) == 0:
                        for k in range(s0, j):
                            xy_out[k] = xy_out[j]
                            conf_out[k] = min(float(conf_out[k]), dconf)
                            repaired += 1
                        j += 1
                    elif v - u >= 2 and int(pst_eff[j - 1]) == 0 and int(pst_eff[j]) == 0:
                        for k in range(u + 1, v):
                            if int(pst_eff[k]) == 0:
                                frac = (k - u) / float(v - u)
                                xy_out[k] = (1.0 - frac) * xy_out[u] + frac * xy_out[v]
                                conf_out[k] = min(float(conf_out[k]), dconf)
                                repaired += 1
                        j = max(j + 1, v)
                    else:
                        j += 1

                # 5a. Mid-gap silent-only teleport, low-conf boomerang & empty-ice zigzag guard
                # (runs strictly on interior silent frames before seam_continuity_guard so it
                # never mutates tracked/coasted anchors, never re-expands seam ramps, and leaves
                # genuine high-confidence 192 in/0.1s slap shots 100% untouched).
                if use_sil_guard:
                    sil_low_tau = float(cfg.silent_low_conf_thresh)
                    sil_boom_d = float(cfg.silent_boomerang_dist_in)
                    sil_boom_ch = float(cfg.silent_boomerang_chord_in)
                    sil_max_lo = float(cfg.silent_step_low_conf_max_in)
                    sil_max_hi = float(cfg.silent_step_hi_conf_max_in)
                    sil_br = float(cfg.silent_bridge_step_in)
                    if sil_boom_d > 0.0:
                        for idx in range(max(r0 + 1, s0), min(r1 - 1, s1)):
                            if int(pst_eff[idx]) != 0 or float(conf_out[idx]) >= sil_low_tau:
                                continue
                            d_ch = math.hypot(
                                float(xy_out[idx + 1, 0] - xy_out[idx - 1, 0]),
                                float(xy_out[idx + 1, 1] - xy_out[idx - 1, 1]),
                            )
                            if d_ch > sil_boom_ch:
                                continue
                            dp = math.hypot(
                                float(xy_out[idx, 0] - xy_out[idx - 1, 0]),
                                float(xy_out[idx, 1] - xy_out[idx - 1, 1]),
                            )
                            dn = math.hypot(
                                float(xy_out[idx + 1, 0] - xy_out[idx, 0]),
                                float(xy_out[idx + 1, 1] - xy_out[idx, 1]),
                            )
                            if min(dp, dn) > sil_boom_d:
                                xy_out[idx] = 0.5 * (xy_out[idx - 1] + xy_out[idx + 1])
                                conf_out[idx] = min(float(conf_out[idx]), dconf)
                                repaired += 1
                        for idx in range(max(r0 + 1, s0), min(r1 - 2, s1 - 1)):
                            if int(pst_eff[idx]) != 0 or int(pst_eff[idx + 1]) != 0:
                                continue
                            if min(float(conf_out[idx]), float(conf_out[idx + 1])) >= sil_low_tau:
                                continue
                            d_ch = math.hypot(
                                float(xy_out[idx + 2, 0] - xy_out[idx - 1, 0]),
                                float(xy_out[idx + 2, 1] - xy_out[idx - 1, 1]),
                            )
                            if d_ch > sil_boom_ch * 1.35:
                                continue
                            d0a = math.hypot(float(xy_out[idx, 0] - xy_out[idx - 1, 0]), float(xy_out[idx, 1] - xy_out[idx - 1, 1]))
                            d0b = math.hypot(float(xy_out[idx, 0] - xy_out[idx + 2, 0]), float(xy_out[idx, 1] - xy_out[idx + 2, 1]))
                            d1a = math.hypot(float(xy_out[idx + 1, 0] - xy_out[idx - 1, 0]), float(xy_out[idx + 1, 1] - xy_out[idx - 1, 1]))
                            d1b = math.hypot(float(xy_out[idx + 1, 0] - xy_out[idx + 2, 0]), float(xy_out[idx + 1, 1] - xy_out[idx + 2, 1]))
                            if min(d0a, d0b) > sil_boom_d and min(d1a, d1b) > sil_boom_d:
                                xy_out[idx] = (2.0 / 3.0) * xy_out[idx - 1] + (1.0 / 3.0) * xy_out[idx + 2]
                                xy_out[idx + 1] = (1.0 / 3.0) * xy_out[idx - 1] + (2.0 / 3.0) * xy_out[idx + 2]
                                conf_out[idx] = min(float(conf_out[idx]), dconf)
                                conf_out[idx + 1] = min(float(conf_out[idx + 1]), dconf)
                                repaired += 2

                    j_s = s0 + 1
                    while j_s < s1:
                        d_st = math.hypot(
                            float(xy_out[j_s, 0] - xy_out[j_s - 1, 0]),
                            float(xy_out[j_s, 1] - xy_out[j_s - 1, 1]),
                        )
                        min_c = min(float(conf_out[j_s - 1]), float(conf_out[j_s]))
                        thr_s = sil_max_lo if min_c < sil_low_tau else sil_max_hi
                        if d_st <= thr_s:
                            j_s += 1
                            continue
                        u_i = j_s - 1
                        v_i = j_s
                        while (v_i - u_i) < 10:
                            avg_i = math.hypot(
                                float(xy_out[v_i, 0] - xy_out[u_i, 0]),
                                float(xy_out[v_i, 1] - xy_out[u_i, 1]),
                            ) / float(v_i - u_i)
                            if avg_i <= sil_br:
                                break
                            can_l = u_i > s0
                            can_r = v_i < s1 - 1
                            if not can_l and not can_r:
                                break
                            if can_l and can_r:
                                if float(conf_out[u_i - 1]) <= float(conf_out[v_i + 1]):
                                    u_i -= 1
                                else:
                                    v_i += 1
                            elif can_l:
                                u_i -= 1
                            else:
                                v_i += 1
                        if v_i - u_i >= 2:
                            for k in range(u_i + 1, v_i):
                                frac = (k - u_i) / float(v_i - u_i)
                                xy_out[k] = (1.0 - frac) * xy_out[u_i] + frac * xy_out[v_i]
                                conf_out[k] = min(float(conf_out[k]), dconf)
                                repaired += 1
                            j_s = max(j_s + 1, v_i)
                        else:
                            j_s += 1

                    zz_tau = float(cfg.silent_zigzag_conf_thresh)
                    zz_alpha = float(cfg.silent_zigzag_alpha)
                    if zz_tau > 0.0 and zz_alpha > 0.0:
                        zz_cos = float(cfg.silent_zigzag_cos_max)
                        z0 = max(r0 + 1, s0)
                        z1 = min(r1 - 1, s1)
                        if z1 > z0:
                            xy_snap = xy_out[z0 - 1 : z1 + 1].copy()
                            for idx in range(z0, z1):
                                if int(pst_eff[idx]) != 0:
                                    continue
                                c_i = float(conf_out[idx])
                                if c_i >= zz_tau:
                                    continue
                                loc = idx - (z0 - 1)
                                v1x = float(xy_snap[loc, 0] - xy_snap[loc - 1, 0])
                                v1y = float(xy_snap[loc, 1] - xy_snap[loc - 1, 1])
                                v2x = float(xy_snap[loc + 1, 0] - xy_snap[loc, 0])
                                v2y = float(xy_snap[loc + 1, 1] - xy_snap[loc, 1])
                                l1 = math.hypot(v1x, v1y)
                                l2 = math.hypot(v2x, v2y)
                                if l1 > 20.0 and l2 > 20.0:
                                    cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
                                    if cos_a < zz_cos:
                                        w_z = min(max(zz_alpha * (1.0 - c_i / zz_tau), 0.0), 0.75)
                                        mid = 0.5 * (xy_snap[loc - 1] + xy_snap[loc + 1])
                                        xy_out[idx] = (1.0 - w_z) * xy_snap[loc] + w_z * mid
                                        repaired += 1

                # 5b. Tracked/coasted <-> silent seam continuity guard: check left seam
                # (s0 - 1 -> s0) and right seam (s1 - 1 -> s1) without mutating anchors.
                if use_seam:
                    if has_l:
                        d_left = math.hypot(
                            float(xy_out[s0, 0] - xy_out[s0 - 1, 0]),
                            float(xy_out[s0, 1] - xy_out[s0 - 1, 1]),
                        )
                        if d_left > smax:
                            if (not has_r) and (s1 - s0) <= shold:
                                for k in range(s0, s1):
                                    xy_out[k] = xy_out[s0 - 1]
                                    conf_out[k] = min(float(conf_out[k]), dconf)
                                    repaired += 1
                            else:
                                u_s = s0 - 1
                                v_s = min(hi_lim, s0 + 1)
                                v_lim = min(hi_lim, u_s + s_span)
                                while v_s < v_lim:
                                    avg_s = math.hypot(
                                        float(xy_out[v_s, 0] - xy_out[u_s, 0]),
                                        float(xy_out[v_s, 1] - xy_out[u_s, 1]),
                                    ) / float(v_s - u_s)
                                    if avg_s <= sbridge:
                                        break
                                    v_s += 1
                                if v_s - u_s >= 2:
                                    for k in range(u_s + 1, v_s):
                                        if int(pst_eff[k]) == 0:
                                            frac = (k - u_s) / float(v_s - u_s)
                                            xy_out[k] = (1.0 - frac) * xy_out[u_s] + frac * xy_out[v_s]
                                            conf_out[k] = min(float(conf_out[k]), dconf)
                                            repaired += 1
                                elif not has_r:
                                    xy_out[s0] = xy_out[s0 - 1]
                                    conf_out[s0] = min(float(conf_out[s0]), dconf)
                                    repaired += 1

                    if has_r:
                        d_right = math.hypot(
                            float(xy_out[s1, 0] - xy_out[s1 - 1, 0]),
                            float(xy_out[s1, 1] - xy_out[s1 - 1, 1]),
                        )
                        if d_right > smax:
                            if (not has_l) and (s1 - s0) <= shold:
                                for k in range(s0, s1):
                                    xy_out[k] = xy_out[s1]
                                    conf_out[k] = min(float(conf_out[k]), dconf)
                                    repaired += 1
                            else:
                                v_s = s1
                                u_s = max(lo_lim, s1 - 2)
                                u_lim = max(lo_lim, v_s - s_span)
                                while u_s > u_lim:
                                    avg_s = math.hypot(
                                        float(xy_out[v_s, 0] - xy_out[u_s, 0]),
                                        float(xy_out[v_s, 1] - xy_out[u_s, 1]),
                                    ) / float(v_s - u_s)
                                    if avg_s <= sbridge:
                                        break
                                    u_s -= 1
                                if v_s - u_s >= 2:
                                    for k in range(u_s + 1, v_s):
                                        if int(pst_eff[k]) == 0:
                                            frac = (k - u_s) / float(v_s - u_s)
                                            xy_out[k] = (1.0 - frac) * xy_out[u_s] + frac * xy_out[v_s]
                                            conf_out[k] = min(float(conf_out[k]), dconf)
                                            repaired += 1
                                elif not has_l:
                                    xy_out[s1 - 1] = xy_out[s1]
                                    conf_out[s1 - 1] = min(float(conf_out[s1 - 1]), dconf)
                                    repaired += 1

        # 6. Post-blend 10 Hz silent-run physical goal-cage tunnel repair
        if goal_cage_guard_enabled(cfg.goal_cage_guard):
            s = r0
            while s < r1:
                if int(pst_eff[s]) != 0:
                    s += 1
                    continue
                s0 = s
                while s < r1 and int(pst_eff[s]) == 0:
                    s += 1
                s1 = s
                has_l = s0 > r0
                has_r = s1 < r1
                lo_lim = s0 - 1 if has_l else s0
                hi_lim = s1 if has_r else (s1 - 1)
                if hi_lim <= lo_lim:
                    continue

                # Fast check: does any step in [lo_lim, hi_lim] cross a solid goal-cage wall?
                cross_steps: list[int] = []
                for j_chk in range(lo_lim + 1, hi_lim + 1):
                    if segment_crosses_goal_cage(
                        float(xy_out[j_chk - 1, 0]),
                        float(xy_out[j_chk - 1, 1]),
                        float(xy_out[j_chk, 0]),
                        float(xy_out[j_chk, 1]),
                    ):
                        cross_steps.append(j_chk)
                if not cross_steps:
                    continue

                # Case A: Both flanking tracked/coasted anchors sit strictly behind the same
                # goal line (gap <= 2.0 s) and their direct behind-net chord does not cross
                # the cage -> silent excursion through the solid net mesh is repaired cleanly
                # along the behind-net chord (e.g. 2025021271 seg29 f288006..288054).
                if has_l and has_r and (s1 - s0) <= 20:
                    lx, ly = float(xy_out[s0 - 1, 0]), float(xy_out[s0 - 1, 1])
                    rx_a, ry_a = float(xy_out[s1, 0]), float(xy_out[s1, 1])
                    both_behind_l = (lx < GOAL_LINE_LEFT_X - 6.0) and (rx_a < GOAL_LINE_LEFT_X - 6.0)
                    both_behind_r = (lx > GOAL_LINE_RIGHT_X + 6.0) and (rx_a > GOAL_LINE_RIGHT_X + 6.0)
                    if (both_behind_l or both_behind_r) and not segment_crosses_goal_cage(lx, ly, rx_a, ry_a):
                        span = float(s1 - (s0 - 1))
                        for k in range(s0, s1):
                            frac = (k - (s0 - 1)) / span
                            xy_out[k] = (1.0 - frac) * xy_out[s0 - 1] + frac * xy_out[s1]
                            conf_out[k] = min(float(conf_out[k]), dconf)
                            repaired += 1
                        continue

                # Case B: Single-step or wraparound silent cage tunnel -> expand minimal
                # non-crossing bridge or route smoothly around the nearer goal post.
                j = lo_lim + 1
                while j <= hi_lim:
                    if not segment_crosses_goal_cage(
                        float(xy_out[j - 1, 0]),
                        float(xy_out[j - 1, 1]),
                        float(xy_out[j, 0]),
                        float(xy_out[j, 1]),
                    ):
                        j += 1
                        continue
                    u = j - 1
                    v = j
                    found_chord = False
                    while (v - u) < 10:
                        if not segment_crosses_goal_cage(
                            float(xy_out[u, 0]),
                            float(xy_out[u, 1]),
                            float(xy_out[v, 0]),
                            float(xy_out[v, 1]),
                        ):
                            found_chord = True
                            break
                        can_l = u > lo_lim and int(pst_eff[u]) == 0
                        can_r = v < hi_lim and int(pst_eff[v]) == 0
                        if not can_l and not can_r:
                            break
                        if can_l:
                            u -= 1
                        if can_r and not segment_crosses_goal_cage(
                            float(xy_out[u, 0]),
                            float(xy_out[u, 1]),
                            float(xy_out[v, 0]),
                            float(xy_out[v, 1]),
                        ):
                            found_chord = True
                            break
                        if can_r:
                            v += 1
                    if found_chord and (v - u) >= 2:
                        for k in range(u + 1, v):
                            if int(pst_eff[k]) == 0:
                                frac = (k - u) / float(v - u)
                                xy_out[k] = (1.0 - frac) * xy_out[u] + frac * xy_out[v]
                                conf_out[k] = min(float(conf_out[k]), dconf)
                                repaired += 1
                        j = max(j + 1, v)
                        continue
                    # Route silent interior frames cleanly around the nearer goal post
                    if (v - u) >= 2:
                        ux, uy = float(xy_out[u, 0]), float(xy_out[u, 1])
                        vx, vy = float(xy_out[v, 0]), float(xy_out[v, 1])
                        is_left_end = 0.5 * (ux + vx) < 0.5 * RINK_LENGTH_IN
                        x_post = GOAL_LINE_LEFT_X if is_left_end else GOAL_LINE_RIGHT_X
                        y_post = (
                            (GOAL_POST_Y_LO - 18.0)
                            if 0.5 * (uy + vy) <= GOAL_CENTER_Y
                            else (GOAL_POST_Y_HI + 18.0)
                        )
                        if not segment_crosses_goal_cage(ux, uy, x_post, y_post) and not segment_crosses_goal_cage(
                            x_post, y_post, vx, vy
                        ):
                            mid_k = 0.5 * (u + v)
                            wp = np.array([x_post, y_post], dtype=np.float32)
                            for k in range(u + 1, v):
                                if int(pst_eff[k]) != 0:
                                    continue
                                if k <= mid_k:
                                    frac = (k - u) / max(mid_k - u, 1.0)
                                    xy_out[k] = (1.0 - frac) * xy_out[u] + frac * wp
                                else:
                                    frac = (k - mid_k) / max(v - mid_k, 1.0)
                                    xy_out[k] = (1.0 - frac) * wp + frac * xy_out[v]
                                conf_out[k] = min(float(conf_out[k]), dconf)
                                repaired += 1
                            j = max(j + 1, v)
                            continue
                    j += 1

    return xy_out, conf_out, repaired


def reconstruct_unified_xy(
    *,
    times: np.ndarray,                 # (T,)
    video_times: np.ndarray,           # (T,)
    non_broadcast: np.ndarray,         # (T,) bool
    player_xy: np.ndarray,             # (T, K, 2)
    player_present: np.ndarray,        # (T, K) bool
    own_probs: np.ndarray,             # (T, K+1)
    stick_off: np.ndarray,             # (T, K, 2)
    free_xy: np.ndarray,               # (T, 2)
    raw_puck_state: np.ndarray,        # (T,) 0=silent, 1=tracked, 2=coasted, 3=non_broadcast
    raw_puck_xy: np.ndarray,           # (T, 2)
    cand_ts: list[float] | None = None,
    cand_lists: list[list[tuple[float, float, float]]] | None = None,
    maps: ClipMaps | None = None,
    free_grid_probs: np.ndarray | None = None,   # (T, H_g, W_g) optional learned 2D density
    release_probs: np.ndarray | None = None,     # (T, K) optional
    receive_probs: np.ndarray | None = None,     # (T, K) optional
    cam_target_xy: np.ndarray | None = None,     # (T, 2) optional camera aim in rink inches
    cfg: UnifiedXYConfig = DEFAULT_UNIFIED_CFG,
) -> dict[str, Any]:
    """Run unified entity-guided 2D posterior + ballistic corridor reconstruction.

    Returns a dict with:
    - ``xy``: ``(T, 2)`` float32 continuous rink-inch puck coordinates
    - ``confidence``: ``(T,)`` float32 calibrated 72-inch posterior mass
    - ``mode``: list of str per frame (``tracked``, ``coasted``, ``carried``,
      ``same_carry``, ``bridge``, ``posterior``, ``non_broadcast``)
    """
    T = int(len(times))
    K = int(player_xy.shape[1])
    grid = maps.grid if maps is not None else DEFAULT_GRID
    H, W = grid.shape
    cell_in = float(grid.cell_in)
    est_cfg = OccupancyConfig(cell_in=cell_in, refine_cells=3, confidence_radius_in=72.0)
    uni = 1.0 / float(H * W)

    # Optional confidence-adaptive coarse-grid 2D HMM corridor gating on silent runs
    fg_use = free_grid_probs
    if cfg.hmm_corridor_gate and fg_use is not None and T >= 1:
        fg_use, _ = compute_hmm_corridor_gates(
            fg_use,
            raw_puck_state,
            raw_puck_xy,
            non_broadcast,
            own_probs,
            cam_target_xy=cam_target_xy,
            cfg=cfg.hmm_corridor_cfg,
        )

    # Pre-align occupancy maps and optional learned free_grid maps to grid shape (H, W)
    occ_maps_list: list[np.ndarray | None] = [None] * T
    grid_maps_list: list[np.ndarray | None] = [None] * T
    for t in range(T):
        if bool(non_broadcast[t]):
            continue
        if maps is not None:
            m = maps.at(float(video_times[t]), 0.06)
            if m is not None and float(m.sum()) > 0.0:
                occ_maps_list[t] = _normalize(m.astype(np.float32, copy=False))
        if fg_use is not None:
            gm = fg_use[t]
            if float(gm.sum()) > 0.0 and np.all(np.isfinite(gm)):
                grid_maps_list[t] = _resample_to_grid(gm, (H, W))

    # 1. Identify anchors at 10 Hz: TRACKED, COASTED, or high-conf OWNED
    # Each anchor: (t, x, y, kind, owner_slot_or_-1, strength)
    anchors: list[tuple[int, float, float, str, int, float]] = []
    best_owner_slot = np.full((T,), -1, dtype=np.int32)
    best_owner_prob = np.zeros((T,), dtype=np.float32)

    for t in range(T):
        if bool(non_broadcast[t]):
            continue
        rps = int(raw_puck_state[t])
        # Track best valid player slot
        if K > 0:
            p_free = float(own_probs[t, 0])
            probs_k = own_probs[t, 1 : 1 + K]
            bk = int(np.argmax(probs_k))
            bp = float(probs_k[bk])
            if bool(player_present[t, bk]) and bp > p_free:
                best_owner_slot[t] = bk
                best_owner_prob[t] = bp

        if rps == 1 and cfg.use_tracked_anchors and np.isfinite(raw_puck_xy[t, 0]):
            anchors.append((t, float(raw_puck_xy[t, 0]), float(raw_puck_xy[t, 1]), "tracked", -1, 1.0))
        elif rps == 2 and cfg.use_coasted_anchors and np.isfinite(raw_puck_xy[t, 0]):
            anchors.append((t, float(raw_puck_xy[t, 0]), float(raw_puck_xy[t, 1]), "coasted", -1, 0.75))
        elif rps == 0 and best_owner_slot[t] >= 0 and best_owner_prob[t] >= cfg.own_anchor_thresh:
            k = int(best_owner_slot[t])
            sx = float(np.clip(player_xy[t, k, 0] + stick_off[t, k, 0], 6.0, RINK_LENGTH_IN - 6.0))
            sy = float(np.clip(player_xy[t, k, 1] + stick_off[t, k, 1], 6.0, RINK_WIDTH_IN - 6.0))
            anchors.append((t, sx, sy, "owned", k, float(best_owner_prob[t])))

    # 2. Construct bridges for gaps between consecutive anchors
    bridge_at: dict[int, dict[str, Any]] = {}
    same_carry_at: dict[int, tuple[float, float]] = {}

    for a_i in range(len(anchors) - 1):
        ta, xa, ya, kinda, oa, sa = anchors[a_i]
        tb, xb, yb, kindb, ob, sb = anchors[a_i + 1]
        gap = tb - ta
        if gap < 2 or gap > cfg.max_bridge_gap:
            continue
        # Do not bridge across non-broadcast cutaways
        if bool(non_broadcast[ta + 1 : tb].any()):
            continue

        # Same-player short carry gap -> follow the player's own stick path!
        if (
            cfg.direct_same_owner_carry
            and kinda == "owned"
            and kindb == "owned"
            and oa >= 0
            and oa == ob
            and gap <= 15
        ):
            all_pres = bool(player_present[ta + 1 : tb, oa].all())
            if all_pres:
                for t in range(ta + 1, tb):
                    sx = float(np.clip(player_xy[t, oa, 0] + stick_off[t, oa, 0], 6.0, RINK_LENGTH_IN - 6.0))
                    sy = float(np.clip(player_xy[t, oa, 1] + stick_off[t, oa, 1], 6.0, RINK_WIDTH_IN - 6.0))
                    same_carry_at[t] = (sx, sy)
                continue

        # Physical speed check for straight-line flight
        dt = max(float(times[tb] - times[ta]), 0.1)
        dist = math.hypot(xb - xa, yb - ya)
        max_spd = cfg.max_bridge_speed_short if dt <= 0.55 else cfg.max_bridge_speed_long
        if dist / dt > max_spd:
            continue
        if goal_cage_guard_enabled(cfg.hmm_corridor_cfg.goal_cage_guard) and segment_crosses_goal_cage(xa, ya, xb, yb):
            continue

        gap_cands = (
            _collect_gap_candidates(cand_ts, cand_lists, float(video_times[ta]), float(video_times[tb]), cfg.cand_min_score)
            if (cand_ts is not None and cand_lists is not None)
            else []
        )

        # Straight-line hypothesis
        best_hyp = _fit_bridge_hypothesis(
            pa=(xa, ya),
            pb=(xb, yb),
            ta=ta,
            tb=tb,
            video_times=video_times,
            wall=None,
            gap_cands=gap_cands,
            occ_maps_list=occ_maps_list,
            grid_maps_list=grid_maps_list,
            cell_in=cell_in,
            cfg=cfg,
        )

        # Optional 1-bounce board reflection hypotheses when near boards
        if cfg.use_board_bounce and dist >= 120.0:
            walls: list[str] = []
            if ya <= cfg.board_margin_in and yb <= cfg.board_margin_in:
                walls.append("y0")
            if ya >= (RINK_WIDTH_IN - cfg.board_margin_in) and yb >= (RINK_WIDTH_IN - cfg.board_margin_in):
                walls.append("y1")
            if xa <= cfg.board_margin_in and xb <= cfg.board_margin_in:
                walls.append("x0")
            if xa >= (RINK_LENGTH_IN - cfg.board_margin_in) and xb >= (RINK_LENGTH_IN - cfg.board_margin_in):
                walls.append("x1")
            for w_name in walls:
                pb_r = _reflect_point((xb, yb), w_name)
                dist_r = math.hypot(pb_r[0] - xa, pb_r[1] - ya)
                if dist_r / dt > max_spd or dist_r > 1.65 * dist + 240.0:
                    continue
                hyp_w = _fit_bridge_hypothesis(
                    pa=(xa, ya),
                    pb=(xb, yb),
                    ta=ta,
                    tb=tb,
                    video_times=video_times,
                    wall=w_name,
                    gap_cands=gap_cands,
                    occ_maps_list=occ_maps_list,
                    grid_maps_list=grid_maps_list,
                    cell_in=cell_in,
                    cfg=cfg,
                )
                if hyp_w["total_score"] > best_hyp["total_score"] + cfg.board_bonus_margin:
                    best_hyp = hyp_w

        # Store per-frame bridge parameters
        endpoint_str = 0.5 * (sa + sb)
        length_decay = math.exp(-0.5 * (max(0.0, dt - 0.8) / 1.1) ** 2)
        for t, (bx, by) in best_hyp["path_pts"].items():
            u = (t - ta) / float(gap)
            mid_factor = 2.0 * min(u, 1.0 - u)  # 0 at endpoints, 1 at center
            sigma = cfg.bridge_base_sigma_in + cfg.bridge_mid_sigma_in * mid_factor * min(dt, 1.5)
            if best_hyp["corroborated"]:
                sigma *= cfg.bridge_cand_tighten
                w_br = min(0.96, cfg.bridge_weight_base * endpoint_str + 0.12)
            else:
                w_br = cfg.bridge_weight_base * endpoint_str * length_decay
            bridge_at[t] = {
                "x": bx,
                "y": by,
                "sigma": sigma,
                "weight": w_br,
                "corroborated": bool(best_hyp["corroborated"]),
                "wall": best_hyp["wall"],
            }

    # 3. Build per-frame 2D unified posterior on (H, W)
    post_maps = np.zeros((T, H, W), dtype=np.float32)
    valid_frame = np.zeros((T,), dtype=bool)

    for t in range(T):
        if bool(non_broadcast[t]):
            continue
        valid_frame[t] = True
        rps = int(raw_puck_state[t])
        if rps in (1, 2) and np.isfinite(raw_puck_xy[t, 0]):
            sig = 18.0 if rps == 1 else 36.0
            post_maps[t] = _gauss_2d(grid, float(raw_puck_xy[t, 0]), float(raw_puck_xy[t, 1]), sig)
            continue

        om = occ_maps_list[t]
        gm = grid_maps_list[t]
        p_free = float(np.clip(own_probs[t, 0], 0.0, 1.0))

        # Fast path: learned player-splatted free_grid-primary bounded-ratio PoE
        if gm is not None and cfg.fg_primary_mode:
            p_tot = gm
            if om is not None and cfg.fg_occ_gamma > 0.0:
                p_tot = p_tot * ((om + cfg.fg_occ_floor_rel * uni) ** cfg.fg_occ_gamma)
            if cfg.fg_cand_gain > 0.0 and cand_ts is not None and cand_lists is not None:
                tv = float(video_times[t])
                j = bisect.bisect_left(cand_ts, tv)
                c_pts_fg: list[tuple[float, float, float]] = []
                for idx in (j - 1, j, j + 1):
                    if 0 <= idx < len(cand_ts) and abs(cand_ts[idx] - tv) <= cfg.cand_frame_tol_s:
                        c_pts_fg.extend(c for c in cand_lists[idx] if c[2] >= cfg.cand_min_score)
                if c_pts_fg:
                    c_pts_fg.sort(key=lambda c: -c[2])
                    bump = np.zeros((H, W), dtype=np.float32)
                    inv2 = -0.5 / (cfg.cand_frame_sigma_in ** 2)
                    for cx, cy, sc in c_pts_fg[:8]:
                        gx = np.exp(((grid.x_in[0, :] - cx) ** 2) * inv2)
                        gy = np.exp(((grid.y_in[:, 0] - cy) ** 2) * inv2)
                        bump += float(sc) * np.outer(gy, gx).astype(np.float32)
                    p_tot = p_tot * (1.0 + cfg.fg_cand_gain * bump)
            if t in bridge_at and bridge_at[t]["corroborated"] and cfg.fg_bridge_boost > 0.0:
                br = bridge_at[t]
                p_br = _gauss_2d(grid, br["x"], br["y"], br["sigma"])
                p_tot = _normalize(p_tot) * ((p_br + 4.0 * uni) ** cfg.fg_bridge_boost)
            post_maps[t] = _normalize(p_tot)
            continue

        # 3a. Free-ice prior from ClipMaps + optional learned free_grid
        if om is not None and gm is not None:
            eps = 0.05 * uni
            p_free_map = _normalize(((om + eps) ** cfg.alpha_occ) * ((gm + eps) ** cfg.alpha_grid))
        elif gm is not None:
            p_free_map = gm
        elif om is not None:
            p_free_map = om
        else:
            fx, fy = float(free_xy[t, 0]), float(free_xy[t, 1])
            p_free_map = _gauss_2d(grid, fx, fy, 96.0)

        # 3b. Soft multi-player carried stick mixture
        p_own_map = np.zeros((H, W), dtype=np.float32)
        own_mass = 0.0
        for k in range(K):
            if not bool(player_present[t, k]):
                continue
            pk = float(own_probs[t, 1 + k])
            if pk < cfg.own_soft_min:
                continue
            sx = float(np.clip(player_xy[t, k, 0] + stick_off[t, k, 0], 6.0, RINK_LENGTH_IN - 6.0))
            sy = float(np.clip(player_xy[t, k, 1] + stick_off[t, k, 1], 6.0, RINK_WIDTH_IN - 6.0))
            p_own_map += pk * _gauss_2d(grid, sx, sy, cfg.sigma_stick_in)
            own_mass += pk

        # Base non-bridge mixture (with Bayesian Product-of-Experts refinement of stick by ClipMaps/free_grid)
        if own_mass > 0.0:
            p_own_unit = _normalize(p_own_map)
            if om is not None and cfg.poe_occ_gamma > 0.0:
                p_own_unit = _normalize(p_own_unit * ((om + cfg.poe_occ_floor_rel * uni) ** cfg.poe_occ_gamma))
            if gm is not None and cfg.poe_grid_gamma > 0.0:
                p_own_unit = _normalize(p_own_unit * ((gm + cfg.poe_occ_floor_rel * uni) ** cfg.poe_grid_gamma))
            w_own = float(np.clip(own_mass, 0.0, 1.0))
            p_base = w_own * p_own_unit + (1.0 - w_own) * p_free_map
        else:
            p_base = p_free_map
        p_base = _normalize(p_base)

        # Optional extra occupancy modulation when owned is uncertain
        if om is not None and cfg.beta_occ_on_mix > 0.0 and best_owner_prob[t] < cfg.own_anchor_thresh:
            p_base = _normalize(p_base * ((om + 0.15 * uni) ** cfg.beta_occ_on_mix))

        # 3c. Weak 30 Hz raw candidate likelihood at frame t
        l_cand = None
        if cfg.cand_frame_gain > 0.0 and cand_ts is not None and cand_lists is not None:
            tv = float(video_times[t])
            j = bisect.bisect_left(cand_ts, tv)
            c_pts: list[tuple[float, float, float]] = []
            for idx in (j - 1, j, j + 1):
                if 0 <= idx < len(cand_ts) and abs(cand_ts[idx] - tv) <= cfg.cand_frame_tol_s:
                    c_pts.extend(c for c in cand_lists[idx] if c[2] >= cfg.cand_min_score)
            if c_pts:
                # Take top-8 strongest weak candidates near frame t
                c_pts.sort(key=lambda c: -c[2])
                bump = np.zeros((H, W), dtype=np.float32)
                inv2 = -0.5 / (cfg.cand_frame_sigma_in ** 2)
                for cx, cy, sc in c_pts[:8]:
                    gx = np.exp(((grid.x_in[0, :] - cx) ** 2) * inv2)
                    gy = np.exp(((grid.y_in[:, 0] - cy) ** 2) * inv2)
                    bump += float(sc) * np.outer(gy, gx).astype(np.float32)
                l_cand = 1.0 + cfg.cand_frame_gain * bump

        # 3d. Fuse with ballistic bridge or same-owner carry if active
        if t in same_carry_at:
            sx, sy = same_carry_at[t]
            p_sc = _gauss_2d(grid, sx, sy, cfg.sigma_stick_in)
            if om is not None and cfg.poe_occ_gamma > 0.0:
                p_sc = _normalize(p_sc * ((om + cfg.poe_occ_floor_rel * uni) ** cfg.poe_occ_gamma))
            if l_cand is not None:
                p_sc = _normalize(p_sc * l_cand)
            p_tot = _normalize(0.85 * p_sc + 0.15 * p_base)
        elif t in bridge_at:
            br = bridge_at[t]
            p_br = _gauss_2d(grid, br["x"], br["y"], br["sigma"])
            # Locally refine bridge with ClipMaps + free_grid without letting stale maps pull it off-corridor
            fl = cfg.bridge_map_floor_rel * uni
            if om is not None and cfg.bridge_occ_gamma > 0.0:
                p_br = p_br * ((om + fl) ** cfg.bridge_occ_gamma)
            if gm is not None and cfg.bridge_grid_gamma > 0.0:
                p_br = p_br * ((gm + fl) ** cfg.bridge_grid_gamma)
            if l_cand is not None:
                p_br = p_br * l_cand
            p_br = _normalize(p_br)
            w_br = float(br["weight"])
            p_tot = _normalize(w_br * p_br + (1.0 - w_br) * p_base)
        else:
            p_tot = _normalize(p_base * l_cand) if l_cand is not None else p_base

        post_maps[t] = p_tot

    # 4. Optional entity-adaptive 2D forward-backward smoothing pass
    if cfg.smooth_2d and T >= 2:
        def _step_blur(prob: np.ndarray, p_free_t: float) -> np.ndarray:
            sig = (1.0 - p_free_t) * cfg.smooth_sigma_carried_in + p_free_t * cfg.smooth_sigma_free_in
            blurred = gaussian_filter(prob, sigma=sig / cell_in, mode="reflect")
            return (1.0 - cfg.smooth_teleport) * blurred + cfg.smooth_teleport * uni

        fwd = np.zeros_like(post_maps)
        bwd = np.ones_like(post_maps)
        cur = np.full((H, W), uni, dtype=np.float32)
        for t in range(T):
            if not valid_frame[t]:
                cur = np.full((H, W), uni, dtype=np.float32)
                continue
            if t > 0 and valid_frame[t - 1]:
                cur = _step_blur(cur, float(own_probs[t, 0]))
            cur = _normalize(cur * (post_maps[t] + 0.02 * uni))
            fwd[t] = cur

        cur = np.full((H, W), uni, dtype=np.float32)
        for t in range(T - 1, -1, -1):
            if not valid_frame[t]:
                cur = np.full((H, W), uni, dtype=np.float32)
                continue
            bwd[t] = cur
            if t > 0 and valid_frame[t - 1]:
                cur = _step_blur(_normalize(cur * (post_maps[t] + 0.02 * uni)), float(own_probs[t, 0]))

        for t in range(T):
            if valid_frame[t] and int(raw_puck_state[t]) == 0:
                post_maps[t] = _normalize(fwd[t] * bwd[t])

    # 5. Extract final continuous XY + calibrated 72-inch confidence
    out_xy = np.full((T, 2), np.nan, dtype=np.float32)
    out_conf = np.zeros((T,), dtype=np.float32)
    out_mode: list[str] = ["non_broadcast"] * T
    use_rounded = rounded_rink_xy_enabled(cfg.hmm_corridor_cfg.rounded_rink_xy)
    rink_mask_fine = _rounded_rink_cell_mask(H, W) if use_rounded else None

    for t in range(T):
        if bool(non_broadcast[t]):
            continue
        rps = int(raw_puck_state[t])
        if rps in (1, 2) and np.isfinite(raw_puck_xy[t, 0]):
            out_xy[t] = raw_puck_xy[t]
            out_conf[t] = 0.99 if rps == 1 else 0.85
            out_mode[t] = "tracked" if rps == 1 else "coasted"
            continue

        pm_t = post_maps[t]
        if rink_mask_fine is not None:
            pm_t = _normalize(np.where(rink_mask_fine, pm_t, np.float32(0.0)))
        est = occ_estimate(pm_t, grid, est_cfg)
        px, py, conf = float(est.x_in), float(est.y_in), float(est.confidence)
        mode = "bridge" if t in bridge_at else ("same_carry" if t in same_carry_at else "posterior")

        # Continuous sub-cell precision on high-confidence carried frames
        if (
            cfg.direct_carried_override
            and best_owner_slot[t] >= 0
            and best_owner_prob[t] >= cfg.own_anchor_thresh
        ):
            k = int(best_owner_slot[t])
            sx = float(np.clip(player_xy[t, k, 0] + stick_off[t, k, 0], 6.0, RINK_LENGTH_IN - 6.0))
            sy = float(np.clip(player_xy[t, k, 1] + stick_off[t, k, 1], 6.0, RINK_WIDTH_IN - 6.0))
            if math.hypot(sx - px, sy - py) <= cfg.direct_carried_max_disagree_in:
                px, py = sx, sy
                mode = "carried"
        elif t in same_carry_at and cfg.direct_carried_override:
            px, py = same_carry_at[t]
            mode = "same_carry"

        if use_rounded:
            px, py = project_point_to_rounded_rink(px, py)
        out_xy[t, 0] = px
        out_xy[t, 1] = py
        out_conf[t] = conf
        out_mode[t] = mode

    if cfg.hmm_corridor_gate and cfg.hmm_corridor_cfg.boundary_guard and T >= 2:
        out_xy, out_conf, _ = guard_10hz_boundary_teleports(
            out_xy,
            out_conf,
            non_broadcast,
            raw_puck_state,
            cfg=cfg.hmm_corridor_cfg,
        )
        if use_rounded:
            sil_mask = (~np.asarray(non_broadcast, dtype=bool)) & (np.asarray(raw_puck_state) == 0)
            if bool(sil_mask.any()):
                out_xy[sil_mask] = project_xy_array_to_rounded_rink(out_xy[sil_mask])

    return {
        "xy": out_xy,
        "confidence": out_conf,
        "mode": out_mode,
        "n_anchors": len(anchors),
        "n_bridge_frames": len(bridge_at),
    }
