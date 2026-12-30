"""Full-game pre-shot pass and defensive/goalie context product.

Runs the promoted visual EntityPuckTransformer ensemble (or kinematics-only
fallback with ``--no-visual``) over a processed full game's broadcast video,
smoothed cameras, tracks, puck tracks, raw puck candidates, and occupancy maps
to emit ``identity/games/<game>/metrics/game_shots.json`` (contract
``game_shots_v008``).

Strictly outcome-blind: every shot type (goal, shot-on-goal, missed-shot,
blocked-shot) uses the exact same localization window and pass-origin query
so downstream expected-goals models never suffer goal/non-goal asymmetry.

Run::

    python -m deephockeyvision.puck_entity.game_shots --game-id 2026020435 --season-start 2026
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.alignment.temporal.data_models import write_json
from deephockeyvision.identity.game_roster import GameRoster, stamp_goalie_flags
from deephockeyvision.metrics.gamedata import (
    identity_game_dir,
    load_play_by_play,
    season_start_from_game_id,
    segment_metas,
)
from deephockeyvision.metrics.zones import GamePeriods
from deephockeyvision.possession.heuristic import STEP_S
from deephockeyvision.possession.occupancy_who import ClipMaps
from deephockeyvision.possession.sampling import _Sampler
from deephockeyvision.puck_entity.features import (
    BLUE_LINE_LEFT_IN,
    BLUE_LINE_RIGHT_IN,
    CENTER_Y_IN,
    GOAL_LINE_LEFT_IN,
    GOAL_LINE_RIGHT_IN,
    GOAL_POST_HALF_IN,
    RINK_L,
    RINK_W,
    build_grid_evidence_u8,
    build_puck_sampler,
    extract_window_features,
    load_raw_candidates_by_time,
    pbp_ft_to_rink_in,
    rink_in_to_pbp_ft,
)
from deephockeyvision.puck_entity.model import ControlTurnoverHead, EntityPuckTransformer
from deephockeyvision.puck_entity.pre_shot_head import PreShotPassRefiner
from deephockeyvision.puck_entity.runtime import (
    PRODUCTION_PRE_SHOT_VERSION,
    ensemble_free_grid_probs,
    infer_ctrl_heads_window,
    infer_window_ensemble,
    load_production_ctrl_heads,
    load_production_models,
    load_production_pre_shot_heads,
    production_model_sha256,
    production_pre_shot_sha256,
    production_version,
    query_pointer_ensemble,
    query_pre_shot_ensemble,
)
from deephockeyvision.puck_entity.visual import VISUAL_BACKBONE_ID as VISUAL_BACKBONE_NAME
from deephockeyvision.tracking.camera_validity import CameraValidity

GAME_SHOTS_CONTRACT = "game_shots_v008"
SHOT_TYPES = frozenset({"goal", "shot-on-goal", "missed-shot", "blocked-shot"})

# Outcome-blind per-game/per-period PBP-to-video shot alignment calibration,
# midpoint segment anchoring, split-track pooling, and rebound-safe stint
# selection. Controlled by HOCKEYVISION_CALIBRATED_SHOT_ALIGN=0/1 or CLI flag.
DEFAULT_CALIBRATED_SHOT_ALIGN: bool = True
_CALIBRATED_SHOT_ALIGN_ENV = "HOCKEYVISION_CALIBRATED_SHOT_ALIGN"

# Bounded crease-goalie recovery at shot release, empty-net / non-broadcast
# guards, hold_time_fallback tagging, release_speed_tier, and pass-release
# goalie slide metrics. Controlled by HOCKEYVISION_GOALIE_CREASE_INTERP=0/1
# or --goalie-crease-interp / --no-goalie-crease-interp.
DEFAULT_GOALIE_CREASE_INTERP: bool = True
_GOALIE_CREASE_INTERP_ENV = "HOCKEYVISION_GOALIE_CREASE_INTERP"

# Enforce physical crease-zone bounds on exact-frame goalie lookup inside
# _resolve_crease_goalie_xy() so mislabeled skaters in the circles or corners
# cannot overwrite the defending crease goalie or block crease interpolation.
# Controlled by HOCKEYVISION_GOALIE_EXACT_CREASE_BOX=0/1.
DEFAULT_GOALIE_EXACT_CREASE_BOX: bool = True
_GOALIE_EXACT_CREASE_BOX_ENV = "HOCKEYVISION_GOALIE_EXACT_CREASE_BOX"

# Tightened far-distance shot-release spatial prior, physically grounded
# pre-shot pass flight_s plausibility cap, pbp_err_ft emission, and explicit
# is_quick_release / is_one_timer_strict flags. Controlled by
# HOCKEYVISION_SHOT_RELEASE_GUARD=0/1 or --shot-release-guard /
# --no-shot-release-guard.
DEFAULT_SHOT_RELEASE_GUARD: bool = True
_SHOT_RELEASE_GUARD_ENV = "HOCKEYVISION_SHOT_RELEASE_GUARD"

# Single-consumption direct shot-assist credit, pre-selection self-assist veto,
# and rebound & intervening-control suppression with masked post-shot second-pass
# recovery. Controlled by HOCKEYVISION_SHOT_ASSIST_SINGLE_CREDIT=0/1 or
# --shot-assist-single-credit / --no-shot-assist-single-credit.
DEFAULT_SHOT_ASSIST_SINGLE_CREDIT: bool = True
_SHOT_ASSIST_SINGLE_CREDIT_ENV = "HOCKEYVISION_SHOT_ASSIST_SINGLE_CREDIT"

# Optional experimental guard omitting blocker-anchored NHL PBP XY during
# localization & calibration anchor extraction on blocked-shot events. Kept
# strictly separate from SHOT_ASSIST_SINGLE_CREDIT (default OFF) so shot-assist
# attribution never perturbs game-wide calibration or shot localization.
DEFAULT_BLOCKED_SHOT_PBP_GUARD: bool = False
_BLOCKED_SHOT_PBP_GUARD_ENV = "HOCKEYVISION_BLOCKED_SHOT_PBP_GUARD"

_ASSIST_CONSUMED_RELEASE_TOL_S = 0.45
_ASSIST_CONSUMED_ORIGIN_TOL_IN = 72.0
_ASSIST_PRIOR_SHOT_REL_TOL_S = 0.10
_ASSIST_PRIOR_SHOT_LOOKBACK_S = 6.0
_ASSIST_OPP_CTRL_FRAME_THRESH = 0.45
_ASSIST_OPP_CTRL_MARGIN = 0.10
_ASSIST_OPP_FLIGHT_MIN_FRAMES = 4
_ASSIST_OPP_FLIGHT_SHOT_PAD = 3
_ASSIST_OPP_STINT_MIN_FRAMES = 6
_ASSIST_OPP_STINT_SHOT_PAD = 5
_ASSIST_SHOOTER_REGAIN_MIN_FRAMES = 5
_ASSIST_SHOOTER_REGAIN_THRESH = 0.40

_SPATIAL_PLATEAU_FT = 8.0          # zero penalty inside normal NHL PBP scorer jitter
_SPATIAL_SIGMA_FT = 20.0           # smooth rolloff across 15-45 ft
_SPATIAL_FLOOR = 0.10              # 10x suppression for far (>=55 ft) NZ/blue-line touches
_PASS_MAX_FLIGHT_OZ_S = 1.8        # hard ceiling for OZ (incl. Royal Road) & <75 ft passes
_PASS_LONG_FLIGHT_SPEED_CHECK_S = 1.2
_PASS_MIN_SPEED_LONG_FT_S = 22.0   # ~15 mph floor for >1.2 s flights (blocks slow scrambles)
_PASS_MAX_FLIGHT_STRETCH_S = 3.0   # cross-zone stretch/outlet passes >=75 ft with prob >=0.50
_PASS_STRETCH_MIN_DIST_FT = 75.0
_PASS_STRETCH_MIN_PROB = 0.50

_GOALIE_INTERP_HALF_STEPS = 5      # <= 0.5 s each side for bracketed linear interp
_GOALIE_NEAREST_STEPS = 3          # <= 0.3 s for single-sided clamped lookup
_GOALIE_CREASE_DEPTH_MIN_IN = -36.0   # -3.0 ft behind goal line
_GOALIE_CREASE_DEPTH_MAX_IN = 180.0   # +15.0 ft in front of goal line
_GOALIE_CREASE_LAT_MAX_IN = 120.0     # +/- 10.0 ft laterally from net center
_GOALIE_INTERP_MAX_JUMP_IN = 120.0    # 10.0 ft max displacement across bracket
_RELEASE_ONE_TIMER_MAX_S = 0.3
_RELEASE_QUICK_MAX_S = 0.5

_CAL_PRIOR_DELTA_S = 0.15
_CAL_MIN_DELTA_S = -2.5
_CAL_MAX_DELTA_S = 4.5
_CAL_SEARCH_LO_S = -4.0
_CAL_SEARCH_HI_S = 5.0
_CAL_INLIER_TOL_S = 1.5
_CAL_MIN_GAME_INLIERS = 6
_CAL_MIN_PERIOD_INLIERS = 8
_CAL_LOC_LO_S = -3.2
_CAL_LOC_HI_S = 2.0
_CAL_WIN_HI_PAD_S = 5.0
_CAL_WIN_PRE_MIN_S = 9.5
_CAL_WIN_SPAN_S = 15.0


def calibrated_shot_align_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether calibrated PBP-to-video shot alignment is active."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_CALIBRATED_SHOT_ALIGN_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_CALIBRATED_SHOT_ALIGN)


def goalie_crease_interp_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether bounded crease-goalie recovery and slide metrics are active."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_GOALIE_CREASE_INTERP_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_GOALIE_CREASE_INTERP)


def shot_release_guard_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether shot-release spatial/flight guards and extended release fields are active."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_SHOT_RELEASE_GUARD_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_SHOT_RELEASE_GUARD)


def shot_assist_single_credit_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether single-consumption direct shot-assist credit and guards are active."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_SHOT_ASSIST_SINGLE_CREDIT_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_SHOT_ASSIST_SINGLE_CREDIT)


def blocked_shot_pbp_guard_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether blocked-shot localization/calibration ignores blocker-anchored PBP XY."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_BLOCKED_SHOT_PBP_GUARD_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_BLOCKED_SHOT_PBP_GUARD)


def _shot_chronological_key(
    seg_id: int,
    t_shot_v: float,
    pl: dict[str, Any],
) -> tuple[int, int, float, float, int]:
    """Deterministic total order for shot attribution invariant to input list order."""
    return (
        int(pl.get("period") or 0),
        int(seg_id),
        round(float(t_shot_v), 2),
        round(float(pl.get("game_sec") or 0.0), 2),
        int(pl.get("event_id") or 0),
    )


def _empty_pass_fields(
    pass_prob: float,
    *,
    release_guard: bool,
    crease_interp: bool,
    suppressed_reason: str | None = None,
    emit_suppressed_reason: bool = False,
) -> dict[str, Any]:
    pass_fields: dict[str, Any] = {
        "has_pre_shot_pass": False,
        "pass_prob": pass_prob,
        "passer_id": None,
        "passer_name": None,
        "passer_is_identified": False,
        "pass_origin_xy_in": None,
        "pass_origin_xy_ft": None,
        "pass_origin_stick_xy_in": None,
        "pass_dist_ft": None,
        "lateral_dy_ft": None,
        "crosses_royal_road": False,
        "is_cross_ice": False,
        "t_release_video": None,
        "flight_s": None,
        "is_one_timer": False,
    }
    if release_guard:
        pass_fields["is_one_timer_strict"] = False
        pass_fields["is_quick_release"] = False
        pass_fields["release_speed_tier"] = None
    if crease_interp:
        pass_fields["release_speed_tier"] = None
        pass_fields["goalie_lateral_at_pass_ft"] = None
        pass_fields["goalie_slide_ft"] = None
    if emit_suppressed_reason:
        pass_fields["pass_suppressed_reason"] = suppressed_reason
    return pass_fields


def _is_consumed_pass(
    *,
    seg_id: int,
    passer_id: str | None,
    t_rel_v: float,
    origin_xy_in: tuple[float, float] | list[float] | None,
    consumed: list[tuple[int, str | None, float, tuple[float, float] | None]],
) -> bool:
    """Return True if ``(passer_id, t_rel_v, origin_xy_in)`` matches an already-credited pass."""
    for c_seg, c_pid, c_trel, c_orig in consumed:
        if abs(int(seg_id) - int(c_seg)) > 1:
            continue
        if abs(float(t_rel_v) - float(c_trel)) > _ASSIST_CONSUMED_RELEASE_TOL_S + 1e-6:
            continue
        if passer_id is not None and c_pid is not None:
            if str(passer_id) == str(c_pid):
                return True
        elif origin_xy_in is not None and c_orig is not None:
            if math.hypot(float(origin_xy_in[0]) - float(c_orig[0]), float(origin_xy_in[1]) - float(c_orig[1])) <= _ASSIST_CONSUMED_ORIGIN_TOL_IN:
                return True
    return False


def _mask_pass_query_window(
    win: dict[str, Any],
    *,
    recv_k: int,
    shooter_team_int: int,
    excluded_pids: set[str],
    min_release_t: float | None = None,
    consumed_releases: list[tuple[int, str | None, float, tuple[float, float] | None]] | None = None,
    seg_id: int = 0,
) -> dict[str, Any]:
    """Return a shallow copy of ``win`` masking self-assist slots and forbidden release frames.

    Excludes duplicate/fragmented slots sharing the shooter's ``player_id`` from
    both ``same_team`` and ``opp_team`` (``player_team[k] = -1``), and masks
    same-team non-receiver candidate frames before ``min_release_t`` or inside
    already-consumed release windows while leaving ``recv_k`` and all opponent /
    goalie slots intact.
    """
    K_act = int(win["K_act"])
    track_meta = win["track_meta"]
    video_times = win["video_times"]
    player_xy = win["player_xy"]

    team_q = np.array(win["player_team"], copy=True)
    pres_q = np.array(win["player_present"], copy=True)

    for k in range(K_act):
        if k == recv_k:
            continue
        tm = track_meta[k]
        pid = str(tm["player_id"]) if (tm.get("is_identified") and tm.get("player_id") is not None) else None
        if pid is not None and pid in excluded_pids:
            team_q[k] = -1
            pres_q[:, k] = False
            continue
        if int(team_q[k]) != int(shooter_team_int):
            continue
        if min_release_t is not None:
            pres_q[video_times < float(min_release_t), k] = False
        if consumed_releases:
            for c_seg, c_pid, c_trel, c_orig in consumed_releases:
                if abs(int(seg_id) - int(c_seg)) > 1:
                    continue
                t_mask = np.abs(video_times - float(c_trel)) <= (_ASSIST_CONSUMED_RELEASE_TOL_S + 1e-6)
                if not bool(t_mask.any()):
                    continue
                if pid is not None and c_pid is not None:
                    if pid == str(c_pid):
                        pres_q[t_mask, k] = False
                elif c_orig is not None:
                    idxs = np.nonzero(t_mask & pres_q[:, k])[0]
                    for ti in idxs:
                        d = math.hypot(
                            float(player_xy[ti, k, 0]) - float(c_orig[0]),
                            float(player_xy[ti, k, 1]) - float(c_orig[1]),
                        )
                        if d <= _ASSIST_CONSUMED_ORIGIN_TOL_IN:
                            pres_q[ti, k] = False

    win_q = dict(win)
    win_q["player_team"] = team_q
    win_q["player_present"] = pres_q
    return win_q


def _find_intervening_opponent_control(
    *,
    win: dict[str, Any],
    probs: np.ndarray,
    i_rel: int,
    i_recv: int,
    i_shot: int,
    shooter_team_int: int,
    shooter_slots: list[int],
) -> tuple[bool, float | None]:
    """Detect sustained opponent/goalie control breaking a direct pre-shot pass link.

    Veto conditions (calibrated on verified tracking sequences so post-shot crease/goalie
    touches and brief contested tips never lose true passes):
      1. Mid-flight interception / goalie save before reception: opponent or goalie
         sustains >= 0.4 s control starting at/before ``i_recv + 1`` and finishing
         at least 0.3 s before ``i_shot``.
      2. Lost-and-regained opponent steal after reception: opponent or goalie
         sustains >= 0.6 s control strictly inside ``(i_recv + 1 .. i_shot - 5]``
         AND the shooter subsequently regains sustained control (>= 0.5 s) before
         the shot.
    """
    T = int(probs.shape[0])
    K_act = int(win["K_act"])
    if i_rel < 0 or i_shot <= i_rel + 2 or i_shot >= T or K_act <= 0:
        return False, None

    pres = win["player_present"]
    pteam = win["player_team"]
    nb = win["non_broadcast"]
    vt = win["video_times"]
    opp_slots = [k for k in range(K_act) if int(pteam[k]) >= 0 and int(pteam[k]) != int(shooter_team_int)]
    if not opp_slots:
        return False, None

    opp_active = np.zeros((T,), dtype=bool)
    sh_prob = np.zeros((T,), dtype=np.float32)
    for t in range(max(0, i_rel + 1), min(T, i_shot + 1)):
        if bool(nb[t]):
            continue
        sp = sum(float(probs[t, 1 + k]) for k in shooter_slots if 0 <= k < K_act and bool(pres[t, k]))
        sh_prob[t] = sp
        if t < i_shot:
            op = max((float(probs[t, 1 + k]) for k in opp_slots if bool(pres[t, k])), default=0.0)
            p_free = float(probs[t, 0])
            if op >= _ASSIST_OPP_CTRL_FRAME_THRESH and op > p_free and op > sp + _ASSIST_OPP_CTRL_MARGIN:
                opp_active[t] = True

    active_ts = [t for t in range(i_rel + 1, i_shot) if bool(opp_active[t])]
    if not active_ts:
        return False, None

    stints: list[list[int]] = []
    for t in active_ts:
        if stints and (t - stints[-1][-1]) <= 2:
            stints[-1].append(t)
        else:
            stints.append([t])

    latest_end: float | None = None
    for st in stints:
        s0, s1 = st[0], st[-1]
        n_act = len(st)
        # Condition 1: mid-flight interception / goalie save before reception
        if s0 <= i_recv + 1 and s1 <= i_shot - _ASSIST_OPP_FLIGHT_SHOT_PAD and n_act >= _ASSIST_OPP_FLIGHT_MIN_FRAMES:
            t_end = float(vt[s1])
            latest_end = t_end if latest_end is None else max(latest_end, t_end)
            continue
        # Condition 2: sustained lost-and-regained opponent control before shot
        if s0 > i_recv + 1 and s1 <= i_shot - _ASSIST_OPP_STINT_SHOT_PAD and n_act >= _ASSIST_OPP_STINT_MIN_FRAMES:
            n_regain = sum(
                1 for t in range(s1 + 1, i_shot + 1)
                if not bool(nb[t]) and float(sh_prob[t]) >= _ASSIST_SHOOTER_REGAIN_THRESH
            )
            if n_regain >= _ASSIST_SHOOTER_REGAIN_MIN_FRAMES:
                t_end = float(vt[s1])
                latest_end = t_end if latest_end is None else max(latest_end, t_end)

    return (latest_end is not None), latest_end


def _find_intervening_run_from_possession(
    *,
    runs: list[tuple[float, float, str, str]],
    shooter_id: str | None,
    shooter_team_ab: str | None,
    t_rel_v: float,
    t_recv_v: float,
    t_shot_v: float,
) -> tuple[bool, float | None]:
    """Possession-run equivalent of ``_find_intervening_opponent_control`` for offline reconciliation."""
    if not runs or not shooter_team_ab:
        return False, None
    latest_end: float | None = None
    for r0, r1, rpid, rteam in runs:
        if not rteam or rteam == shooter_team_ab:
            continue
        # Condition 1: sustained opponent/goalie run during pass flight [t_rel .. t_recv]
        ov0 = max(r0, t_rel_v + 0.05)
        ov1 = min(r1, t_shot_v - 0.25)
        if r0 <= t_recv_v + 0.15 and r1 <= t_shot_v - 0.25 and (ov1 - ov0) >= 0.40 - 1e-6:
            latest_end = r1 if latest_end is None else max(latest_end, r1)
            continue
        # Condition 2: sustained opponent run after reception + sustained shooter regain before shot
        if r0 > t_recv_v + 0.15 and r1 <= t_shot_v - 0.45 and (r1 - r0) >= 0.60 - 1e-6:
            regain_dur = 0.0
            for sr0, sr1, spid, steam in runs:
                if steam != shooter_team_ab:
                    continue
                if shooter_id is not None and spid and str(spid) != str(shooter_id):
                    continue
                a0 = max(sr0, r1 - 0.05)
                a1 = min(sr1, t_shot_v + 0.10)
                if a1 > a0:
                    regain_dur += a1 - a0
            if regain_dur >= 0.50 - 1e-6:
                latest_end = r1 if latest_end is None else max(latest_end, r1)
    return (latest_end is not None), latest_end


def _extract_pass_payload(
    ptr: dict[str, Any],
    *,
    win: dict[str, Any],
    video_times: np.ndarray,
    i_recv_default: int,
    recv_k: int,
    release_guard: bool,
    excluded_pids: set[str] | None = None,
) -> tuple[dict[str, Any] | None, int, bool]:
    """Validate raw pass-pointer output into a geometry payload.

    Returns ``(pass_payload, i_recv_cand, was_self_assist)``.
    """
    pass_prob = round(float(ptr.get("pass_prob", 0.0)), 4)
    has_pass = bool(ptr.get("has_pass"))
    i_recv_cand = int(ptr["t_query_i"]) if (ptr.get("t_query_i") is not None and has_pass) else int(i_recv_default)
    if not (has_pass and ptr.get("passer_slot") is not None and ptr.get("t_release_i") is not None):
        return None, i_recv_cand, False

    pk = int(ptr["passer_slot"])
    tr_i = int(ptr["t_release_i"])
    if not (0 <= pk < int(win["K_act"]) and 0 <= tr_i < len(video_times) and bool(win["player_present"][tr_i, pk])):
        return None, i_recv_cand, False
    if not (0 <= i_recv_cand < len(video_times) and bool(win["player_present"][i_recv_cand, recv_k])):
        i_recv_cand = int(i_recv_default)

    pm = win["track_meta"][pk]
    p_pid = str(pm["player_id"]) if (pm.get("is_identified") and pm.get("player_id") is not None) else None
    if excluded_pids and p_pid is not None and p_pid in excluded_pids:
        return None, i_recv_cand, True

    px_in = float(np.clip(win["player_xy"][tr_i, pk, 0], 0.0, RINK_L))
    py_in = float(np.clip(win["player_xy"][tr_i, pk, 1], 0.0, RINK_W))
    rec_x = float(win["player_xy"][i_recv_cand, recv_k, 0])
    rec_y = float(win["player_xy"][i_recv_cand, recv_k, 1])
    pdist_in = math.hypot(rec_x - px_in, rec_y - py_in)
    dy_in = abs(rec_y - py_in)
    in_oz = (
        (px_in <= BLUE_LINE_LEFT_IN and rec_x <= BLUE_LINE_LEFT_IN)
        or (px_in >= BLUE_LINE_RIGHT_IN and rec_x >= BLUE_LINE_RIGHT_IN)
    )
    flight_s = round(max(0.0, (i_recv_cand - tr_i) * STEP_S), 2)
    if release_guard and not _is_plausible_pre_shot_flight(
        flight_s=flight_s,
        pass_dist_ft=pdist_in / 12.0,
        in_oz=in_oz,
        pass_prob=pass_prob,
    ):
        return None, i_recv_cand, False

    return (
        {
            "pk": pk,
            "tr_i": tr_i,
            "passer_id": p_pid,
            "px_in": px_in,
            "py_in": py_in,
            "rec_x": rec_x,
            "rec_y": rec_y,
            "pdist_in": pdist_in,
            "dy_in": dy_in,
            "in_oz": in_oz,
            "flight_s": flight_s,
        },
        i_recv_cand,
        False,
    )


def _post_cutoff_onset(
    *,
    win: dict[str, Any],
    owner_probs: np.ndarray,
    rec_probs: np.ndarray,
    shooter_slots: list[int],
    i_cutoff: int,
    i_shot: int,
    default_k: int,
) -> tuple[int, int]:
    """Find reception frame & active shooter slot strictly within ``[i_cutoff .. i_shot]``."""
    K_act = int(win["K_act"])
    pres = win["player_present"]
    i_lo = max(0, min(int(i_cutoff), int(i_shot)))
    p_pres, p_own, _p_rel, slot_at, _ = _pool_shooter_slots(
        shooter_slots, owner_probs, rec_probs, pres, K_act
    )
    # Prefer clear reception event spike in [i_lo + 1 .. i_shot]
    best_r = 0.25
    best_t: int | None = None
    for j in range(min(i_shot, i_lo + 1), i_shot + 1):
        if bool(p_pres[j]):
            rv = max(float(rec_probs[j, k]) for k in shooter_slots if bool(pres[j, k]))
            if rv > best_r:
                best_r = rv
                best_t = j
    if best_t is not None:
        rk = int(slot_at[best_t]) if int(slot_at[best_t]) >= 0 else int(default_k)
        return best_t, rk
    # Otherwise walk backward from i_shot through shooter ownership, stopping at i_lo
    i_rec = int(i_shot)
    gap = 0
    j = i_shot - 1
    while j >= i_lo and gap <= 1:
        if bool(p_pres[j]) and float(p_own[j]) >= 0.22:
            i_rec = j
            gap = 0
        else:
            gap += 1
        j -= 1
    rk = int(slot_at[i_rec]) if int(slot_at[i_rec]) >= 0 else int(default_k)
    if not bool(pres[i_rec, rk]):
        rk = int(default_k)
    return i_rec, rk


def reconcile_shot_assists(
    shots: list[dict[str, Any]],
    *,
    possession_runs: list[dict[str, Any]] | None = None,
    segment_passes: dict[int, list[dict[str, Any]]] | None = None,
    name_map: dict[str, str] | None = None,
    release_guard: bool = True,
    crease_interp: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Order-invariant single-consumption direct shot-assist reconciliation over scored shot rows.

    Enforces zero self-assists, single-consumption pass credit, rebound &
    sustained intervening-control vetoes, and post-cutoff second-pass recovery
    from ``segment_passes`` (``entity_puck/*_seg*.json`` neural passes) while
    preserving original row ordering and backwards-compatible schema.
    """
    out = [dict(row) for row in shots]
    runs_by_seg: dict[int, list[tuple[float, float, str, str]]] = defaultdict(list)
    for r in possession_runs or ():
        t0, t1 = r.get("video_time_sec"), r.get("video_end_sec")
        seg = r.get("segment")
        if seg is None or t0 is None or t1 is None:
            continue
        runs_by_seg[int(seg)].append((
            float(t0),
            float(t1),
            str(r.get("player_id") or r.get("entity_id") or ""),
            str(r.get("team") or ""),
        ))

    covered_idxs = [
        i for i, row in enumerate(out)
        if row.get("covered") and row.get("segment") is not None and row.get("t_shot_video") is not None
    ]
    covered_idxs.sort(
        key=lambda i: _shot_chronological_key(int(out[i]["segment"]), float(out[i]["t_shot_video"]), out[i])
    )

    prior_shots: dict[tuple[int, str], list[tuple[int, float, str | None, int]]] = defaultdict(list)
    consumed: dict[tuple[int, str], list[tuple[int, str | None, float, tuple[float, float] | None]]] = defaultdict(list)
    stats = {
        "n_self_assist_vetoed": 0,
        "n_duplicate_suppressed": 0,
        "n_rebound_suppressed": 0,
        "n_intervening_suppressed": 0,
        "n_second_pass_recovered": 0,
        "n_self_assist_teammate_recovered": 0,
    }
    names = name_map or {}

    for idx in covered_idxs:
        row = out[idx]
        period = int(row.get("period") or 0)
        side = str(row.get("side") or "")
        seg_id = int(row["segment"])
        t_shot_v = float(row["t_shot_video"])
        shooter_id = str(row["shooter_id"]) if row.get("shooter_id") is not None else None
        team_ab = str(row.get("team") or "")
        key = (period, side)

        t_prev_shot = max(
            (
                ts for sg, ts, _sh, _eid in prior_shots[key]
                if abs(sg - seg_id) <= 1 and (t_shot_v - _ASSIST_PRIOR_SHOT_LOOKBACK_S) <= ts <= t_shot_v
            ),
            default=None,
        )

        row_has_rg = release_guard and ("is_one_timer_strict" in row or "pbp_err_ft" in row)
        row_has_ci = crease_interp and ("goalie_slide_ft" in row or "release_speed_tier" in row)

        if row.get("has_pre_shot_pass"):
            passer_id = str(row["passer_id"]) if row.get("passer_id") is not None else None
            t_rel_v = float(row["t_release_video"]) if row.get("t_release_video") is not None else None
            t_recv_v = float(row["t_receive_video"]) if row.get("t_receive_video") is not None else t_shot_v
            orig_xy = row.get("pass_origin_xy_in")
            orig_pair = (float(orig_xy[0]), float(orig_xy[1])) if (isinstance(orig_xy, (list, tuple)) and len(orig_xy) == 2) else None

            reason: str | None = None
            t_min_allowed: float | None = (t_prev_shot + 0.05) if t_prev_shot is not None else None
            if passer_id is not None and shooter_id is not None and passer_id == shooter_id:
                reason = "self_assist"
            elif t_rel_v is not None and _is_consumed_pass(
                seg_id=seg_id,
                passer_id=passer_id,
                t_rel_v=t_rel_v,
                origin_xy_in=orig_pair,
                consumed=consumed[key],
            ):
                reason = "duplicate_consumed_pass"
            elif t_rel_v is not None and t_prev_shot is not None and t_rel_v <= t_prev_shot - _ASSIST_PRIOR_SHOT_REL_TOL_S + 1e-6:
                reason = "rebound_pre_prior_shot"
            elif t_rel_v is not None:
                is_intv, t_opp_end = _find_intervening_run_from_possession(
                    runs=runs_by_seg.get(seg_id, []),
                    shooter_id=shooter_id,
                    shooter_team_ab=team_ab,
                    t_rel_v=t_rel_v,
                    t_recv_v=t_recv_v,
                    t_shot_v=t_shot_v,
                )
                if is_intv:
                    reason = "intervening_opponent_control"
                    if t_opp_end is not None:
                        t_min_allowed = max(t_min_allowed, t_opp_end - 0.10) if t_min_allowed is not None else (t_opp_end - 0.10)

            if reason is not None:
                # Attempt post-cutoff recovery from unconsumed non-self segment_passes
                recovered: dict[str, Any] | None = None
                seg_p_list = (segment_passes or {}).get(seg_id) or []
                if seg_p_list and shooter_id is not None:
                    best_p: dict[str, Any] | None = None
                    best_score = -1.0
                    sh_xy = row.get("shot_xy_track_in")
                    for p in seg_p_list:
                        if str(p.get("team") or "") != side:
                            continue
                        if str(p.get("receiver_id") or "") != shooter_id:
                            continue
                        cpid = str(p["passer_id"]) if p.get("passer_id") is not None else None
                        if cpid is not None and cpid == shooter_id:
                            continue
                        ctr = p.get("t_release")
                        ctrec = p.get("t_receive")
                        corig = p.get("origin_player_xy")
                        if ctr is None or ctrec is None or not (isinstance(corig, (list, tuple)) and len(corig) == 2):
                            continue
                        ctr_f, ctrec_f = float(ctr), float(ctrec)
                        if ctrec_f > t_shot_v + 0.15 or ctr_f >= ctrec_f:
                            continue
                        if t_shot_v - ctr_f > 4.8:
                            continue
                        if t_min_allowed is not None and ctr_f <= t_min_allowed + 1e-6:
                            continue
                        corig_pair = (float(corig[0]), float(corig[1]))
                        if _is_consumed_pass(
                            seg_id=seg_id, passer_id=cpid, t_rel_v=ctr_f, origin_xy_in=corig_pair, consumed=consumed[key]
                        ):
                            continue
                        # Check flight plausibility & no intervening opponent control
                        dest = p.get("dest_player_xy") or sh_xy
                        if not (isinstance(dest, (list, tuple)) and len(dest) == 2):
                            continue
                        rx, ry = float(dest[0]), float(dest[1])
                        px, py = corig_pair
                        pdist = math.hypot(rx - px, ry - py)
                        in_oz = (
                            (px <= BLUE_LINE_LEFT_IN and rx <= BLUE_LINE_LEFT_IN)
                            or (px >= BLUE_LINE_RIGHT_IN and rx >= BLUE_LINE_RIGHT_IN)
                        )
                        fl_s = round(max(0.0, ctrec_f - ctr_f), 2)
                        p_prob = float(p.get("pass_prob") or 0.0)
                        if p_prob < 0.32:
                            continue
                        if release_guard and not _is_plausible_pre_shot_flight(
                            flight_s=fl_s, pass_dist_ft=pdist / 12.0, in_oz=in_oz, pass_prob=p_prob
                        ):
                            continue
                        intv2, _ = _find_intervening_run_from_possession(
                            runs=runs_by_seg.get(seg_id, []),
                            shooter_id=shooter_id,
                            shooter_team_ab=team_ab,
                            t_rel_v=ctr_f,
                            t_recv_v=ctrec_f,
                            t_shot_v=t_shot_v,
                        )
                        if intv2:
                            continue
                        # Prefer most recent valid pass with highest confidence
                        sc = p_prob + 0.05 * (ctr_f - (t_shot_v - 4.8))
                        if sc > best_score:
                            best_score = sc
                            best_p = p
                    if best_p is not None:
                        recovered = best_p

                if recovered is not None:
                    cpid = str(recovered["passer_id"]) if recovered.get("passer_id") is not None else None
                    corig = recovered["origin_player_xy"]
                    px_in, py_in = float(corig[0]), float(corig[1])
                    px_ft, py_ft = rink_in_to_pbp_ft(px_in, py_in)
                    dest = recovered.get("dest_player_xy") or row.get("shot_xy_track_in") or [px_in, py_in]
                    rx, ry = float(dest[0]), float(dest[1])
                    pdist_in = math.hypot(rx - px_in, ry - py_in)
                    dy_in = abs(ry - py_in)
                    in_oz = (
                        (px_in <= BLUE_LINE_LEFT_IN and rx <= BLUE_LINE_LEFT_IN)
                        or (px_in >= BLUE_LINE_RIGHT_IN and rx >= BLUE_LINE_RIGHT_IN)
                    )
                    crosses_rr = bool(in_oz and ((py_in - CENTER_Y_IN) * (ry - CENTER_Y_IN) < 0))
                    is_cross = bool(crosses_rr or dy_in >= 180.0)
                    ctr_f = round(float(recovered["t_release"]), 2)
                    ctrec_f = round(min(t_shot_v, float(recovered["t_receive"])), 2)
                    hold_s = round(max(0.1, t_shot_v - ctrec_f + STEP_S), 2)
                    is_ot = bool(hold_s <= 0.6 + 1e-6)
                    tier = _release_speed_tier(hold_s, True)
                    row.update({
                        "has_pre_shot_pass": True,
                        "pass_prob": round(float(recovered.get("pass_prob") or row.get("pass_prob") or 0.0), 4),
                        "passer_id": cpid,
                        "passer_name": names.get(cpid) if cpid else None,
                        "passer_is_identified": cpid is not None,
                        "pass_origin_xy_in": [round(px_in, 1), round(py_in, 1)],
                        "pass_origin_xy_ft": [round(px_ft, 1), round(py_ft, 1)],
                        "pass_origin_stick_xy_in": [round(px_in, 1), round(py_in, 1)],
                        "pass_dist_ft": round(pdist_in / 12.0, 2),
                        "lateral_dy_ft": round(dy_in / 12.0, 2),
                        "crosses_royal_road": crosses_rr,
                        "is_cross_ice": is_cross,
                        "t_release_video": ctr_f,
                        "t_receive_video": ctrec_f,
                        "hold_time_s": hold_s,
                        "flight_s": round(max(0.0, ctrec_f - ctr_f), 2),
                        "is_one_timer": is_ot,
                        "pass_suppressed_reason": None,
                    })
                    if row_has_rg:
                        row["is_one_timer_strict"] = bool(tier == "one_timer")
                        row["is_quick_release"] = bool(tier == "quick_release")
                        row["release_speed_tier"] = tier
                    elif row_has_ci:
                        row["release_speed_tier"] = tier
                    consumed[key].append((seg_id, cpid, ctr_f, (px_in, py_in)))
                    if reason == "self_assist":
                        stats["n_self_assist_teammate_recovered"] += 1
                    else:
                        stats["n_second_pass_recovered"] += 1
                else:
                    cleared = _empty_pass_fields(
                        float(row.get("pass_prob") or 0.0),
                        release_guard=row_has_rg,
                        crease_interp=row_has_ci,
                        suppressed_reason=reason,
                        emit_suppressed_reason=True,
                    )
                    row.pop("pointer_peak_prob", None)
                    row.update(cleared)
                    if reason == "self_assist":
                        stats["n_self_assist_vetoed"] += 1
                    elif reason == "duplicate_consumed_pass":
                        stats["n_duplicate_suppressed"] += 1
                    elif reason == "rebound_pre_prior_shot":
                        stats["n_rebound_suppressed"] += 1
                    elif reason == "intervening_opponent_control":
                        stats["n_intervening_suppressed"] += 1
            else:
                row["pass_suppressed_reason"] = None
                if t_rel_v is not None:
                    consumed[key].append((seg_id, passer_id, t_rel_v, orig_pair))
        else:
            row["pass_suppressed_reason"] = None

        prior_shots[key].append((seg_id, t_shot_v, shooter_id, int(row.get("event_id") or 0)))

    return out, stats


def _spatial_stint_weight(d_in: float) -> float:
    """Flat-top Gaussian spatial prior suppressing far (>= 35-50 ft) off-target stints.

    Flat (``1.0``) within normal NHL PBP scorer jitter (``<= 8 ft``), stays high
    (``~0.89``) at ``15 ft``, and drops toward ``0.10`` beyond ``50 ft`` so early
    blue-line or neutral-zone touches cannot beat genuine offensive-zone shot releases.
    """
    excess_ft = max(0.0, (float(d_in) / 12.0) - _SPATIAL_PLATEAU_FT)
    return _SPATIAL_FLOOR + (1.0 - _SPATIAL_FLOOR) * math.exp(-((excess_ft / _SPATIAL_SIGMA_FT) ** 2))


def _is_plausible_pre_shot_flight(
    *,
    flight_s: float,
    pass_dist_ft: float,
    in_oz: bool,
    pass_prob: float,
) -> bool:
    """Physical plausibility gate rejecting implausible long or slow pre-shot pass links.

    Offensive-zone passes (including all Royal Road passes) and passes shorter than
    ``75 ft`` are capped at ``<= 1.8 s``; any flight ``> 1.2 s`` must average at least
    ``22 ft/s`` (~15 mph) to reject slow loose-puck scrambles. Genuine cross-zone
    stretch/outlet passes (``not in_oz`` and ``>= 75 ft``) are allowed up to ``3.0 s``
    when backed by clear model confidence (``pass_prob >= 0.50``) and ``>= 22 ft/s``.
    """
    fl = float(flight_s)
    dist = float(pass_dist_ft)
    if fl < 0.0:
        return False
    if fl > _PASS_LONG_FLIGHT_SPEED_CHECK_S + 1e-6:
        if (dist / max(0.1, fl)) < _PASS_MIN_SPEED_LONG_FT_S:
            return False
    if fl <= _PASS_MAX_FLIGHT_OZ_S + 1e-6:
        return True
    return (
        (not in_oz)
        and fl <= _PASS_MAX_FLIGHT_STRETCH_S + 1e-6
        and dist >= _PASS_STRETCH_MIN_DIST_FT
        and float(pass_prob) >= _PASS_STRETCH_MIN_PROB
    )


def defending_goalie_pulled(situation_code: str | None, shooter_side: str | None) -> bool:
    """Return True iff NHL PBP ``situationCode`` indicates the defending goalie is pulled.

    NHL 4-digit ``situationCode`` layout:
    digit 0 = away goalie in net (``1``/``0``), digit 3 = home goalie in net (``1``/``0``).
    """
    if not situation_code or shooter_side not in ("home", "away"):
        return False
    sc = str(situation_code).strip()
    if len(sc) != 4 or not sc.isdigit():
        return False
    return sc[0] == "0" if shooter_side == "home" else sc[3] == "0"


def _in_crease_zone(x: float, y: float, attacked_net_x: float) -> bool:
    """Physical crease-zone anchor bounding recovered goalie samples near the attacked net."""
    depth_in = (x - GOAL_LINE_LEFT_IN) if attacked_net_x < 1200.0 else (GOAL_LINE_RIGHT_IN - x)
    return (
        _GOALIE_CREASE_DEPTH_MIN_IN <= depth_in <= _GOALIE_CREASE_DEPTH_MAX_IN
        and abs(y - CENTER_Y_IN) <= _GOALIE_CREASE_LAT_MAX_IN
    )


def _release_speed_tier(hold_time_s: float | None, has_pre_shot_pass: bool) -> str | None:
    """Classify post-pass shooter release speed into calibrated tiers."""
    if not has_pre_shot_pass or hold_time_s is None:
        return None
    h = float(hold_time_s)
    if h <= _RELEASE_ONE_TIMER_MAX_S + 1e-6:
        return "one_timer"
    if h <= _RELEASE_QUICK_MAX_S + 1e-6:
        return "quick_release"
    return "settled"


def _goalie_exact_crease_box_enabled(explicit: bool | None = None) -> bool:
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_GOALIE_EXACT_CREASE_BOX_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_GOALIE_EXACT_CREASE_BOX)


def _resolve_crease_goalie_xy(
    *,
    t_i: int,
    opp_team: int,
    attacked_net_x: float,
    player_xy: np.ndarray,
    player_present: np.ndarray,
    player_team: np.ndarray,
    player_is_goalie: np.ndarray,
    K_act: int,
    non_broadcast: np.ndarray | None = None,
    empty_net: bool = False,
    max_interp_half_steps: int = _GOALIE_INTERP_HALF_STEPS,
    max_nearest_steps: int = _GOALIE_NEAREST_STEPS,
    exact_crease_box: bool | None = None,
) -> tuple[tuple[float, float] | None, str | None, float | None]:
    """Resolve defending crease goalie ``(x, y)`` at 10 Hz frame ``t_i``.

    Never interpolates when ``empty_net`` is True or across a ``non_broadcast``
    frame boundary. Admits only roster-labeled defending ``player_is_goalie``
    tracks; crease-bounded samples must lie inside the physical crease zone
    (``depth in [-3, +15] ft``, ``|y - CENTER_Y| <= 10 ft``).
    """
    T = int(player_present.shape[0])
    if empty_net or t_i < 0 or t_i >= T:
        return None, None, None
    if non_broadcast is not None and bool(non_broadcast[t_i]):
        return None, None, None

    g_slots = [
        k for k in range(K_act)
        if int(player_team[k]) == opp_team and bool(player_is_goalie[k])
    ]
    if not g_slots:
        return None, None, None

    use_exact_box = _goalie_exact_crease_box_enabled(exact_crease_box)

    # 1. Exact frame (closest defending goalie inside the physical crease zone)
    exact_hits: list[tuple[float, float, float]] = []
    for k in g_slots:
        if player_present[t_i, k]:
            x, y = float(player_xy[t_i, k, 0]), float(player_xy[t_i, k, 1])
            ok = _in_crease_zone(x, y, attacked_net_x) if use_exact_box else (abs(x - attacked_net_x) <= 500.0)
            if ok:
                exact_hits.append((math.hypot(x - attacked_net_x, y - CENTER_Y_IN), x, y))
    if exact_hits:
        exact_hits.sort()
        return (exact_hits[0][1], exact_hits[0][2]), "exact", 0.0

    # 2. Bounded scan backward/forward within continuous broadcast camera span
    scan_steps = max(int(max_interp_half_steps), int(max_nearest_steps))
    if scan_steps <= 0:
        return None, None, None

    bef: tuple[int, float, float] | None = None
    for d in range(1, scan_steps + 1):
        j = t_i - d
        if j < 0 or (non_broadcast is not None and bool(non_broadcast[j])):
            break
        hits = []
        for k in g_slots:
            if player_present[j, k]:
                x, y = float(player_xy[j, k, 0]), float(player_xy[j, k, 1])
                if _in_crease_zone(x, y, attacked_net_x):
                    hits.append((math.hypot(x - attacked_net_x, y - CENTER_Y_IN), x, y))
        if hits:
            hits.sort()
            bef = (d, hits[0][1], hits[0][2])
            break

    aft: tuple[int, float, float] | None = None
    for d in range(1, scan_steps + 1):
        j = t_i + d
        if j >= T or (non_broadcast is not None and bool(non_broadcast[j])):
            break
        hits = []
        for k in g_slots:
            if player_present[j, k]:
                x, y = float(player_xy[j, k, 0]), float(player_xy[j, k, 1])
                if _in_crease_zone(x, y, attacked_net_x):
                    hits.append((math.hypot(x - attacked_net_x, y - CENTER_Y_IN), x, y))
        if hits:
            hits.sort()
            aft = (d, hits[0][1], hits[0][2])
            break

    # 2a. Bracketed linear interpolation within <= max_interp_half_steps each side
    if (
        bef is not None
        and aft is not None
        and bef[0] <= max_interp_half_steps
        and aft[0] <= max_interp_half_steps
        and math.hypot(aft[1] - bef[1], aft[2] - bef[2]) <= _GOALIE_INTERP_MAX_JUMP_IN
    ):
        db, xb, yb = bef
        da, xa, ya = aft
        alpha = db / float(db + da)
        gx = (1.0 - alpha) * xb + alpha * xa
        gy = (1.0 - alpha) * yb + alpha * ya
        return (gx, gy), "interp", round(max(db, da) * STEP_S, 2)

    # 2b. Single-sided clamped nearest lookup within tighter <= max_nearest_steps bound
    cands: list[tuple[int, int, float, float]] = []
    if bef is not None and bef[0] <= max_nearest_steps:
        cands.append((bef[0], 0, bef[1], bef[2]))  # prefer pre-shot frame on exact tie
    if aft is not None and aft[0] <= max_nearest_steps:
        cands.append((aft[0], 1, aft[1], aft[2]))
    if cands:
        cands.sort()
        d, _, gx, gy = cands[0]
        return (gx, gy), "nearest", round(d * STEP_S, 2)

    return None, None, None


def _parse_tip(text: str | None) -> float | None:
    if not text or ":" not in str(text):
        return None
    try:
        mm, ss = str(text).split(":", 1)
        return 60.0 * int(mm) + float(ss)
    except ValueError:
        return None


def guard_passer_shifts(rows: list[dict], segments: list[dict], shifts) -> dict[str, int]:
    """Validate the passer at puck release using the segment clock, before publication."""
    from deephockeyvision.identity.shift_charts import (
        reliable_shift_clock,
        shot_pass_action,
    )

    counts = {"anonymized": 0, "suppressed": 0}
    by_segment = {s["segment"]: s for s in segments}
    for row in rows:
        pid = row.get("passer_id")
        seg = by_segment.get(row.get("segment"))
        if not (pid and seg and row.get("has_pre_shot_pass") and row.get("covered")):
            continue
        period = seg.get("period")
        if not period or period != row.get("period") or not reliable_shift_clock(seg):
            continue
        try:
            v0, v1 = map(float, seg["video_span_sec"])
            c0, c1 = map(float, seg["game_clock_elapsed_span"])
            release = float(row["t_release_video"])
            player = int(pid)
        except (KeyError, TypeError, ValueError):
            continue
        # No extrapolation into cutaways, frozen clocks or a different period.
        if not v0 <= release <= v1:
            continue
        elapsed = c0 + (release - v0) * (c1 - c0) / (v1 - v0)
        action = shot_pass_action(shifts, player, period, elapsed, row.get("flight_s"), row.get("pass_dist_ft"))
        if action == "suppress":
            row.update(
                _empty_pass_fields(
                    row.get("pass_prob", 0.0),
                    release_guard="is_one_timer_strict" in row,
                    crease_interp="goalie_slide_ft" in row,
                    suppressed_reason="off_shift_short_handoff",
                    emit_suppressed_reason=True,
                )
            )
            row.pop("pointer_peak_prob", None)
            counts["suppressed"] += 1
        elif action == "anonymize":
            row.update(passer_id=None, passer_name=None, passer_is_identified=False)
            counts["anonymized"] += 1
    return counts


def _build_segments_index(game_dir: Path, game: GamePeriods) -> list[dict[str, Any]]:
    """Build per-segment ``game_sec_span`` and ``video_span_sec`` from ``segments/seg_*.json``."""
    out: list[dict[str, Any]] = []
    for seg_id, meta in sorted(segment_metas(game_dir).items()):
        vspan = meta.get("video_span_sec")
        if not vspan or len(vspan) != 2:
            continue
        period = meta.get("period")
        cspan = meta.get("game_clock_elapsed_span")
        gspan = None
        if period is not None and cspan and len(cspan) == 2:
            p0 = game.period_start_sec(int(period))
            gspan = [p0 + float(cspan[0]), p0 + float(cspan[1])]
        out.append({
            "segment": int(seg_id),
            "period": int(period) if period is not None else None,
            "video_span_sec": [float(vspan[0]), float(vspan[1])],
            "game_sec_span": gspan,
            "game_clock_elapsed_span": cspan,
        })
    return out


def match_play_to_segment(
    play: dict[str, Any],
    segments: list[dict[str, Any]],
    *,
    calibrated: bool = False,
) -> tuple[dict[str, Any] | None, float | None]:
    """Map a shot play to its covering live-play segment and video second.

    Prefers segments where the shot falls during or at the end of live play
    over a post-stoppage faceoff segment starting at the same clock second.
    When ``calibrated=True``, anchors ``t_v`` at the segment midpoint (matching
    ``SegmentSpanClock`` and removing Stage 1's 1.0 s pre-pad offset), widens
    the end-of-segment margin to ``+3.0 s``, and treats ``gsec - g0 <= 1.5 s``
    as a start-boundary tie-breaker against ending live-play segments.
    """
    period = play.get("period")
    gsec = play.get("game_sec")
    v_bundle = play.get("video_time_sec")

    if period is not None and gsec is not None:
        gsec_f = float(gsec)
        end_margin = 3.0 if calibrated else 2.5
        start_guard = 1.5 if calibrated else 0.5
        cands = []
        for s in segments:
            if s.get("period") != period:
                continue
            gspan = s.get("game_sec_span")
            vspan = s.get("video_span_sec")
            if not gspan or not vspan or len(gspan) != 2 or len(vspan) != 2:
                continue
            g0, g1 = float(gspan[0]), float(gspan[1])
            v0, v1 = float(vspan[0]), float(vspan[1])
            if g0 - 1.5 <= gsec_f <= g1 + end_margin:
                if calibrated:
                    t_v = max(v0, min(v1, 0.5 * (v0 + v1) + (gsec_f - 0.5 * (g0 + g1))))
                else:
                    t_v = max(v0, min(v1, v0 + (gsec_f - g0)))
                at_start_boundary = 1 if (gsec_f - g0) <= start_guard else 0
                dist = 0.0 if g0 <= gsec_f <= g1 else min(abs(gsec_f - g0), abs(gsec_f - g1))
                cands.append((at_start_boundary, dist, -(v1 - v0), s, t_v))
        if cands:
            cands.sort(key=lambda x: (x[0], x[1], x[2]))
            return cands[0][3], cands[0][4]

    if v_bundle is not None:
        tv = float(v_bundle)
        hits = []
        for s in segments:
            vspan = s.get("video_span_sec")
            if not vspan or len(vspan) != 2:
                continue
            v0, v1 = float(vspan[0]), float(vspan[1])
            if v0 - 1.0 <= tv <= v1 + 6.0:
                dist = 0.0 if v0 <= tv <= v1 else min(abs(tv - v0), abs(tv - v1))
                hits.append((dist, -v1, s, min(tv, v1)))
        if hits:
            hits.sort(key=lambda x: (x[0], x[1]))
            return hits[0][2], hits[0][3]

    return None, None


@dataclass
class _SegmentCacheEntry:
    tdoc: dict[str, Any]
    pdoc: dict[str, Any]
    cand_ts: list[float]
    cand_lists: list[list[tuple[float, float, float]]]
    maps: ClipMaps | None
    validity: CameraValidity
    puck_sampler: _Sampler
    puck_obs_ts: list[float]
    solve_window: tuple[float, float]


def _traj3d_from_pdoc(
    pdoc: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Build a 30 Hz continuous trajectory tuple from a segment puck JSON (e.g. puck_retracked)."""
    frames = pdoc.get("frames") or []
    ts: list[float] = []
    em: list[bool] = []
    xy: list[tuple[float, float]] = []
    p24: list[float] = []
    for fr in frames:
        x = fr.get("x")
        y = fr.get("y")
        t = fr.get("t")
        if x is None or y is None or t is None:
            continue
        st = str(fr.get("state") or "")
        ts.append(float(t))
        em.append(st in ("tracked", "coasted"))
        xy.append((float(x), float(y)))
        p24.append(0.90 if st == "tracked" else (0.72 if st == "coasted" else 0.35))
    if not ts:
        return None
    t_arr = np.asarray(ts, dtype=np.float32)
    return (
        t_arr,
        np.asarray(em, dtype=bool),
        np.asarray(xy, dtype=np.float32),
        np.asarray(p24, dtype=np.float32),
        np.zeros_like(t_arr),
    )


def _load_segment(
    gdir: Path,
    game_id: str,
    seg_id: int,
    goalie_ids: frozenset[str],
    *,
    prefer_retracked: bool = False,
) -> _SegmentCacheEntry | None:
    stem = f"{game_id}_seg{seg_id:04d}"
    t_path = gdir / "tracks" / f"{stem}.tracks.json"
    p_ret = gdir / "puck_retracked" / f"{stem}.puck.json"
    p_path = p_ret if (prefer_retracked and p_ret.exists()) else (gdir / "puck" / f"{stem}.puck.json")
    c_path = gdir / "puck_candidates" / f"{stem}.json"
    m_path = gdir / "occupancy_inferred" / f"{stem}.maps.npz"
    if not (t_path.exists() and p_path.exists() and c_path.exists()):
        return None
    tdoc = json.loads(t_path.read_text(encoding="utf-8"))
    pdoc = json.loads(p_path.read_text(encoding="utf-8"))
    stamp_goalie_flags(tdoc.get("tracks") or [], goalie_ids)
    cand_ts, cand_lists = load_raw_candidates_by_time(c_path)
    maps = ClipMaps.load(m_path) if m_path.exists() else None
    validity = CameraValidity(tdoc)
    puck_sampler, puck_obs_ts = build_puck_sampler(pdoc)
    sw = tdoc.get("solve_window_sec") or pdoc.get("window_sec") or [0.0, 1e9]
    return _SegmentCacheEntry(
        tdoc=tdoc,
        pdoc=pdoc,
        cand_ts=cand_ts,
        cand_lists=cand_lists,
        maps=maps,
        validity=validity,
        puck_sampler=puck_sampler,
        puck_obs_ts=puck_obs_ts,
        solve_window=(float(sw[0]), float(sw[1])),
    )


def _point_in_triangle_expanded(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
    pad_in: float = 18.0,
) -> bool:
    mx, my = 0.5 * (bx + cx), 0.5 * (by + cy)
    dx, dy = mx - ax, my - ay
    L = math.hypot(dx, dy)
    if L < 12.0:
        return False
    ux, uy = dx / L, dy / L
    s = (px - ax) * ux + (py - ay) * uy
    if s < 12.0 or s > L + 6.0:
        return False
    lat = abs(-(px - ax) * uy + (py - ay) * ux)
    frac = s / L
    half_w = (1.0 - frac) * pad_in + frac * (GOAL_POST_HALF_IN + pad_in)
    return lat <= half_w


def defensive_context(
    *,
    t_i: int,
    shooter_xy: tuple[float, float],
    shooter_team: int,
    attacked_net_x: float,
    player_xy: np.ndarray,
    player_present: np.ndarray,
    player_team: np.ndarray,
    player_is_goalie: np.ndarray,
    K_act: int,
    non_broadcast: np.ndarray | None = None,
    empty_net: bool = False,
    crease_interp: bool = False,
) -> dict[str, Any]:
    sx, sy = shooter_xy
    nx, ny = attacked_net_x, CENTER_Y_IN
    shot_dx, shot_dy = nx - sx, ny - sy
    shot_len = math.hypot(shot_dx, shot_dy)

    nearest_def_in = None
    n_def_6ft = 0
    n_def_lane = 0
    n_att_oz = 0
    n_def_oz = 0
    goalie_xy: tuple[float, float] | None = None
    goalie_src: str | None = None
    goalie_dt_s: float | None = None

    for k in range(K_act):
        if not player_present[t_i, k]:
            continue
        x, y = float(player_xy[t_i, k, 0]), float(player_xy[t_i, k, 1])
        is_same = int(player_team[k]) == shooter_team
        is_g = bool(player_is_goalie[k])

        in_oz = (x <= BLUE_LINE_LEFT_IN) if attacked_net_x < 1200.0 else (x >= BLUE_LINE_RIGHT_IN)
        if not is_g and in_oz:
            if is_same:
                n_att_oz += 1
            else:
                n_def_oz += 1

        if is_same:
            continue
        if is_g:
            if not crease_interp and abs(x - attacked_net_x) <= 500.0:
                goalie_xy = (x, y)
            continue

        d = math.hypot(x - sx, y - sy)
        if nearest_def_in is None or d < nearest_def_in:
            nearest_def_in = d
        if d <= 72.0:
            n_def_6ft += 1
        if _point_in_triangle_expanded(
            x, y, sx, sy, nx, ny - GOAL_POST_HALF_IN, nx, ny + GOAL_POST_HALF_IN, pad_in=18.0
        ):
            n_def_lane += 1

    if crease_interp:
        opp_team = 1 - int(shooter_team)
        goalie_xy, goalie_src, goalie_dt_s = _resolve_crease_goalie_xy(
            t_i=t_i,
            opp_team=opp_team,
            attacked_net_x=attacked_net_x,
            player_xy=player_xy,
            player_present=player_present,
            player_team=player_team,
            player_is_goalie=player_is_goalie,
            K_act=K_act,
            non_broadcast=non_broadcast,
            empty_net=empty_net,
        )

    goalie_depth_ft = None
    goalie_lat_off_ft = None
    if goalie_xy is not None:
        gx, gy = goalie_xy
        if attacked_net_x < 1200.0:
            goalie_depth_ft = round((gx - GOAL_LINE_LEFT_IN) / 12.0, 2)
        else:
            goalie_depth_ft = round((GOAL_LINE_RIGHT_IN - gx) / 12.0, 2)
        if shot_len > 12.0:
            lat_in = abs((gx - sx) * (-shot_dy / shot_len) + (gy - sy) * (shot_dx / shot_len))
            goalie_lat_off_ft = round(lat_in / 12.0, 2)

    out: dict[str, Any] = {
        "nearest_def_ft": round(nearest_def_in / 12.0, 2) if nearest_def_in is not None else None,
        "n_def_within_6ft": int(n_def_6ft),
        "defenders_in_shot_lane": int(n_def_lane),
        "goalie_tracked": goalie_xy is not None,
        "goalie_depth_ft": goalie_depth_ft,
        "goalie_lateral_off_ft": goalie_lat_off_ft,
        "n_att_in_oz": int(n_att_oz),
        "n_def_in_oz": int(n_def_oz),
    }
    if crease_interp:
        out["goalie_track_source"] = goalie_src
        out["goalie_interp_dt_s"] = goalie_dt_s
    return out


def _attacked_net_x(
    *,
    shooter_side: str,
    period: int | None,
    game: GamePeriods,
    t_i: int,
    player_xy: np.ndarray,
    player_present: np.ndarray,
    player_team: np.ndarray,
    player_is_goalie: np.ndarray,
    K_act: int,
    pbp_x_ft: float | None,
) -> float:
    opp_team = 1 if shooter_side == "home" else 0
    for k in range(K_act):
        if player_present[t_i, k] and player_is_goalie[k] and int(player_team[k]) == opp_team:
            gx = float(player_xy[t_i, k, 0])
            if gx < 700.0:
                return GOAL_LINE_LEFT_IN
            if gx > 1700.0:
                return GOAL_LINE_RIGHT_IN
    if period is not None:
        hdef = game.side_defended_by(int(period), "home")
        if hdef in ("left", "right"):
            home_attacks_left = hdef == "right"
            attacks_left = home_attacks_left if shooter_side == "home" else (not home_attacks_left)
            return GOAL_LINE_LEFT_IN if attacks_left else GOAL_LINE_RIGHT_IN
    if pbp_x_ft is not None and pbp_x_ft != 0:
        return GOAL_LINE_RIGHT_IN if pbp_x_ft > 0 else GOAL_LINE_LEFT_IN
    return GOAL_LINE_RIGHT_IN


def _shot_window_bounds(
    seg: dict[str, Any],
    solve_window: tuple[float, float],
    t_v_est: float,
    *,
    calibrated: bool,
) -> tuple[float, float]:
    """Return ``(w_lo, w_hi)`` video-second bounds for one shot window."""
    vspan = seg["video_span_sec"]
    seg_lo = max(float(vspan[0]), solve_window[0])
    seg_hi = min(float(vspan[1]), solve_window[1])
    if calibrated:
        w_hi = min(seg_hi, t_v_est + _CAL_WIN_HI_PAD_S)
        w_lo = max(seg_lo, min(t_v_est - _CAL_WIN_PRE_MIN_S, w_hi - _CAL_WIN_SPAN_S))
    else:
        w_hi = min(seg_hi, t_v_est + 2.0)
        w_lo = max(seg_lo, w_hi - 12.5)
    return w_lo, w_hi


def _temporal_stint_weight(
    dt_cal: float,
    *,
    plateau_lo: float = -1.8,
    plateau_hi: float = 0.6,
    sigma_lo: float = 1.6,
    sigma_hi: float = 1.0,
) -> float:
    """Outcome-blind flat-top temporal prior around calibrated shot time."""
    if dt_cal < plateau_lo:
        return math.exp(-((dt_cal - plateau_lo) / sigma_lo) ** 2)
    if dt_cal > plateau_hi:
        return math.exp(-((dt_cal - plateau_hi) / sigma_hi) ** 2)
    return 1.0


def _pool_shooter_slots(
    active_slots: list[int],
    owner_probs: np.ndarray,
    release_probs: np.ndarray,
    player_present: np.ndarray,
    K_act: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pool ownership and release evidence across duplicate track slots per frame."""
    T = int(player_present.shape[0])
    p_pres = np.zeros((T,), dtype=bool)
    p_own = np.zeros((T,), dtype=np.float32)
    p_rel = np.zeros((T,), dtype=np.float32)
    slot_at = np.full((T,), -1, dtype=np.int32)
    is_top = np.zeros((T,), dtype=bool)
    top_slots = np.argmax(owner_probs[:, 1 : K_act + 1], axis=1) if K_act > 0 else np.full((T,), -1)
    for i in range(T):
        pres = [k for k in active_slots if bool(player_present[i, k])]
        if not pres:
            continue
        p_pres[i] = True
        own_sum = 0.0
        rel_max = 0.0
        best_k = pres[0]
        best_ev = -1.0
        top_k = int(top_slots[i])
        for k in pres:
            po = float(owner_probs[i, k + 1])
            pr = float(release_probs[i, k])
            own_sum += po
            if pr > rel_max:
                rel_max = pr
            ev = po + 1.2 * pr
            if ev > best_ev:
                best_ev = ev
                best_k = k
            if k == top_k:
                is_top[i] = True
        p_own[i] = min(1.0, own_sum)
        p_rel[i] = rel_max
        slot_at[i] = best_k
    return p_pres, p_own, p_rel, slot_at, is_top


def _extract_calibration_anchor(
    *,
    shooter_pid: str | None,
    pbp_xy_in: tuple[float, float] | None,
    t_v_est: float,
    video_times: np.ndarray,
    owner_probs: np.ndarray,
    release_probs: np.ndarray,
    player_xy: np.ndarray,
    player_present: np.ndarray,
    track_meta: list[dict[str, Any]],
    shot_release_guard: bool = False,
) -> float | None:
    """Extract one outcome-blind high-confidence exact-ID offset sample ``t_rel - t_v_est``."""
    if shooter_pid is None:
        return None
    T = len(video_times)
    K_act = len(track_meta)
    id_slots = [
        k for k, m in enumerate(track_meta)
        if m["is_identified"] and m["player_id"] == shooter_pid
    ]
    if not id_slots:
        return None

    lo_t = t_v_est + _CAL_SEARCH_LO_S
    hi_t = t_v_est + _CAL_SEARCH_HI_S
    cand_ts = [i for i in range(T) if lo_t <= float(video_times[i]) <= hi_t]
    if not cand_ts:
        return None

    p_pres, p_own, p_rel, slot_at, _is_top = _pool_shooter_slots(
        id_slots, owner_probs, release_probs, player_present, K_act
    )
    active = [
        i for i in cand_ts
        if p_pres[i] and (float(p_own[i]) >= 0.30 or float(p_rel[i]) >= 0.25)
    ]
    if not active:
        return None

    stints: list[list[int]] = []
    for idx in active:
        if stints and (idx - stints[-1][-1]) <= 3:
            stints[-1].append(idx)
        else:
            stints.append([idx])

    best_sc = -1.0
    best_dt: float | None = None
    for st in stints:
        peak = max(float(p_own[i]) + 0.8 * float(p_rel[i]) for i in st)
        if peak < 0.55:
            continue
        i_rel = st[-1]
        tail = [i for i in range(max(st[0], i_rel - 2), min(T, i_rel + 2)) if p_pres[i]]
        if tail:
            best_r = max(tail, key=lambda i: float(p_rel[i]))
            if float(p_rel[best_r]) >= 0.18:
                i_rel = best_r
        dt = float(video_times[i_rel]) - t_v_est
        w_sp = 1.0
        sk = int(slot_at[i_rel])
        if pbp_xy_in is not None and sk >= 0:
            d_in = math.hypot(
                float(player_xy[i_rel, sk, 0]) - pbp_xy_in[0],
                float(player_xy[i_rel, sk, 1]) - pbp_xy_in[1],
            )
            w_sp = _spatial_stint_weight(d_in) if shot_release_guard else (0.40 + 0.60 * math.exp(-d_in / 240.0))
        w_prior = math.exp(-((dt - 0.5) / 4.5) ** 2)
        sc = min(peak, 1.35) * w_sp * w_prior
        if sc > best_sc:
            best_sc = sc
            best_dt = dt
    return best_dt


def _calibrate_game_shot_offsets(
    anchors_by_period: dict[int, list[float]],
    *,
    prior: float = _CAL_PRIOR_DELTA_S,
) -> tuple[float, dict[int, float], dict[str, Any]]:
    """Estimate robust bounded per-game and per-period clock offsets ``delta_pbp_s``."""
    all_obs = [float(d) for vals in anchors_by_period.values() for d in vals]
    n_total = len(all_obs)
    if n_total < _CAL_MIN_GAME_INLIERS:
        return prior, {}, {
            "delta_game_s": round(prior, 3),
            "fallback": True,
            "reason": "insufficient_anchors",
            "n_anchors": n_total,
            "n_inliers": 0,
            "mad_s": None,
            "per_period_s": {},
        }

    arr = np.asarray(all_obs, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    inliers = arr[np.abs(arr - med) <= _CAL_INLIER_TOL_S]
    n_in = int(len(inliers))
    if n_in < _CAL_MIN_GAME_INLIERS or (n_in / float(n_total) < 0.40 and mad > 1.35):
        return prior, {}, {
            "delta_game_s": round(prior, 3),
            "fallback": True,
            "reason": "high_dispersion",
            "n_anchors": n_total,
            "n_inliers": n_in,
            "mad_s": round(mad, 3),
            "per_period_s": {},
        }

    med_in = float(np.median(inliers))
    w_g = n_in / float(n_in + 4.0)
    delta_game = float(np.clip(w_g * med_in + (1.0 - w_g) * prior, _CAL_MIN_DELTA_S, _CAL_MAX_DELTA_S))

    per_deltas: dict[int, float] = {}
    for per, vals in sorted(anchors_by_period.items()):
        if len(vals) < _CAL_MIN_PERIOD_INLIERS:
            per_deltas[int(per)] = delta_game
            continue
        pa = np.asarray(vals, dtype=np.float64)
        pmed = float(np.median(pa))
        pmad = float(np.median(np.abs(pa - pmed)))
        pin = pa[np.abs(pa - pmed) <= _CAL_INLIER_TOL_S]
        if len(pin) >= _CAL_MIN_PERIOD_INLIERS and pmad <= 1.25:
            pmed_in = float(np.median(pin))
            w_p = len(pin) / float(len(pin) + 6.0)
            per_deltas[int(per)] = float(
                np.clip(w_p * pmed_in + (1.0 - w_p) * delta_game, _CAL_MIN_DELTA_S, _CAL_MAX_DELTA_S)
            )
        else:
            per_deltas[int(per)] = delta_game

    return delta_game, per_deltas, {
        "delta_game_s": round(delta_game, 3),
        "fallback": False,
        "reason": None,
        "n_anchors": n_total,
        "n_inliers": n_in,
        "mad_s": round(mad, 3),
        "per_period_s": {str(k): round(v, 3) for k, v in sorted(per_deltas.items())},
    }


def _pack_slim_out_list(out_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compact CPU snapshot of backbone outputs needed for deferred pointer/pre-shot queries."""
    packed: list[dict[str, Any]] = []
    for out in out_list:
        item: dict[str, Any] = {}
        if "h" in out and isinstance(out["h"], torch.Tensor):
            item["h"] = out["h"].detach().to(device="cpu", dtype=torch.float16)
        for key in ("owner_logits", "release_logits"):
            if key in out and isinstance(out[key], torch.Tensor):
                item[key] = out[key].detach().to(device="cpu", dtype=torch.float32)
        if "stage1" in out and isinstance(out["stage1"], dict):
            s1: dict[str, Any] = {}
            if "h" in out["stage1"] and isinstance(out["stage1"]["h"], torch.Tensor):
                s1["h"] = out["stage1"]["h"].detach().to(device="cpu", dtype=torch.float16)
            for key in ("owner_logits", "release_logits"):
                if key in out["stage1"] and isinstance(out["stage1"][key], torch.Tensor):
                    s1[key] = out["stage1"][key].detach().to(device="cpu", dtype=torch.float32)
            item["stage1"] = s1
        packed.append(item)
    return packed


def _unpack_slim_out_list(packed: list[dict[str, Any]], device: torch.device) -> list[dict[str, Any]]:
    """Restore slim CPU backbone outputs to ``float32`` on ``device`` for one shot."""
    restored: list[dict[str, Any]] = []
    for item in packed:
        out: dict[str, Any] = {}
        for k, v in item.items():
            if k == "stage1" and isinstance(v, dict):
                out["stage1"] = {
                    sk: sv.to(device=device, dtype=torch.float32) if isinstance(sv, torch.Tensor) else sv
                    for sk, sv in v.items()
                }
            elif isinstance(v, torch.Tensor):
                out[k] = v.to(device=device, dtype=torch.float32)
            else:
                out[k] = v
        restored.append(out)
    return restored


def _slice_traj3d(
    traj3d: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None,
    t_lo: float,
    t_hi: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None:
    if traj3d is None or len(traj3d[0]) == 0:
        return traj3d
    t_arr = traj3d[0]
    mask = (t_arr >= float(t_lo)) & (t_arr <= float(t_hi))
    if not mask.any():
        return None
    z = traj3d[4]
    return (
        np.ascontiguousarray(t_arr[mask]),
        np.ascontiguousarray(traj3d[1][mask]),
        np.ascontiguousarray(traj3d[2][mask]),
        np.ascontiguousarray(traj3d[3][mask]),
        np.ascontiguousarray(z[mask]) if z is not None else None,
    )


def _slim_win(win: dict[str, Any]) -> dict[str, Any]:
    keep = (
        "T",
        "K_act",
        "player_xy",
        "player_present",
        "player_team",
        "player_is_goalie",
        "non_broadcast",
        "video_times",
        "raw_puck_xy",
        "raw_puck_state",
        "track_meta",
        "player_ids",
    )
    return {k: win[k] for k in keep if k in win}


@dataclass
class _PendingShotSlice:
    idx: int
    seg_id: int
    pl: dict[str, Any]
    pbp_xy_in: tuple[float, float] | None
    t_v_est: float
    win: dict[str, Any]
    video_times: np.ndarray
    owner_probs: np.ndarray
    release_probs: np.ndarray
    rec_probs: np.ndarray
    stick_off: np.ndarray
    out_slim: list[dict[str, Any]]
    ctrl_probs: np.ndarray | None
    to_probs: np.ndarray | None
    free_grid_probs_f16: np.ndarray | None
    traj3d_30hz: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None
    anchor_dt: float | None


def _localize_shooter_and_shot_frame(
    *,
    shooter_pid: str | None,
    shooter_team_int: int,
    pbp_xy_in: tuple[float, float] | None,
    t_v_est: float,
    video_times: np.ndarray,
    owner_probs: np.ndarray,
    release_probs: np.ndarray,
    player_xy: np.ndarray,
    player_present: np.ndarray,
    player_team: np.ndarray,
    player_is_goalie: np.ndarray,
    track_meta: list[dict[str, Any]],
    t_v_cal: float | None = None,
    calibrated: bool = False,
    return_recv_slot: bool = False,
    shot_release_guard: bool = False,
) -> tuple[Any, ...]:
    T = len(video_times)
    K_act = len(track_meta)

    if not calibrated:
        lo_t = t_v_est - 3.5
        hi_t = t_v_est + 1.5
        cand_ts = [i for i in range(T) if lo_t <= float(video_times[i]) <= hi_t]
        if not cand_ts:
            cand_ts = list(range(max(0, T - 35), T))

        id_slots = [
            k for k, m in enumerate(track_meta)
            if shooter_pid is not None and m["is_identified"] and m["player_id"] == shooter_pid
        ]
        shooter_k = None
        method = "unmatched"
        if id_slots:
            best_s = max(id_slots, key=lambda k: int(player_present[cand_ts, k].sum()))
            if player_present[cand_ts, best_s].any():
                shooter_k = best_s
                method = "exact_id"

        if shooter_k is None:
            best_score = -1.0
            for k in range(K_act):
                if int(player_team[k]) != shooter_team_int or player_is_goalie[k]:
                    continue
                pres_ts = [i for i in cand_ts if player_present[i, k]]
                if not pres_ts:
                    continue
                max_ev = max(float(owner_probs[i, k + 1] + 1.2 * release_probs[i, k]) for i in pres_ts)
                prox = 1.0
                if pbp_xy_in is not None:
                    min_d = min(
                        math.hypot(float(player_xy[i, k, 0]) - pbp_xy_in[0], float(player_xy[i, k, 1]) - pbp_xy_in[1])
                        for i in pres_ts
                    )
                    prox = math.exp(-min_d / 180.0)
                sc = (max_ev + 0.05) * (0.4 + 0.6 * prox)
                if sc > best_score:
                    best_score = sc
                    shooter_k = k
            if shooter_k is not None:
                method = "team_spatial_fallback"

        if shooter_k is None:
            return None, None, None, "no_shooter_track"

        active: list[int] = []
        for i in cand_ts:
            if not player_present[i, shooter_k]:
                continue
            po = float(owner_probs[i, shooter_k + 1])
            pr = float(release_probs[i, shooter_k])
            top_k = int(np.argmax(owner_probs[i, 1 : K_act + 1]))
            if po >= 0.22 or pr >= 0.18 or (top_k == shooter_k and po >= 0.14):
                active.append(i)

        if active:
            stints: list[list[int]] = []
            for idx in active:
                if stints and (idx - stints[-1][-1]) <= 3:
                    stints[-1].append(idx)
                else:
                    stints.append([idx])
            best_stint = stints[-1]
            if len(stints) > 1:
                last_peak = max(float(owner_probs[i, shooter_k + 1] + release_probs[i, shooter_k]) for i in stints[-1])
                prev_peak = max(float(owner_probs[i, shooter_k + 1] + release_probs[i, shooter_k]) for i in stints[-2])
                if last_peak < 0.30 and prev_peak > last_peak + 0.25:
                    best_stint = stints[-2]
            i_shot = best_stint[-1]
            tail = [i for i in range(max(best_stint[0], i_shot - 2), min(T, i_shot + 2)) if player_present[i, shooter_k]]
            if tail:
                best_rel_i = max(tail, key=lambda i: float(release_probs[i, shooter_k]))
                if float(release_probs[best_rel_i, shooter_k]) >= 0.18:
                    i_shot = best_rel_i
            i_recv = best_stint[0]
            gap = 0
            j = i_recv - 1
            while j >= 0 and gap <= 1:
                if player_present[j, shooter_k] and float(owner_probs[j, shooter_k + 1]) >= 0.30:
                    i_recv = j
                    gap = 0
                else:
                    gap += 1
                j -= 1
        else:
            pres_ts = [i for i in cand_ts if player_present[i, shooter_k]]
            if not pres_ts:
                return shooter_k, None, None, "shooter_not_present"
            i_shot = max(
                pres_ts,
                key=lambda i: (
                    float(owner_probs[i, shooter_k + 1])
                    + 1.2 * float(release_probs[i, shooter_k])
                    + 0.15 * math.exp(-((float(video_times[i]) - t_v_est) / 2.0) ** 2)
                ),
            )
            i_recv = i_shot

        return shooter_k, i_recv, i_shot, method

    # Calibrated path: recentered window, split-track id_slots pooling, rebound-safe stint scoring
    anchor_t = float(t_v_est if t_v_cal is None else t_v_cal)
    lo_t = anchor_t + _CAL_LOC_LO_S
    hi_t = anchor_t + _CAL_LOC_HI_S
    cand_ts = [i for i in range(T) if lo_t <= float(video_times[i]) <= hi_t]
    if not cand_ts and T > 0:
        nearest = int(np.argmin(np.abs(video_times - anchor_t)))
        cand_ts = list(range(max(0, nearest - 17), min(T, nearest + 18)))

    id_slots = [
        k for k, m in enumerate(track_meta)
        if shooter_pid is not None and m["is_identified"] and m["player_id"] == shooter_pid
    ]
    active_slots: list[int] = []
    method = "unmatched"
    if id_slots and any(bool(player_present[cand_ts, k].any()) for k in id_slots):
        active_slots = id_slots
        method = "exact_id"
    else:
        best_score = -1.0
        best_k: int | None = None
        for k in range(K_act):
            if int(player_team[k]) != shooter_team_int or player_is_goalie[k]:
                continue
            pres_ts = [i for i in cand_ts if player_present[i, k]]
            if not pres_ts:
                continue
            if shot_release_guard:
                def _slot_frame_sc(i: int) -> float:
                    wt_i = _temporal_stint_weight(float(video_times[i]) - anchor_t)
                    ws_i = 1.0
                    if pbp_xy_in is not None:
                        d_i = math.hypot(
                            float(player_xy[i, k, 0]) - pbp_xy_in[0],
                            float(player_xy[i, k, 1]) - pbp_xy_in[1],
                        )
                        ws_i = _spatial_stint_weight(d_i)
                    return (
                        (float(owner_probs[i, k + 1]) + 1.2 * float(release_probs[i, k]) + 0.08)
                        * (0.5 + 0.5 * wt_i)
                        * ws_i
                    )

                sc = max(_slot_frame_sc(i) for i in pres_ts)
            else:
                best_f = max(
                    pres_ts,
                    key=lambda i: (
                        (float(owner_probs[i, k + 1]) + 1.2 * float(release_probs[i, k]) + 0.05)
                        * _temporal_stint_weight(float(video_times[i]) - anchor_t)
                    ),
                )
                max_ev = float(owner_probs[best_f, k + 1]) + 1.2 * float(release_probs[best_f, k])
                wt = _temporal_stint_weight(float(video_times[best_f]) - anchor_t)
                prox = 1.0
                if pbp_xy_in is not None:
                    min_d = min(
                        math.hypot(float(player_xy[i, k, 0]) - pbp_xy_in[0], float(player_xy[i, k, 1]) - pbp_xy_in[1])
                        for i in pres_ts
                    )
                    prox = math.exp(-min_d / 180.0)
                sc = (max_ev + 0.05) * (0.4 + 0.6 * prox) * (0.5 + 0.5 * wt)
            if sc > best_score:
                best_score = sc
                best_k = k
        if best_k is not None:
            active_slots = [best_k]
            method = "team_spatial_fallback"

    if not active_slots:
        if return_recv_slot:
            return None, None, None, "no_shooter_track", None
        return None, None, None, "no_shooter_track"

    p_pres, p_own, p_rel, slot_at, is_top = _pool_shooter_slots(
        active_slots, owner_probs, release_probs, player_present, K_act
    )
    active = [
        i for i in cand_ts
        if p_pres[i] and (
            float(p_own[i]) >= 0.22
            or float(p_rel[i]) >= 0.18
            or (bool(is_top[i]) and float(p_own[i]) >= 0.14)
        )
    ]

    if active:
        stints: list[list[int]] = []
        for idx in active:
            if stints and (idx - stints[-1][-1]) <= 3:
                stints[-1].append(idx)
            else:
                stints.append([idx])

        def _stint_release_and_score(st: list[int]) -> tuple[float, int]:
            i_rel = st[-1]
            # Look back up to 0.6 s into the stint tail so lingering low-own
            # post-release frames do not mask the true peak release frame.
            tail = [i for i in range(max(st[0], i_rel - 6), min(T, i_rel + 2)) if p_pres[i]]
            if tail:
                best_rel_i = max(tail, key=lambda i: float(p_rel[i]) + 0.25 * float(p_own[i]))
                if float(p_rel[best_rel_i]) >= 0.18:
                    i_rel = best_rel_i
            ev = max(float(p_own[i]) + float(p_rel[i]) for i in st)
            wt = _temporal_stint_weight(float(video_times[i_rel]) - anchor_t)
            ws = 1.0
            sk = int(slot_at[i_rel])
            if pbp_xy_in is not None and sk >= 0:
                d_in = math.hypot(
                    float(player_xy[i_rel, sk, 0]) - pbp_xy_in[0],
                    float(player_xy[i_rel, sk, 1]) - pbp_xy_in[1],
                )
                ws = _spatial_stint_weight(d_in) if shot_release_guard else (0.55 + 0.45 * math.exp(-d_in / 240.0))
            return (min(ev, 1.35) + 0.10) * wt * ws, i_rel

        best_stint = stints[0]
        best_sc, i_shot = _stint_release_and_score(stints[0])
        for st in stints[1:]:
            sc, i_rel = _stint_release_and_score(st)
            if sc > best_sc:
                best_sc = sc
                best_stint = st
                i_shot = i_rel

        shooter_k = int(slot_at[i_shot])
        if shooter_k < 0:
            if return_recv_slot:
                return None, None, None, "shooter_not_present", None
            return None, None, None, "shooter_not_present"

        # Causal reception onset walked across the POOLED shooter stream so
        # track fragmentation mid-carry never truncates the reception onset.
        i_recv = best_stint[0]
        gap = 0
        j = i_recv - 1
        while j >= 0 and gap <= 2:
            if bool(p_pres[j]) and float(p_own[j]) >= 0.22:
                i_recv = j
                gap = 0
            else:
                gap += 1
            j -= 1
        if i_recv > i_shot:
            i_recv = i_shot
        if return_recv_slot:
            recv_k = int(slot_at[i_recv]) if int(slot_at[i_recv]) >= 0 else shooter_k
            return shooter_k, i_recv, i_shot, method, recv_k
    else:
        pres_ts = [i for i in cand_ts if p_pres[i]]
        if not pres_ts:
            if return_recv_slot:
                return active_slots[0], None, None, "shooter_not_present", None
            return active_slots[0], None, None, "shooter_not_present"

        def _fallback_key(i: int) -> float:
            wt = _temporal_stint_weight(float(video_times[i]) - anchor_t)
            sk = int(slot_at[i])
            if shot_release_guard:
                ws = 1.0
                if pbp_xy_in is not None and sk >= 0:
                    d_in = math.hypot(
                        float(player_xy[i, sk, 0]) - pbp_xy_in[0],
                        float(player_xy[i, sk, 1]) - pbp_xy_in[1],
                    )
                    ws = _spatial_stint_weight(d_in)
                return (float(p_own[i]) + 1.2 * float(p_rel[i]) + 0.15) * (0.4 + 0.6 * wt) * ws
            ws = 0.0
            if pbp_xy_in is not None and sk >= 0:
                d_in = math.hypot(
                    float(player_xy[i, sk, 0]) - pbp_xy_in[0],
                    float(player_xy[i, sk, 1]) - pbp_xy_in[1],
                )
                ws = math.exp(-d_in / 240.0)
            return float(p_own[i]) + 1.2 * float(p_rel[i]) + 0.20 * wt + 0.15 * ws

        i_shot = max(pres_ts, key=_fallback_key)
        shooter_k = int(slot_at[i_shot])
        if shooter_k < 0:
            if return_recv_slot:
                return None, None, None, "shooter_not_present", None
            return None, None, None, "shooter_not_present"
        i_recv = i_shot
        if return_recv_slot:
            return shooter_k, i_recv, i_shot, method, shooter_k

    return shooter_k, i_recv, i_shot, method


def _pbp_shot_events(pbp: dict[str, Any], game: GamePeriods) -> list[dict[str, Any]]:
    home_id = (pbp.get("homeTeam") or {}).get("id")
    away_id = (pbp.get("awayTeam") or {}).get("id")
    home_ab = (pbp.get("homeTeam") or {}).get("abbrev")
    away_ab = (pbp.get("awayTeam") or {}).get("abbrev")
    roster_names: dict[str, str] = {}
    for spot in pbp.get("rosterSpots") or []:
        pid = spot.get("playerId")
        if pid is None:
            continue
        fn = (spot.get("firstName") or {}).get("default") or ""
        ln = (spot.get("lastName") or {}).get("default") or ""
        roster_names[str(pid)] = f"{fn[:1]}. {ln}".strip(". ")

    out: list[dict[str, Any]] = []
    for pl in sorted(pbp.get("plays") or [], key=lambda p: p.get("sortOrder", 0)):
        kind = pl.get("typeDescKey")
        if kind not in SHOT_TYPES:
            continue
        desc = pl.get("periodDescriptor") or {}
        if desc.get("periodType") == "SO":
            continue
        period = desc.get("number")
        tip_s = _parse_tip(pl.get("timeInPeriod"))
        if period is None or tip_s is None:
            continue
        det = pl.get("details") or {}
        owner_tid = det.get("eventOwnerTeamId")
        side = "home" if owner_tid == home_id else ("away" if owner_tid == away_id else None)
        team = home_ab if side == "home" else (away_ab if side == "away" else None)
        sh_id = det.get("scoringPlayerId") if kind == "goal" else det.get("shootingPlayerId")
        a1_id = det.get("assist1PlayerId") if kind == "goal" else None
        out.append({
            "event_id": int(pl["eventId"]),
            "type": str(kind),
            "is_goal": kind == "goal",
            "period": int(period),
            "time_in_period": pl.get("timeInPeriod"),
            "game_sec": round(game.period_start_sec(int(period)) + tip_s, 1),
            "side": side,
            "team": team,
            "situation_code": pl.get("situationCode"),
            "shot_sub_type": det.get("shotType"),
            "pbp_x_ft": det.get("xCoord"),
            "pbp_y_ft": det.get("yCoord"),
            "shooter_id": str(sh_id) if sh_id is not None else None,
            "shooter_name": roster_names.get(str(sh_id)) if sh_id is not None else None,
            "pbp_assist1_id": str(a1_id) if a1_id is not None else None,
            "pbp_assist1_name": roster_names.get(str(a1_id)) if a1_id is not None else None,
        })
    return out


class GameShotsSession:
    """Stateful per-game shot scorer supporting single-pass per-segment execution."""

    def __init__(
        self,
        game_id: str,
        season_start: int,
        base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
        *,
        game_dir: Path | None = None,
        calibrated_shot_align: bool | None = None,
        goalie_crease_interp: bool | None = None,
        shot_release_guard: bool | None = None,
        shot_assist_single_credit: bool | None = None,
        blocked_shot_pbp_guard: bool | None = None,
    ) -> None:
        self.game_id = str(game_id)
        self.season_start = int(season_start)
        self.base_dir = Path(base_directory)
        self.gdir = Path(game_dir) if game_dir else identity_game_dir(game_id, season_start, self.base_dir)
        self.calibrated_shot_align = calibrated_shot_align_enabled(calibrated_shot_align)
        self.goalie_crease_interp = goalie_crease_interp_enabled(goalie_crease_interp)
        self.shot_release_guard = shot_release_guard_enabled(shot_release_guard)
        self.shot_assist_single_credit = shot_assist_single_credit_enabled(shot_assist_single_credit)
        self.blocked_shot_pbp_guard = blocked_shot_pbp_guard_enabled(blocked_shot_pbp_guard)
        self.pbp = load_play_by_play(game_id, season_start, self.base_dir)
        self.game = GamePeriods.from_play_by_play(self.pbp)
        self.segments = _build_segments_index(self.gdir, self.game)
        self.passer_shifts = None
        if os.getenv("HOCKEYVISION_SHIFT_PASS_GUARD") == "1":
            from deephockeyvision.identity.shift_charts import ShiftChart, conflicting_periods

            try:
                if not conflicting_periods(self.segments, self.pbp):
                    self.passer_shifts = ShiftChart.load(self.game_id, season_start, self.base_dir)
            except (OSError, KeyError, ValueError):
                pass

        self.shoots_map: dict[str, str | None] = {}
        self.name_map: dict[str, str] = {}
        goalie_set: set[str] = set()
        try:
            roster = GameRoster.load(self.game_id, season_start, self.base_dir)
            for pid, pl in roster.players.items():
                spid = str(pid)
                self.shoots_map[spid] = pl.shoots_catches
                if getattr(pl, "full_name", None):
                    self.name_map[spid] = str(pl.full_name)
                if getattr(pl, "position", None) == "G":
                    goalie_set.add(spid)
        except Exception:
            pass
        for spot in self.pbp.get("rosterSpots") or []:
            pid = spot.get("playerId")
            if pid is None:
                continue
            spid = str(pid)
            fn = (spot.get("firstName") or {}).get("default") or ""
            ln = (spot.get("lastName") or {}).get("default") or ""
            self.name_map.setdefault(spid, f"{fn[:1]}. {ln}".strip(". "))
            if spot.get("positionCode") == "G":
                goalie_set.add(spid)
        self.goalie_ids = frozenset(goalie_set)

        self.shot_plays = _pbp_shot_events(self.pbp, self.game)
        self._rows: list[dict[str, Any] | None] = [None] * len(self.shot_plays)
        self.by_segment: dict[int, list[tuple[int, dict[str, Any], dict[str, Any], float]]] = {}
        for idx, pl in enumerate(self.shot_plays):
            side = pl["side"]
            seg, t_v_est = match_play_to_segment(
                pl, self.segments, calibrated=self.calibrated_shot_align
            )
            if seg is None or t_v_est is None or side not in ("home", "away"):
                row_skip: dict[str, Any] = {
                    **pl,
                    "game_id": self.game_id,
                    "covered": False,
                    "skip_reason": "no_covering_segment",
                }
                if self.shot_release_guard:
                    row_skip["pbp_err_ft"] = None
                self._rows[idx] = row_skip
            else:
                self.by_segment.setdefault(int(seg["segment"]), []).append((idx, pl, seg, float(t_v_est)))

        self.n_covered = 0
        self.n_with_pass = 0
        self.n_one_timer = 0
        self.n_quick_release = 0
        self.n_royal_road = 0
        self.used_pre_shot_head = False
        self._pending_shots: list[_PendingShotSlice] = []
        self._calibration_meta: dict[str, Any] | None = None
        self._deferred_models: list[EntityPuckTransformer] | None = None
        self._deferred_device: torch.device | None = None
        self._deferred_ctrl_heads: list[ControlTurnoverHead] | None = None
        self._deferred_pre_shot_heads: list[PreShotPassRefiner] | None = None

    def has_shots_in_segment(self, seg_id: int) -> bool:
        return int(seg_id) in self.by_segment

    def shot_times_for_segment(self, seg_id: int, solve_window: tuple[float, float]) -> np.ndarray:
        """Return sorted unique 10 Hz timestamps covering all shot windows in ``seg_id``."""
        items = self.by_segment.get(int(seg_id)) or []
        calibrated = bool(getattr(self, "calibrated_shot_align", False))
        ts_set: set[float] = set()
        for _idx, _pl, seg, t_v_est in items:
            w_lo, w_hi = _shot_window_bounds(seg, solve_window, t_v_est, calibrated=calibrated)
            if w_hi - w_lo < 1.0:
                continue
            n_steps = int(round((w_hi - w_lo) / STEP_S)) + 1
            for k in range(n_steps):
                ts_set.add(round(w_lo + k * STEP_S, 3))
        if not ts_set:
            return np.zeros((0,), dtype=np.float32)
        return np.asarray(sorted(ts_set), dtype=np.float32)

    def _finalize_one_shot(
        self,
        *,
        idx: int,
        seg_id: int,
        pl: dict[str, Any],
        pbp_xy_in: tuple[float, float] | None,
        t_v_est: float,
        t_v_cal: float | None,
        delta_pbp_s: float | None,
        calibrated: bool,
        win: dict[str, Any],
        video_times: np.ndarray,
        owner_probs: np.ndarray,
        release_probs: np.ndarray,
        rec_probs: np.ndarray,
        stick_off: np.ndarray,
        out_list: list[dict[str, Any]],
        models: list[EntityPuckTransformer],
        torch_device: torch.device,
        ctrl_heads: list[ControlTurnoverHead] | None,
        pre_shot_heads: list[PreShotPassRefiner] | None,
        traj3d_30hz: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None,
        ctrl_probs: np.ndarray | None = None,
        to_probs: np.ndarray | None = None,
        free_grid_probs: np.ndarray | None = None,
        prelocalized: tuple[int | None, int | None, int | None, str, int | None] | None = None,
        prior_team_shots: list[tuple[int, float, str | None, int]] | None = None,
        consumed_passes: list[tuple[int, str | None, float, tuple[float, float] | None]] | None = None,
    ) -> None:
        side = pl["side"]
        pbp_x = pl["pbp_x_ft"]
        pbp_y = pl["pbp_y_ft"]
        release_guard = bool(getattr(self, "shot_release_guard", False))
        single_credit = bool(getattr(self, "shot_assist_single_credit", False))
        blocked_guard = bool(getattr(self, "blocked_shot_pbp_guard", False))
        base_row: dict[str, Any] = {**pl, "game_id": self.game_id, "covered": False}

        shooter_team_int = 0 if side == "home" else 1
        loc_pbp_xy_in = None if (blocked_guard and pl.get("type") == "blocked-shot") else pbp_xy_in
        if prelocalized is not None:
            shooter_k, i_recv, i_shot, match_method, recv_k = prelocalized
        elif calibrated:
            shooter_k, i_recv, i_shot, match_method, recv_k = _localize_shooter_and_shot_frame(
                shooter_pid=pl["shooter_id"],
                shooter_team_int=shooter_team_int,
                pbp_xy_in=loc_pbp_xy_in,
                t_v_est=t_v_est,
                video_times=video_times,
                owner_probs=owner_probs,
                release_probs=release_probs,
                player_xy=win["player_xy"],
                player_present=win["player_present"],
                player_team=win["player_team"],
                player_is_goalie=win["player_is_goalie"],
                track_meta=win["track_meta"],
                t_v_cal=t_v_cal,
                calibrated=True,
                return_recv_slot=True,
                shot_release_guard=release_guard,
            )
        else:
            shooter_k, i_recv, i_shot, match_method = _localize_shooter_and_shot_frame(
                shooter_pid=pl["shooter_id"],
                shooter_team_int=shooter_team_int,
                pbp_xy_in=loc_pbp_xy_in,
                t_v_est=t_v_est,
                video_times=video_times,
                owner_probs=owner_probs,
                release_probs=release_probs,
                player_xy=win["player_xy"],
                player_present=win["player_present"],
                player_team=win["player_team"],
                player_is_goalie=win["player_is_goalie"],
                track_meta=win["track_meta"],
                t_v_cal=t_v_cal,
                calibrated=False,
                shot_release_guard=release_guard,
            )
            recv_k = shooter_k

        if shooter_k is None or recv_k is None or i_recv is None or i_shot is None:
            base_row["skip_reason"] = match_method
            if release_guard:
                base_row["pbp_err_ft"] = None
            self._rows[idx] = base_row
            return
        if bool(win["non_broadcast"][i_shot]):
            base_row["skip_reason"] = "non_broadcast_at_shot"
            if release_guard:
                base_row["pbp_err_ft"] = None
            self._rows[idx] = base_row
            return

        self.n_covered += 1
        t_shot_v = float(video_times[i_shot])
        sh_x, sh_y = float(win["player_xy"][i_shot, shooter_k, 0]), float(win["player_xy"][i_shot, shooter_k, 1])
        sh_x_ft, sh_y_ft = rink_in_to_pbp_ft(sh_x, sh_y)
        pbp_err_ft = (
            round(math.hypot(sh_x_ft - float(pbp_x), sh_y_ft - float(pbp_y)), 2)
            if (pbp_x is not None and pbp_y is not None)
            else None
        )

        def _run_pass_query(
            win_use: dict[str, Any],
            i_q_use: int,
            slot_use: int,
            t_rec_use: int,
            i_shot_use: int,
        ) -> dict[str, Any]:
            if pre_shot_heads:
                extra_kw: dict[str, Any] = {}
                if ctrl_probs is not None:
                    extra_kw["ctrl_probs"] = ctrl_probs
                    extra_kw["to_probs"] = to_probs
                if free_grid_probs is not None:
                    extra_kw["free_grid_probs"] = free_grid_probs
                return query_pre_shot_ensemble(
                    models,
                    out_list,
                    win_use,
                    i_q_use,
                    slot_use,
                    torch_device,
                    pre_shot_heads,
                    owner_probs=owner_probs,
                    release_probs=release_probs,
                    receive_probs=rec_probs,
                    stick_off=stick_off,
                    ctrl_heads=ctrl_heads,
                    traj3d_30hz=traj3d_30hz,
                    t_rec_est=t_rec_use,
                    **extra_kw,
                )
            return query_pointer_ensemble(
                models, out_list, win_use, i_q_use, slot_use, torch_device, i_shot=i_shot_use
            )

        suppressed_reason: str | None = None
        if not single_credit:
            ptr = _run_pass_query(win, i_recv, recv_k, i_recv, i_shot)
            pass_prob = round(float(ptr["pass_prob"]), 4)
            has_pass = bool(ptr["has_pass"])
            pass_payload, i_recv_cand, _ = _extract_pass_payload(
                ptr,
                win=win,
                video_times=video_times,
                i_recv_default=i_recv,
                recv_k=recv_k,
                release_guard=release_guard,
            )
            if release_guard:
                if pass_payload is not None:
                    i_recv = i_recv_cand
            elif ptr.get("t_query_i") is not None and has_pass:
                i_recv = i_recv_cand
        else:
            # 1. Exclude shooter's own canonical ID & duplicate track slots BEFORE selecting passer
            shooter_pids: set[str] = set()
            if pl.get("shooter_id") is not None:
                shooter_pids.add(str(pl["shooter_id"]))
            for sk_i in (shooter_k, recv_k):
                tm_s = win["track_meta"][sk_i]
                if tm_s.get("is_identified") and tm_s.get("player_id") is not None:
                    shooter_pids.add(str(tm_s["player_id"]))
            shooter_slots = sorted({
                k for k in range(int(win["K_act"]))
                if k in (shooter_k, recv_k)
                or (
                    win["track_meta"][k].get("is_identified")
                    and win["track_meta"][k].get("player_id") is not None
                    and str(win["track_meta"][k]["player_id"]) in shooter_pids
                )
            })

            win_no_self = _mask_pass_query_window(
                win,
                recv_k=recv_k,
                shooter_team_int=shooter_team_int,
                excluded_pids=shooter_pids,
                seg_id=seg_id,
            )
            ptr = _run_pass_query(win_no_self, i_recv, recv_k, i_recv, i_shot)
            pass_prob = round(float(ptr["pass_prob"]), 4)
            pass_payload, i_recv_cand, was_self = _extract_pass_payload(
                ptr,
                win=win,
                video_times=video_times,
                i_recv_default=i_recv,
                recv_k=recv_k,
                release_guard=release_guard,
                excluded_pids=shooter_pids,
            )

            consumed_list = consumed_passes if consumed_passes is not None else []
            prior_list = prior_team_shots if prior_team_shots is not None else []
            t_prev_shot = max(
                (
                    ts for sg, ts, _sh, _eid in prior_list
                    if abs(int(sg) - int(seg_id)) <= 1
                    and (t_shot_v - _ASSIST_PRIOR_SHOT_LOOKBACK_S) <= float(ts) <= t_shot_v
                ),
                default=None,
            )
            ctrl_or_own = ctrl_probs if ctrl_probs is not None else owner_probs

            def _validate_candidate(
                payload: dict[str, Any] | None,
                i_rec_c: int,
                self_flag: bool,
                min_rel_floor: float | None = None,
            ) -> tuple[str | None, float | None]:
                if self_flag:
                    return "self_assist", None
                if payload is None:
                    return None, None
                tr_i = int(payload["tr_i"])
                t_rel_v = float(video_times[tr_i])
                if min_rel_floor is not None and t_rel_v < float(min_rel_floor) - 1e-6:
                    return "rebound_pre_prior_shot", None
                if _is_consumed_pass(
                    seg_id=seg_id,
                    passer_id=payload.get("passer_id"),
                    t_rel_v=t_rel_v,
                    origin_xy_in=(payload["px_in"], payload["py_in"]),
                    consumed=consumed_list,
                ):
                    return "duplicate_consumed_pass", None
                if t_prev_shot is not None and t_rel_v <= float(t_prev_shot) - _ASSIST_PRIOR_SHOT_REL_TOL_S + 1e-6:
                    return "rebound_pre_prior_shot", None
                is_intv, t_opp_end = _find_intervening_opponent_control(
                    win=win,
                    probs=ctrl_or_own,
                    i_rel=tr_i,
                    i_recv=i_rec_c,
                    i_shot=i_shot,
                    shooter_team_int=shooter_team_int,
                    shooter_slots=shooter_slots,
                )
                if is_intv:
                    return "intervening_opponent_control", t_opp_end
                return None, None

            violation, t_opp_end = _validate_candidate(pass_payload, i_recv_cand, was_self)
            if violation is not None:
                # Re-evaluate strictly over unconsumed, non-self, post-cutoff candidates
                min_rel_t: float | None = (
                    (float(t_prev_shot) - _ASSIST_PRIOR_SHOT_REL_TOL_S + 1e-3)
                    if t_prev_shot is not None
                    else None
                )
                if t_opp_end is not None:
                    opp_floor = float(t_opp_end) - 0.10
                    min_rel_t = max(min_rel_t, opp_floor) if min_rel_t is not None else opp_floor

                i_cutoff = (
                    int(np.searchsorted(video_times, float(min_rel_t), side="left"))
                    if min_rel_t is not None
                    else int(i_recv)
                )
                i_cutoff = max(0, min(i_cutoff, i_shot))
                i_recv_post, recv_k_post = _post_cutoff_onset(
                    win=win,
                    owner_probs=owner_probs,
                    rec_probs=rec_probs,
                    shooter_slots=shooter_slots,
                    i_cutoff=i_cutoff,
                    i_shot=i_shot,
                    default_k=shooter_k,
                )
                q_slot_post = shooter_k if pre_shot_heads else recv_k_post
                q_frame_post = i_shot if pre_shot_heads else i_recv_post
                win_masked = _mask_pass_query_window(
                    win,
                    recv_k=q_slot_post,
                    shooter_team_int=shooter_team_int,
                    excluded_pids=shooter_pids,
                    min_release_t=min_rel_t,
                    consumed_releases=consumed_list,
                    seg_id=seg_id,
                )
                ptr2 = _run_pass_query(win_masked, q_frame_post, q_slot_post, i_recv_post, i_shot)
                pass_payload2, i_recv_cand2, was_self2 = _extract_pass_payload(
                    ptr2,
                    win=win,
                    video_times=video_times,
                    i_recv_default=i_recv_post,
                    recv_k=q_slot_post,
                    release_guard=release_guard,
                    excluded_pids=shooter_pids,
                )
                violation2, _ = _validate_candidate(
                    pass_payload2, i_recv_cand2, was_self2, min_rel_floor=min_rel_t
                )
                if pass_payload2 is not None and violation2 is None:
                    ptr = ptr2
                    pass_prob = round(float(ptr2["pass_prob"]), 4)
                    pass_payload = pass_payload2
                    i_recv_cand = i_recv_cand2
                    recv_k = q_slot_post
                    suppressed_reason = None
                else:
                    pass_payload = None
                    suppressed_reason = violation

            if pass_payload is not None:
                i_recv = i_recv_cand
                if consumed_passes is not None:
                    consumed_passes.append((
                        int(seg_id),
                        pass_payload.get("passer_id"),
                        round(float(video_times[int(pass_payload["tr_i"])]), 2),
                        (float(pass_payload["px_in"]), float(pass_payload["py_in"])),
                    ))
            if prior_team_shots is not None:
                prior_team_shots.append((
                    int(seg_id),
                    t_shot_v,
                    str(pl["shooter_id"]) if pl.get("shooter_id") is not None else None,
                    int(pl.get("event_id") or 0),
                ))

        t_recv_v = float(video_times[i_recv])
        hold_time_s = round(max(0.1, (i_shot - i_recv + 1) * STEP_S), 2)

        net_x = _attacked_net_x(
            shooter_side=side,
            period=pl["period"],
            game=self.game,
            t_i=i_shot,
            player_xy=win["player_xy"],
            player_present=win["player_present"],
            player_team=win["player_team"],
            player_is_goalie=win["player_is_goalie"],
            K_act=win["K_act"],
            pbp_x_ft=float(pbp_x) if pbp_x is not None else None,
        )
        crease_interp = bool(getattr(self, "goalie_crease_interp", False))
        is_empty_net = defending_goalie_pulled(pl.get("situation_code"), side) if crease_interp else False
        def_ctx = defensive_context(
            t_i=i_shot,
            shooter_xy=(sh_x, sh_y),
            shooter_team=shooter_team_int,
            attacked_net_x=net_x,
            player_xy=win["player_xy"],
            player_present=win["player_present"],
            player_team=win["player_team"],
            player_is_goalie=win["player_is_goalie"],
            K_act=win["K_act"],
            non_broadcast=win.get("non_broadcast"),
            empty_net=is_empty_net,
            crease_interp=crease_interp,
        )

        pass_fields = _empty_pass_fields(
            pass_prob,
            release_guard=release_guard,
            crease_interp=crease_interp,
            suppressed_reason=suppressed_reason,
            emit_suppressed_reason=single_credit,
        )

        if pass_payload is not None:
            pk = pass_payload["pk"]
            tr_i = pass_payload["tr_i"]
            pm = win["track_meta"][pk]
            px_in = pass_payload["px_in"]
            py_in = pass_payload["py_in"]
            sx_in = float(np.clip(px_in + float(np.clip(stick_off[tr_i, pk, 0], -60.0, 60.0)), 0.0, RINK_L))
            sy_in = float(np.clip(py_in + float(np.clip(stick_off[tr_i, pk, 1], -60.0, 60.0)), 0.0, RINK_W))
            px_ft, py_ft = rink_in_to_pbp_ft(px_in, py_in)

            rec_y = pass_payload["rec_y"]
            pdist_in = pass_payload["pdist_in"]
            dy_in = pass_payload["dy_in"]
            in_oz = pass_payload["in_oz"]
            crosses_rr = bool(in_oz and ((py_in - CENTER_Y_IN) * (rec_y - CENTER_Y_IN) < 0))
            is_cross = bool(crosses_rr or dy_in >= 180.0)
            flight_s = pass_payload["flight_s"]
            is_ot = bool(hold_time_s <= 0.6 + 1e-6)
            tier = _release_speed_tier(hold_time_s, True)
            is_ot_strict = bool(tier == "one_timer")
            is_qr = bool(tier == "quick_release")

            self.n_with_pass += 1
            if is_ot:
                self.n_one_timer += 1
            if is_qr:
                self.n_quick_release = int(getattr(self, "n_quick_release", 0)) + 1
            if crosses_rr:
                self.n_royal_road += 1

            p_pid = pm["player_id"] if pm["is_identified"] else None
            pass_fields = {
                "has_pre_shot_pass": True,
                "pass_prob": pass_prob,
                "pointer_peak_prob": round(float(ptr.get("pointer_peak_prob", 0.0)), 4),
                "passer_id": p_pid,
                "passer_name": pm.get("name") or (self.name_map.get(p_pid) if p_pid else None),
                "passer_is_identified": bool(pm["is_identified"]),
                "pass_origin_xy_in": [round(px_in, 1), round(py_in, 1)],
                "pass_origin_xy_ft": [round(px_ft, 1), round(py_ft, 1)],
                "pass_origin_stick_xy_in": [round(sx_in, 1), round(sy_in, 1)],
                "pass_dist_ft": round(pdist_in / 12.0, 2),
                "lateral_dy_ft": round(dy_in / 12.0, 2),
                "crosses_royal_road": crosses_rr,
                "is_cross_ice": is_cross,
                "t_release_video": round(float(video_times[tr_i]), 2),
                "flight_s": flight_s,
                "is_one_timer": is_ot,
            }
            if release_guard:
                pass_fields["is_one_timer_strict"] = is_ot_strict
                pass_fields["is_quick_release"] = is_qr
                pass_fields["release_speed_tier"] = tier
            if single_credit:
                pass_fields["pass_suppressed_reason"] = None
            if crease_interp:
                opp_team = 1 - int(shooter_team_int)
                gp_xy, _, _ = _resolve_crease_goalie_xy(
                    t_i=tr_i,
                    opp_team=opp_team,
                    attacked_net_x=net_x,
                    player_xy=win["player_xy"],
                    player_present=win["player_present"],
                    player_team=win["player_team"],
                    player_is_goalie=win["player_is_goalie"],
                    K_act=win["K_act"],
                    non_broadcast=win.get("non_broadcast"),
                    empty_net=is_empty_net,
                )
                g_lat_pass_ft = None
                g_slide_ft = None
                if gp_xy is not None:
                    # Perpendicular distance from goalie at pass release to passer-to-net sightline
                    p_dx = net_x - px_in
                    p_dy = CENTER_Y_IN - py_in
                    p_len = math.hypot(p_dx, p_dy)
                    if p_len > 12.0:
                        lat_p_in = abs((gp_xy[0] - px_in) * (-p_dy / p_len) + (gp_xy[1] - py_in) * (p_dx / p_len))
                        g_lat_pass_ft = round(lat_p_in / 12.0, 2)
                    gs_xy, _, _ = _resolve_crease_goalie_xy(
                        t_i=i_shot,
                        opp_team=opp_team,
                        attacked_net_x=net_x,
                        player_xy=win["player_xy"],
                        player_present=win["player_present"],
                        player_team=win["player_team"],
                        player_is_goalie=win["player_is_goalie"],
                        K_act=win["K_act"],
                        non_broadcast=win.get("non_broadcast"),
                        empty_net=is_empty_net,
                    )
                    if gs_xy is not None:
                        g_slide_ft = round(math.hypot(gs_xy[0] - gp_xy[0], gs_xy[1] - gp_xy[1]) / 12.0, 2)
                pass_fields["release_speed_tier"] = tier
                pass_fields["goalie_lateral_at_pass_ft"] = g_lat_pass_ft
                pass_fields["goalie_slide_ft"] = g_slide_ft

        pre_lo = max(0, i_shot - 20)
        pre_states = win["raw_puck_state"][pre_lo : i_shot + 1]
        puck_silent_frac = float((pre_states == 0).mean()) if len(pre_states) else 1.0

        row_extra: dict[str, Any] = {}
        if calibrated and t_v_cal is not None and delta_pbp_s is not None:
            row_extra["t_v_cal"] = round(float(t_v_cal), 2)
            row_extra["delta_pbp_s"] = round(float(delta_pbp_s), 2)
        if crease_interp:
            row_extra["hold_time_fallback"] = bool(i_recv >= i_shot)
        if release_guard:
            row_extra["pbp_err_ft"] = pbp_err_ft

        base_row.update({
            "covered": True,
            "segment": int(seg_id),
            "shooter_match_method": match_method,
            "t_v_est": round(float(t_v_est), 2),
            **row_extra,
            "t_receive_video": round(t_recv_v, 2),
            "t_shot_video": round(t_shot_v, 2),
            "hold_time_s": hold_time_s,
            "shot_xy_track_in": [round(sh_x, 1), round(sh_y, 1)],
            "shot_xy_track_ft": [round(sh_x_ft, 1), round(sh_y_ft, 1)],
            "shooter_owner_prob": round(float(owner_probs[i_shot, shooter_k + 1]), 3),
            "shooter_release_prob": round(float(release_probs[i_shot, shooter_k]), 3),
            "puck_silent_frac_pre2s": round(puck_silent_frac, 3),
            **pass_fields,
            **def_ctx,
        })
        self._rows[idx] = base_row

    def score_segment(
        self,
        seg_id: int,
        *,
        tdoc: dict[str, Any],
        pdoc: dict[str, Any],
        cand_ts: list[float],
        cand_lists: list[list[tuple[float, float, float]]],
        maps: ClipMaps | None,
        models: list[EntityPuckTransformer],
        torch_device: torch.device,
        validity: CameraValidity | None = None,
        puck_sampler: _Sampler | None = None,
        puck_obs_ts: list[float] | None = None,
        vis_store: Any | None = None,
        ctrl_heads: list[ControlTurnoverHead] | None = None,
        pre_shot_heads: list[PreShotPassRefiner] | None = None,
        traj3d_30hz: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None = None,
    ) -> None:
        if pre_shot_heads:
            self.used_pre_shot_head = True
        items = self.by_segment.get(int(seg_id))
        if not items:
            return
        if validity is None:
            validity = CameraValidity(tdoc)
        if puck_sampler is None or puck_obs_ts is None:
            puck_sampler, puck_obs_ts = build_puck_sampler(pdoc)

        calibrated = bool(getattr(self, "calibrated_shot_align", False))
        release_guard = bool(getattr(self, "shot_release_guard", False))
        single_credit = bool(getattr(self, "shot_assist_single_credit", False))
        defer_finalize = calibrated or single_credit
        if defer_finalize:
            self._deferred_models = models
            self._deferred_device = torch_device
            self._deferred_ctrl_heads = ctrl_heads
            self._deferred_pre_shot_heads = pre_shot_heads

        win_sec = pdoc.get("window_sec") or tdoc.get("solve_window_sec")
        if win_sec and len(win_sec) == 2:
            solve_window = (float(win_sec[0]), float(win_sec[1]))
        else:
            ts_all = [
                float(f["video_time_sec"])
                for tr in (tdoc.get("tracks") or [])
                for f in (tr.get("frames") or [])
                if f.get("video_time_sec") is not None
            ]
            solve_window = (min(ts_all), max(ts_all)) if ts_all else (0.0, 0.0)

        t30_seg = (
            (traj3d_30hz if traj3d_30hz is not None else _traj3d_from_pdoc(pdoc))
            if (defer_finalize and pre_shot_heads)
            else None
        )

        for idx, pl, seg, t_v_est in items:
            pbp_x = pl["pbp_x_ft"]
            pbp_y = pl["pbp_y_ft"]
            pbp_xy_in = (
                pbp_ft_to_rink_in(float(pbp_x), float(pbp_y))
                if (pbp_x is not None and pbp_y is not None)
                else None
            )
            base_row: dict[str, Any] = {**pl, "game_id": self.game_id, "covered": False}

            w_lo, w_hi = _shot_window_bounds(seg, solve_window, t_v_est, calibrated=calibrated)
            if w_hi - w_lo < 1.0:
                base_row["skip_reason"] = "window_too_short"
                if release_guard:
                    base_row["pbp_err_ft"] = None
                self._rows[idx] = base_row
                continue

            n_steps = int(round((w_hi - w_lo) / STEP_S)) + 1
            video_times = np.round(w_lo + np.arange(n_steps, dtype=np.float64) * STEP_S, 3).astype(np.float32)

            win = extract_window_features(
                tdoc=tdoc,
                pdoc=pdoc,
                cand_ts=cand_ts,
                cand_lists=cand_lists,
                maps=maps,
                video_times=video_times,
                shoots_map=self.shoots_map,
                validity=validity,
                puck_sampler=puck_sampler,
                puck_obs_ts=puck_obs_ts,
                segment_id=int(seg_id),
            )
            if win is None or win["non_broadcast"].all():
                base_row["skip_reason"] = "no_valid_tracks"
                if release_guard:
                    base_row["pbp_err_ft"] = None
                self._rows[idx] = base_row
                continue

            ge = (
                build_grid_evidence_u8(
                    video_times=video_times,
                    maps=maps,
                    cand_ts=cand_ts,
                    cand_lists=cand_lists,
                    non_broadcast=win["non_broadcast"],
                )
                if any(m.cfg.spacetime_grid for m in models)
                else None
            )
            owner_probs, release_probs, rec_probs, stick_off, _free_xy, out_list = infer_window_ensemble(
                models, win, torch_device, vis_store=vis_store, grid_evidence=ge
            )

            if not defer_finalize:
                t30_use = (
                    (traj3d_30hz if traj3d_30hz is not None else _traj3d_from_pdoc(pdoc))
                    if pre_shot_heads
                    else None
                )
                self._finalize_one_shot(
                    idx=idx,
                    seg_id=int(seg_id),
                    pl=pl,
                    pbp_xy_in=pbp_xy_in,
                    t_v_est=t_v_est,
                    t_v_cal=None,
                    delta_pbp_s=None,
                    calibrated=False,
                    win=win,
                    video_times=video_times,
                    owner_probs=owner_probs,
                    release_probs=release_probs,
                    rec_probs=rec_probs,
                    stick_off=stick_off,
                    out_list=out_list,
                    models=models,
                    torch_device=torch_device,
                    ctrl_heads=ctrl_heads,
                    pre_shot_heads=pre_shot_heads,
                    traj3d_30hz=t30_use,
                )
                continue

            # Deferred path: precompute compact CPU slices for calibration and/or
            # order-invariant chronological shot-assist attribution in finalize().
            anchor_dt = None
            if calibrated:
                blocked_guard = bool(getattr(self, "blocked_shot_pbp_guard", False))
                anchor_pbp_xy = None if (blocked_guard and pl.get("type") == "blocked-shot") else pbp_xy_in
                anchor_dt = _extract_calibration_anchor(
                    shooter_pid=pl["shooter_id"],
                    pbp_xy_in=anchor_pbp_xy,
                    t_v_est=t_v_est,
                    video_times=video_times,
                    owner_probs=owner_probs,
                    release_probs=release_probs,
                    player_xy=win["player_xy"],
                    player_present=win["player_present"],
                    track_meta=win["track_meta"],
                    shot_release_guard=release_guard,
                )
            ctrl_p = to_p = None
            fg_f16 = None
            if pre_shot_heads or single_credit:
                if ctrl_heads:
                    ct_out = infer_ctrl_heads_window(ctrl_heads, out_list, win, torch_device)
                    if ct_out is not None:
                        ctrl_p, to_p = ct_out
            if pre_shot_heads:
                fg_p = ensemble_free_grid_probs(out_list)
                if fg_p is not None:
                    fg_f16 = fg_p.astype(np.float16)

            self._pending_shots.append(
                _PendingShotSlice(
                    idx=idx,
                    seg_id=int(seg_id),
                    pl=pl,
                    pbp_xy_in=pbp_xy_in,
                    t_v_est=float(t_v_est),
                    win=_slim_win(win),
                    video_times=video_times,
                    owner_probs=owner_probs,
                    release_probs=release_probs,
                    rec_probs=rec_probs,
                    stick_off=stick_off,
                    out_slim=_pack_slim_out_list(out_list),
                    ctrl_probs=ctrl_p,
                    to_probs=to_p,
                    free_grid_probs_f16=fg_f16,
                    traj3d_30hz=_slice_traj3d(t30_seg, w_lo - 1.0, w_hi + 1.0) if t30_seg is not None else None,
                    anchor_dt=anchor_dt,
                )
            )

    def finalize(
        self,
        *,
        visual: bool = True,
        model_sha: str | None = None,
        pre_shot_head: bool | None = None,
        pre_shot_head_sha: str | None = None,
    ) -> dict[str, Any]:
        calibrated = bool(getattr(self, "calibrated_shot_align", False))
        release_guard = bool(getattr(self, "shot_release_guard", False))
        single_credit = bool(getattr(self, "shot_assist_single_credit", False))
        blocked_guard = bool(getattr(self, "blocked_shot_pbp_guard", False))
        pending = getattr(self, "_pending_shots", None) or []
        if (calibrated or single_credit) and pending:
            delta_game = 0.0
            per_deltas: dict[int, float] = {}
            if calibrated:
                anchors_by_period: dict[int, list[float]] = defaultdict(list)
                for item in pending:
                    if item.anchor_dt is not None and item.pl.get("period") is not None:
                        anchors_by_period[int(item.pl["period"])].append(float(item.anchor_dt))
                delta_game, per_deltas, cal_meta = _calibrate_game_shot_offsets(anchors_by_period)
                self._calibration_meta = cal_meta

            models = self._deferred_models or []
            torch_device = self._deferred_device or torch.device("cpu")
            ctrl_heads = self._deferred_ctrl_heads
            pre_shot_heads = self._deferred_pre_shot_heads

            if single_credit:
                # Pass 1: localize every pending shot independently (blocked shots ignore
                # blocker-anchored PBP XY), then sort strictly by chronological order.
                localized_items: list[tuple[tuple[int, int, float, float, int], _PendingShotSlice, float | None, float | None, tuple[int, int, int, str, int]]] = []
                for item in pending:
                    per = item.pl.get("period")
                    d_pbp = (per_deltas.get(int(per), delta_game) if per is not None else delta_game) if calibrated else None
                    t_v_cal = (item.t_v_est + d_pbp) if (calibrated and d_pbp is not None) else None
                    side = item.pl["side"]
                    shooter_team_int = 0 if side == "home" else 1
                    loc_pbp_xy = None if (blocked_guard and item.pl.get("type") == "blocked-shot") else item.pbp_xy_in
                    if calibrated:
                        shooter_k, i_recv, i_shot, match_method, recv_k = _localize_shooter_and_shot_frame(
                            shooter_pid=item.pl["shooter_id"],
                            shooter_team_int=shooter_team_int,
                            pbp_xy_in=loc_pbp_xy,
                            t_v_est=item.t_v_est,
                            video_times=item.video_times,
                            owner_probs=item.owner_probs,
                            release_probs=item.release_probs,
                            player_xy=item.win["player_xy"],
                            player_present=item.win["player_present"],
                            player_team=item.win["player_team"],
                            player_is_goalie=item.win["player_is_goalie"],
                            track_meta=item.win["track_meta"],
                            t_v_cal=t_v_cal,
                            calibrated=True,
                            return_recv_slot=True,
                            shot_release_guard=release_guard,
                        )
                    else:
                        shooter_k, i_recv, i_shot, match_method = _localize_shooter_and_shot_frame(
                            shooter_pid=item.pl["shooter_id"],
                            shooter_team_int=shooter_team_int,
                            pbp_xy_in=loc_pbp_xy,
                            t_v_est=item.t_v_est,
                            video_times=item.video_times,
                            owner_probs=item.owner_probs,
                            release_probs=item.release_probs,
                            player_xy=item.win["player_xy"],
                            player_present=item.win["player_present"],
                            player_team=item.win["player_team"],
                            player_is_goalie=item.win["player_is_goalie"],
                            track_meta=item.win["track_meta"],
                            t_v_cal=None,
                            calibrated=False,
                            shot_release_guard=release_guard,
                        )
                        recv_k = shooter_k

                    if shooter_k is None or recv_k is None or i_recv is None or i_shot is None:
                        skip_row: dict[str, Any] = {
                            **item.pl,
                            "game_id": self.game_id,
                            "covered": False,
                            "skip_reason": match_method,
                        }
                        if release_guard:
                            skip_row["pbp_err_ft"] = None
                        self._rows[item.idx] = skip_row
                        continue
                    if bool(item.win["non_broadcast"][i_shot]):
                        skip_row = {
                            **item.pl,
                            "game_id": self.game_id,
                            "covered": False,
                            "skip_reason": "non_broadcast_at_shot",
                        }
                        if release_guard:
                            skip_row["pbp_err_ft"] = None
                        self._rows[item.idx] = skip_row
                        continue
                    t_shot_v = float(item.video_times[i_shot])
                    ckey = _shot_chronological_key(item.seg_id, t_shot_v, item.pl)
                    localized_items.append((ckey, item, t_v_cal, d_pbp, (shooter_k, i_recv, i_shot, match_method, recv_k)))

                localized_items.sort(key=lambda x: x[0])
                prior_shots_by_team: dict[tuple[int, str], list[tuple[int, float, str | None, int]]] = defaultdict(list)
                consumed_by_team: dict[tuple[int, str], list[tuple[int, str | None, float, tuple[float, float] | None]]] = defaultdict(list)

                # Pass 2: chronological single-consumption attribution & masked second-pass recovery
                for _ckey, item, t_v_cal, d_pbp, preloc in localized_items:
                    tkey = (int(item.pl.get("period") or 0), str(item.pl.get("side") or ""))
                    out_list = _unpack_slim_out_list(item.out_slim, torch_device)
                    fg_p = (
                        item.free_grid_probs_f16.astype(np.float32)
                        if item.free_grid_probs_f16 is not None
                        else None
                    )
                    self._finalize_one_shot(
                        idx=item.idx,
                        seg_id=item.seg_id,
                        pl=item.pl,
                        pbp_xy_in=item.pbp_xy_in,
                        t_v_est=item.t_v_est,
                        t_v_cal=t_v_cal,
                        delta_pbp_s=d_pbp,
                        calibrated=calibrated,
                        win=item.win,
                        video_times=item.video_times,
                        owner_probs=item.owner_probs,
                        release_probs=item.release_probs,
                        rec_probs=item.rec_probs,
                        stick_off=item.stick_off,
                        out_list=out_list,
                        models=models,
                        torch_device=torch_device,
                        ctrl_heads=ctrl_heads,
                        pre_shot_heads=pre_shot_heads,
                        traj3d_30hz=item.traj3d_30hz,
                        ctrl_probs=item.ctrl_probs,
                        to_probs=item.to_probs,
                        free_grid_probs=fg_p,
                        prelocalized=preloc,
                        prior_team_shots=prior_shots_by_team[tkey],
                        consumed_passes=consumed_by_team[tkey],
                    )
            else:
                for item in pending:
                    per = item.pl.get("period")
                    d_pbp = per_deltas.get(int(per), delta_game) if per is not None else delta_game
                    t_v_cal = item.t_v_est + d_pbp
                    out_list = _unpack_slim_out_list(item.out_slim, torch_device)
                    fg_p = (
                        item.free_grid_probs_f16.astype(np.float32)
                        if item.free_grid_probs_f16 is not None
                        else None
                    )
                    self._finalize_one_shot(
                        idx=item.idx,
                        seg_id=item.seg_id,
                        pl=item.pl,
                        pbp_xy_in=item.pbp_xy_in,
                        t_v_est=item.t_v_est,
                        t_v_cal=t_v_cal,
                        delta_pbp_s=d_pbp,
                        calibrated=True,
                        win=item.win,
                        video_times=item.video_times,
                        owner_probs=item.owner_probs,
                        release_probs=item.release_probs,
                        rec_probs=item.rec_probs,
                        stick_off=item.stick_off,
                        out_list=out_list,
                        models=models,
                        torch_device=torch_device,
                        ctrl_heads=ctrl_heads,
                        pre_shot_heads=pre_shot_heads,
                        traj3d_30hz=item.traj3d_30hz,
                        ctrl_probs=item.ctrl_probs,
                        to_probs=item.to_probs,
                        free_grid_probs=fg_p,
                    )
            self._pending_shots.clear()
            self._deferred_models = None
            self._deferred_device = None
            self._deferred_ctrl_heads = None
            self._deferred_pre_shot_heads = None

        shot_rows: list[dict[str, Any]] = []
        for idx, row in enumerate(self._rows):
            if row is None:
                miss_row: dict[str, Any] = {
                    **self.shot_plays[idx],
                    "game_id": self.game_id,
                    "covered": False,
                    "skip_reason": "missing_segment_artifacts",
                }
                if release_guard:
                    miss_row["pbp_err_ft"] = None
                shot_rows.append(miss_row)
            else:
                shot_rows.append(row)
        use_pre_shot = self.used_pre_shot_head if pre_shot_head is None else bool(pre_shot_head)
        provenance: dict[str, Any] = {
            "model_version": production_version(visual=visual),
            "model_sha256": model_sha or production_model_sha256(visual=visual),
            "visual": bool(visual),
            "visual_backbone": VISUAL_BACKBONE_NAME if visual else None,
            "pre_shot_head": bool(use_pre_shot),
            "pre_shot_head_version": PRODUCTION_PRE_SHOT_VERSION if use_pre_shot else None,
            "pre_shot_head_sha256": (
                (pre_shot_head_sha or production_pre_shot_sha256()) if use_pre_shot else None
            ),
        }
        if calibrated:
            provenance["calibrated_shot_align"] = True
            provenance["shot_align_calibration"] = getattr(self, "_calibration_meta", None)
        if bool(getattr(self, "goalie_crease_interp", False)):
            provenance["goalie_crease_interp"] = True
        if release_guard:
            provenance["shot_release_guard"] = True
        if single_credit:
            provenance["shot_assist_single_credit"] = True
        if blocked_guard:
            provenance["blocked_shot_pbp_guard"] = True
        if getattr(self, "passer_shifts", None) is not None:
            checks = guard_passer_shifts(shot_rows, self.segments, self.passer_shifts)
            provenance["passer_shift_guard"] = checks
            if checks["suppressed"]:
                passes = [r for r in shot_rows if r.get("covered") and r.get("has_pre_shot_pass")]
                self.n_with_pass = len(passes)
                self.n_one_timer = sum(bool(r.get("is_one_timer")) for r in passes)
                self.n_quick_release = sum(bool(r.get("is_quick_release")) for r in passes)
                self.n_royal_road = sum(bool(r.get("crosses_royal_road")) for r in passes)
        summary: dict[str, Any] = {
            "n_shots_total": len(self.shot_plays),
            "n_shots_covered": self.n_covered,
            "coverage_rate": round(self.n_covered / max(1, len(self.shot_plays)), 4),
            "n_with_pass": self.n_with_pass,
            "pass_rate": round(self.n_with_pass / max(1, self.n_covered), 4),
            "n_one_timer": self.n_one_timer,
            "n_royal_road": self.n_royal_road,
        }
        if release_guard:
            summary["n_quick_release"] = int(getattr(self, "n_quick_release", 0))
        return {
            "contract": GAME_SHOTS_CONTRACT,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "game_id": self.game_id,
            "season_start": self.season_start,
            "provenance": provenance,
            "summary": summary,
            "shots": shot_rows,
        }


def build_game_shots(
    game_id: str,
    season_start: int,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
    *,
    game_dir: Path | None = None,
    device: str = "auto",
    visual: bool = True,
    video_path: str | Path | None = None,
    models: list[EntityPuckTransformer] | None = None,
    torch_device: torch.device | None = None,
    ctrl_heads: list[ControlTurnoverHead] | None = None,
    pre_shot_heads: list[PreShotPassRefiner] | None = None,
    pre_shot_head: bool = True,
    prefer_retracked: bool = True,
    calibrated_shot_align: bool | None = None,
    goalie_crease_interp: bool | None = None,
    shot_release_guard: bool | None = None,
    shot_assist_single_credit: bool | None = None,
    blocked_shot_pbp_guard: bool | None = None,
) -> dict[str, Any]:
    """Compute pre-shot pass and defensive/goalie features for every shot in one processed game."""
    session = GameShotsSession(
        game_id,
        season_start,
        base_directory,
        game_dir=game_dir,
        calibrated_shot_align=calibrated_shot_align,
        goalie_crease_interp=goalie_crease_interp,
        shot_release_guard=shot_release_guard,
        shot_assist_single_credit=shot_assist_single_credit,
        blocked_shot_pbp_guard=blocked_shot_pbp_guard,
    )
    if models is None or torch_device is None:
        models, torch_device = load_production_models(device, visual=visual)
    if pre_shot_head and visual:
        if pre_shot_heads is None:
            pre_shot_heads = load_production_pre_shot_heads(torch_device)
        if ctrl_heads is None:
            ctrl_heads = load_production_ctrl_heads(torch_device)
    elif not pre_shot_head:
        pre_shot_heads = None

    extractor = None
    cap = None
    cap_pos = [0]
    resolved_video: Path | None = None
    if visual:
        import cv2
        from deephockeyvision.puck.camera_interp import BatchCameraSource
        from deephockeyvision.puck_entity.visual import StreamingDinoV2Extractor, resolve_game_video

        resolved_video = resolve_game_video(session.game_id, session.gdir, explicit_video=video_path)
        if resolved_video is None:
            raise FileNotFoundError(
                f"Visual entity-puck mode requires the broadcast video for {session.game_id} "
                "(pass --video or --no-visual for kinematics-only fallback)"
            )
        extractor = StreamingDinoV2Extractor(torch_device)
        cap = cv2.VideoCapture(str(resolved_video))

    try:
        for seg_id in sorted(session.by_segment):
            entry = _load_segment(
                session.gdir, session.game_id, seg_id, session.goalie_ids, prefer_retracked=prefer_retracked
            )
            if entry is None:
                continue
            vis_store = None
            if visual and extractor is not None and resolved_video is not None:
                cam_src = BatchCameraSource.load(
                    session.gdir / "camera_smoothed", f"{session.game_id}_seg{seg_id:04d}"
                )
                shot_ts = session.shot_times_for_segment(seg_id, entry.solve_window)
                if cam_src is not None and len(shot_ts) > 0:
                    vis_store = extractor.extract_segment(
                        video_path=resolved_video,
                        tdoc=entry.tdoc,
                        cam_source=cam_src,
                        video_times=shot_ts,
                        validity=entry.validity,
                        cap=cap,
                        cap_pos=cap_pos,
                    )
            session.score_segment(
                seg_id,
                tdoc=entry.tdoc,
                pdoc=entry.pdoc,
                cand_ts=entry.cand_ts,
                cand_lists=entry.cand_lists,
                maps=entry.maps,
                models=models,
                torch_device=torch_device,
                validity=entry.validity,
                puck_sampler=entry.puck_sampler,
                puck_obs_ts=entry.puck_obs_ts,
                vis_store=vis_store,
                ctrl_heads=ctrl_heads,
                pre_shot_heads=pre_shot_heads,
            )
    finally:
        if cap is not None:
            cap.release()

    return session.finalize(visual=visual, pre_shot_head=bool(pre_shot_heads))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game-id", required=True)
    ap.add_argument("--season-start", type=int, default=None)
    ap.add_argument("--base-directory", default=str(t_config.DEFAULT_BASE_DIRECTORY))
    ap.add_argument("--video", type=Path, default=None, help="Explicit broadcast recording path")
    ap.add_argument("--visual", action=argparse.BooleanOptionalAction, default=True,
                    help="use the visual DINOv2-S + EntityPuck model (default; --no-visual uses kinematics-only fallback)")
    ap.add_argument("--pre-shot-head", action=argparse.BooleanOptionalAction, default=True,
                    help="use the detached causal PreShotPassRefiner head (production default; "
                         "--no-pre-shot-head rolls back to PassPointerHead)")
    ap.add_argument("--calibrated-shot-align", action=argparse.BooleanOptionalAction, default=None,
                    help="enable per-game/per-period PBP-to-video shot alignment calibration "
                         "(defaults to HOCKEYVISION_CALIBRATED_SHOT_ALIGN / DEFAULT_CALIBRATED_SHOT_ALIGN; "
                         "--no-calibrated-shot-align rolls back bit-identically)")
    ap.add_argument("--goalie-crease-interp", action=argparse.BooleanOptionalAction, default=None,
                    help="enable bounded crease-goalie interpolation/lookup, empty-net/non-broadcast guards, "
                         "hold_time_fallback, release_speed_tier, and pass-release goalie slide metrics "
                         "(defaults to HOCKEYVISION_GOALIE_CREASE_INTERP / DEFAULT_GOALIE_CREASE_INTERP; "
                         "--no-goalie-crease-interp rolls back bit-identically)")
    ap.add_argument("--shot-release-guard", action=argparse.BooleanOptionalAction, default=None,
                    help="enable tightened far-distance spatial weighting, pre-shot flight_s plausibility cap, "
                         "pbp_err_ft emission, and explicit is_quick_release / is_one_timer_strict flags "
                         "(defaults to HOCKEYVISION_SHOT_RELEASE_GUARD / DEFAULT_SHOT_RELEASE_GUARD; "
                         "--no-shot-release-guard rolls back bit-identically)")
    ap.add_argument("--shot-assist-single-credit", action=argparse.BooleanOptionalAction, default=None,
                    help="enable order-invariant single-consumption direct shot-assist credit, pre-selection "
                         "self-assist veto, and rebound/intervening-control suppression with masked post-shot "
                         "second-pass recovery (defaults to HOCKEYVISION_SHOT_ASSIST_SINGLE_CREDIT / "
                         "DEFAULT_SHOT_ASSIST_SINGLE_CREDIT; --no-shot-assist-single-credit rolls back bit-identically)")
    ap.add_argument("--blocked-shot-pbp-guard", action=argparse.BooleanOptionalAction, default=None,
                    help="experimental: omit blocker-anchored NHL PBP XY during localization & calibration "
                         "anchor extraction on blocked-shot events (defaults to HOCKEYVISION_BLOCKED_SHOT_PBP_GUARD / "
                         "DEFAULT_BLOCKED_SHOT_PBP_GUARD=False)")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--out", default=None, help="Default: identity/games/<game>/metrics/game_shots.json")
    args = ap.parse_args(argv)

    season = args.season_start or season_start_from_game_id(args.game_id)
    gdir = identity_game_dir(args.game_id, season, args.base_directory)
    payload = build_game_shots(
        args.game_id,
        season,
        args.base_directory,
        game_dir=gdir,
        device=args.device,
        visual=args.visual,
        video_path=args.video,
        pre_shot_head=args.pre_shot_head,
        calibrated_shot_align=args.calibrated_shot_align,
        goalie_crease_interp=args.goalie_crease_interp,
        shot_release_guard=args.shot_release_guard,
        shot_assist_single_credit=args.shot_assist_single_credit,
        blocked_shot_pbp_guard=args.blocked_shot_pbp_guard,
    )
    out_path = Path(args.out) if args.out else (gdir / "metrics" / "game_shots.json")
    write_json(out_path, payload)
    s = payload["summary"]
    prov = payload["provenance"]
    print(
        f"[game_shots] {args.game_id} ({prov['model_version']}): covered={s['n_shots_covered']}/{s['n_shots_total']} "
        f"({100*s['coverage_rate']:.1f}%) pass={s['n_with_pass']} ({100*s['pass_rate']:.1f}%) "
        f"OT={s['n_one_timer']} RR={s['n_royal_road']} -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
