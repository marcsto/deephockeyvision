"""Production-computable entity-sequence feature assembly.

Shared identically by full-game inference, goal-clip inference, and offline
training so runtime and training features cannot drift apart.
"""

from __future__ import annotations

import bisect
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from deephockeyvision.possession.heuristic import STEP_S
from deephockeyvision.possession.occupancy_who import ClipMaps, split_among_players
from deephockeyvision.possession.sampling import PUCK_STATES, _Sampler
from deephockeyvision.puck.occupancy_smoother import OccupancyConfig, estimate as occ_estimate
from deephockeyvision.tracking.camera_validity import CameraValidity

# Promoted 2026-12-13 (Tier A auto-promote, shared across production_game_run
# and production_goal_run): Stage 5 EntityPuck CPU/GPU/MPS acceleration
# (HOCKEYVISION_FAST_ENTITY_PUCK=0 rolls back bit-identically).
DEFAULT_FAST_ENTITY_PUCK = True
_FAST_ENTITY_PUCK_ENV = "HOCKEYVISION_FAST_ENTITY_PUCK"


def fast_entity_puck_enabled(explicit: bool | None = None) -> bool:
    """Resolve fast Stage 5 EntityPuck mode (explicit > env > default)."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_FAST_ENTITY_PUCK_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_FAST_ENTITY_PUCK)


def select_ep_amp(
    device: torch.device,
    *,
    fast: bool | None = None,
) -> tuple[str, torch.dtype] | None:
    """Select ``(device_type, dtype)`` for ``torch.amp.autocast`` in Stage 5 EntityPuck.

    - Legacy (``fast=False``): CUDA SM >= 8 -> ``bfloat16``, CUDA SM < 8 -> ``float16``, else ``None``.
    - Fast CUDA SM >= 8.0: ``("cuda", bfloat16)`` (bit-identical to legacy).
    - Fast CUDA SM 7.x: ``("cuda", float16)``.
    - Fast CUDA SM < 7.0 (Pascal GTX 1080 Ti): ``None`` (fp32 avoids 1/64 fp16 cliff).
    - Fast Apple Silicon ``mps``: ``("mps", float16)`` (avoids 100% fp32 execution on Mac).
    """
    use_fast = fast_entity_puck_enabled(fast)
    if device.type == "cuda":
        major, _minor = torch.cuda.get_device_capability(device)
        if major >= 8:
            return ("cuda", torch.bfloat16)
        if use_fast and major < 7:
            return None
        return ("cuda", torch.float16)
    if use_fast and device.type == "mps":
        return ("mps", torch.float16)
    return None


def _clip_scalar(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _fast_split_shares(
    post: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    players_xy: np.ndarray,
    reach_in: float,
) -> tuple[np.ndarray, float]:
    """Exact-parity fast equivalent of ``split_among_players`` returning ``(shares, free)``.

    Restricts distance evaluation to cells that both carry non-zero posterior mass
    and fall inside the bounding box of ``players_xy`` expanded by ``reach_in``,
    and skips the unused centroid and free-peak computations.
    """
    n = int(len(players_xy))
    post64 = np.asarray(post, dtype=np.float64)
    total = float(post64.sum())
    if n == 0 or total == 0.0:
        return np.zeros(n, dtype=np.float64), total

    px = players_xy[:, 0]
    py = players_xy[:, 1]
    x_lo = float(px.min()) - reach_in
    x_hi = float(px.max()) + reach_in
    y_lo = float(py.min()) - reach_in
    y_hi = float(py.max()) + reach_in

    # grid_x varies along axis 1 and grid_y along axis 0 on the regular rink grid.
    gx_1d = grid_x[0]
    gy_1d = grid_y[:, 0]
    c0 = int(np.searchsorted(gx_1d, x_lo, side="left"))
    c1 = int(np.searchsorted(gx_1d, x_hi, side="right"))
    r0 = int(np.searchsorted(gy_1d, y_lo, side="left"))
    r1 = int(np.searchsorted(gy_1d, y_hi, side="right"))
    if r0 >= r1 or c0 >= c1:
        return np.zeros(n, dtype=np.float64), total

    sub_p = post64[r0:r1, c0:c1]
    nz = sub_p > 0.0
    if not nz.any():
        return np.zeros(n, dtype=np.float64), total

    rr, cc = np.nonzero(nz)
    pw = sub_p[rr, cc]
    gx = grid_x[r0 + rr, c0 + cc]
    gy = grid_y[r0 + rr, c0 + cc]
    dx = gx[:, None] - px[None, :]
    dy = gy[:, None] - py[None, :]
    d2 = dx * dx + dy * dy
    nearest = d2.argmin(axis=-1)
    min_d2 = d2[np.arange(len(pw)), nearest]
    in_reach = min_d2 <= (reach_in * reach_in)
    if not in_reach.any():
        return np.zeros(n, dtype=np.float64), total
    shares = np.bincount(nearest[in_reach], weights=pw[in_reach], minlength=n)
    free = float(total - float(shares.sum()))
    if free < 0.0:
        free = 0.0
    return shares, free

MAX_PLAYERS = 20
PLAYER_FEAT_DIM = 48
GLOBAL_FEAT_DIM = 24
RINK_L = 2400.0
RINK_W = 1020.0
CENTER_Y_IN = 510.0
BLUE_LINE_LEFT_IN = 900.0
BLUE_LINE_RIGHT_IN = 1500.0
GOAL_LINE_LEFT_IN = 132.0
GOAL_LINE_RIGHT_IN = 2268.0
GOAL_POST_HALF_IN = 36.0
OCC_EST_CFG = OccupancyConfig()


def rink_in_to_pbp_ft(x_in: float, y_in: float) -> tuple[float, float]:
    """Convert rink inches ``[0..2400] x [0..1020]`` to NHL PBP feet ``[-100..100] x [-42.5..42.5]``."""
    return ((x_in - 1200.0) / 12.0, (510.0 - y_in) / 12.0)


def pbp_ft_to_rink_in(x_ft: float, y_ft: float) -> tuple[float, float]:
    """Convert NHL PBP feet to rink inches."""
    return (1200.0 + 12.0 * x_ft, 510.0 - 12.0 * y_ft)


def load_raw_candidates_by_time(cand_path: Path) -> tuple[list[float], list[list[tuple[float, float, float]]]]:
    """Return sorted ``(times, list of [(x_in, y_in, score)] with score >= 0.02)``."""
    doc = json.loads(cand_path.read_text(encoding="utf-8"))
    ts: list[float] = []
    cands: list[list[tuple[float, float, float]]] = []
    for fr in doc.get("frames") or []:
        t = fr.get("t")
        if t is None:
            continue
        pts = []
        for c in fr.get("candidates") or []:
            sc = float(c.get("score") or 0.0)
            if sc >= 0.02 and c.get("x_in") is not None and c.get("y_in") is not None:
                pts.append((float(c["x_in"]), float(c["y_in"]), sc))
        pts.sort(key=lambda x: -x[2])
        ts.append(float(t))
        cands.append(pts)
    return ts, cands


def nearest_cands(
    ts: list[float],
    cands: list[list[tuple[float, float, float]]],
    t_v: float,
    tol: float = 0.06,
) -> list[tuple[float, float, float]]:
    if not ts:
        return []
    j = bisect.bisect_left(ts, t_v)
    best_i = None
    best_d = tol + 1e-6
    for idx in (j - 1, j):
        if 0 <= idx < len(ts):
            d = abs(ts[idx] - t_v)
            if d < best_d:
                best_d = d
                best_i = idx
    return cands[best_i] if best_i is not None else []


def build_puck_sampler(pdoc: dict[str, Any]) -> tuple[_Sampler, list[float]]:
    puck_rows = [
        (
            float(f["t"]),
            (
                float(f["x"]),
                float(f["y"]),
                float(f.get("vx") or 0.0),
                float(f.get("vy") or 0.0),
                float(f.get("sigma") or 15.0),
                1 if f.get("state") == "tracked" else 2,
            ),
        )
        for f in pdoc.get("frames") or []
        if f.get("state") in PUCK_STATES
    ]
    return _Sampler(puck_rows), [r[0] for r in puck_rows]


def extract_window_features(
    *,
    tdoc: dict[str, Any],
    pdoc: dict[str, Any],
    cand_ts: list[float],
    cand_lists: list[list[tuple[float, float, float]]],
    maps: ClipMaps | None,
    video_times: np.ndarray,
    shoots_map: dict[str, str | None],
    validity: CameraValidity | None = None,
    puck_sampler: _Sampler | None = None,
    puck_obs_ts: list[float] | None = None,
    segment_id: int | None = None,
    occ_cache: dict[float, tuple[Any, np.ndarray] | None] | None = None,
    fast: bool | None = None,
) -> dict[str, Any] | None:
    """Build all production-computable entity-sequence tensors on ``video_times``."""
    T = int(len(video_times))
    if T < 2:
        return None
    if validity is None:
        validity = CameraValidity(tdoc)

    t_v0, t_v1 = float(video_times[0]) - 0.1, float(video_times[-1]) + 0.1
    raw_tracks = []
    for tr in tdoc.get("tracks") or []:
        if tr.get("camera_persistence"):
            continue
        clf = (tr.get("clf") or {}).get("pred")
        if clf in ("ref", "not_on_ice"):
            continue
        ident = tr.get("identity") or {}
        tr_team = tr.get("team")
        side = (
            ident.get("team_side")
            or (clf if clf in ("home", "away") else None)
            or (tr_team if tr_team in ("home", "away") else None)
        )
        if side not in ("home", "away"):
            continue
        frs = [f for f in tr.get("frames") or [] if f.get("video_time_sec") is not None]
        in_win = sum(1 for f in frs if t_v0 <= float(f["video_time_sec"]) <= t_v1)
        if in_win == 0:
            continue
        raw_tracks.append((in_win, tr, side, ident))
    raw_tracks.sort(key=lambda x: -x[0])
    raw_tracks = raw_tracks[:MAX_PLAYERS]
    K_act = len(raw_tracks)
    if K_act == 0:
        return None

    track_meta: list[dict[str, Any]] = []
    track_samplers: list[_Sampler] = []
    for _cnt, tr, side, ident in raw_tracks:
        pid = ident.get("player_id")
        if pid is not None:
            pid_s = str(pid)
        elif segment_id is not None:
            pid_s = f"trk{segment_id}_{tr.get('track_id')}"
        else:
            pid_s = f"trk{tr.get('track_id')}"
        is_id = pid is not None
        is_g = bool(ident.get("is_goalie"))
        sc = shoots_map.get(pid_s) if is_id else None
        track_meta.append({
            "track_id": int(tr.get("track_id", -1)),
            "player_id": pid_s,
            "name": ident.get("name"),
            "sweater": ident.get("sweater"),
            "is_identified": is_id,
            "team": side,
            "is_goalie": is_g,
            "shoots": sc,
        })
        rows = [
            (
                float(f["video_time_sec"]),
                (
                    float(f["x_in"]),
                    float(f["y_in"]),
                    float(f.get("vx_in_s") or 0.0),
                    float(f.get("vy_in_s") or 0.0),
                    float(f.get("speed_in_s") or 0.0),
                    float(f.get("pos_std_in") or 12.0),
                    1.0 if f.get("interpolated") else 0.0,
                    1.0 if f.get("border") else 0.0,
                ),
            )
            for f in tr.get("frames") or []
            if f.get("video_time_sec") is not None
            and (t_v0 - 1.0) <= float(f["video_time_sec"]) <= (t_v1 + 1.0)
        ]
        track_samplers.append(_Sampler(rows))

    if puck_sampler is None or puck_obs_ts is None:
        puck_sampler, puck_obs_ts = build_puck_sampler(pdoc)

    use_fast = fast_entity_puck_enabled(fast)
    player_feat = np.zeros((T, MAX_PLAYERS, PLAYER_FEAT_DIM), dtype=np.float32)
    global_feat = np.zeros((T, GLOBAL_FEAT_DIM), dtype=np.float32)
    player_xy = np.zeros((T, MAX_PLAYERS, 2), dtype=np.float32)
    player_vel = np.zeros((T, MAX_PLAYERS, 5), dtype=np.float64) if use_fast else None
    player_present = np.zeros((T, MAX_PLAYERS), dtype=bool)
    player_team = np.full((MAX_PLAYERS,), -1, dtype=np.int8)
    player_is_goalie = np.zeros((MAX_PLAYERS,), dtype=bool)
    player_ids = [""] * MAX_PLAYERS
    track_ids = np.full((MAX_PLAYERS,), -1, dtype=np.int32)

    for k, m in enumerate(track_meta):
        player_team[k] = 0 if m["team"] == "home" else 1
        player_is_goalie[k] = m["is_goalie"]
        player_ids[k] = m["player_id"]
        track_ids[k] = m["track_id"]

    non_broadcast = np.zeros((T,), dtype=bool)
    raw_puck_state = np.zeros((T,), dtype=np.int8)
    raw_puck_xy = np.full((T, 2), np.nan, dtype=np.float32)
    occ_peak_xy = np.full((T, 2), np.nan, dtype=np.float32)

    sampled_p = [[None] * MAX_PLAYERS for _ in range(T)]
    for t_i in range(T):
        t_v = float(video_times[t_i])
        if validity.blocked_at_time(t_v):
            non_broadcast[t_i] = True
            raw_puck_state[t_i] = 3
            continue
        for k in range(K_act):
            val = track_samplers[k].at(t_v)
            if val is not None:
                sampled_p[t_i][k] = val
                player_present[t_i, k] = True
                player_xy[t_i, k, 0] = val[0]
                player_xy[t_i, k, 1] = val[1]

    last_puck_xy: tuple[float, float] | None = None

    for t_i in range(T):
        t_v = float(video_times[t_i])
        if non_broadcast[t_i]:
            global_feat[t_i, 3] = 1.0
            continue

        pk = puck_sampler.at(t_v)
        if pk is not None:
            px, py, pvx, pvy, psig, pstate = pk
            pspd = math.hypot(pvx, pvy)
            raw_puck_state[t_i] = pstate
            raw_puck_xy[t_i] = (px, py)
            last_puck_xy = (px, py)
            global_feat[t_i, 0 if pstate == 1 else 1] = 1.0
            global_feat[t_i, 4] = px / RINK_L
            global_feat[t_i, 5] = py / RINK_W
            global_feat[t_i, 6] = _clip_scalar(pvx / 600.0, -3.0, 3.0)
            global_feat[t_i, 7] = _clip_scalar(pvy / 600.0, -3.0, 3.0)
            global_feat[t_i, 8] = min(pspd, 1200.0) / 800.0
            global_feat[t_i, 9] = min(psig, 120.0) / 60.0
        else:
            px = py = pvx = pvy = 0.0
            pstate = 0
            global_feat[t_i, 2] = 1.0

        idx_p = bisect.bisect_left(puck_obs_ts, t_v)
        dt_last = min(3.0, t_v - puck_obs_ts[idx_p - 1]) if idx_p > 0 else 3.0
        dt_next = min(3.0, puck_obs_ts[idx_p] - t_v) if idx_p < len(puck_obs_ts) else 3.0
        if pk is not None:
            dt_last = 0.0
            dt_next = 0.0
        global_feat[t_i, 10] = dt_last / 3.0
        global_feat[t_i, 11] = dt_next / 3.0

        cands = nearest_cands(cand_ts, cand_lists, t_v)
        top1_score = cands[0][2] if cands else 0.0
        top1_xy = (cands[0][0], cands[0][1]) if cands else None
        n_ge05 = sum(1 for c in cands if c[2] >= 0.05)
        global_feat[t_i, 18] = top1_score
        if top1_xy is not None:
            global_feat[t_i, 19] = top1_xy[0] / RINK_L
            global_feat[t_i, 20] = top1_xy[1] / RINK_W
        global_feat[t_i, 21] = min(n_ge05, 10) / 5.0

        pres_ks = [k for k in range(K_act) if player_present[t_i, k]]
        global_feat[t_i, 22] = 1.0 if pres_ks else 0.0
        global_feat[t_i, 23] = len(pres_ks) / 12.0

        occ_shares = np.zeros(MAX_PLAYERS, dtype=np.float32)
        occ_top = 0.0
        occ_second = 0.0
        occ_free = 0.0
        occ_conf = 0.0
        occ_xy = None
        has_map = False
        if maps is not None:
            post = None
            est = None
            if use_fast and occ_cache is not None and t_v in occ_cache:
                cached_occ = occ_cache[t_v]
                if cached_occ is not None:
                    est, post = cached_occ
            else:
                post = maps.at(t_v, 0.06)
                if post is not None:
                    est = occ_estimate(post.astype(np.float64), maps.grid, OCC_EST_CFG)
                if use_fast and occ_cache is not None:
                    occ_cache[t_v] = (est, post) if (post is not None and est is not None) else None
            if post is not None and est is not None:
                has_map = True
                occ_xy = (est.x_in, est.y_in)
                occ_conf = est.confidence
                occ_peak_xy[t_i] = occ_xy
                if pres_ks:
                    pxys = np.array([[player_xy[t_i, k, 0], player_xy[t_i, k, 1]] for k in pres_ks], dtype=np.float64)
                    if use_fast:
                        sh_arr, occ_free = _fast_split_shares(post, maps.grid_x, maps.grid_y, pxys, 84.0)
                    else:
                        sp = split_among_players(post, maps.grid_x, maps.grid_y, pxys, 84.0)
                        sh_arr = sp.shares
                        occ_free = float(sp.free)
                    for idx_k, k in enumerate(pres_ks):
                        occ_shares[k] = float(sh_arr[idx_k])
                    ranked = sorted((float(s) for s in sh_arr), reverse=True)
                    occ_top = ranked[0] if ranked else 0.0
                    occ_second = ranked[1] if len(ranked) > 1 else 0.0
                else:
                    occ_free = 1.0
                global_feat[t_i, 12] = 1.0
                global_feat[t_i, 13] = occ_free
                global_feat[t_i, 14] = occ_top
                global_feat[t_i, 15] = occ_xy[0] / RINK_L
                global_feat[t_i, 16] = occ_xy[1] / RINK_W
                global_feat[t_i, 17] = occ_conf

        nearest_pk_k = None
        if pk is not None and pres_ks:
            nearest_pk_k = min(pres_ks, key=lambda k: math.hypot(player_xy[t_i, k, 0] - px, player_xy[t_i, k, 1] - py))

        for k in pres_ks:
            x, y, vx, vy, spd, pstd, interp, border = sampled_p[t_i][k]
            if player_vel is not None:
                player_vel[t_i, k, 0] = x
                player_vel[t_i, k, 1] = y
                player_vel[t_i, k, 2] = vx
                player_vel[t_i, k, 3] = vy
                player_vel[t_i, k, 4] = spd
            m = track_meta[k]

            pv = sampled_p[t_i - 1][k] if t_i > 0 else None
            nv = sampled_p[t_i + 1][k] if t_i + 1 < T else None
            if pv is not None and nv is not None:
                ax = (nv[2] - pv[2]) / (2.0 * STEP_S)
                ay = (nv[3] - pv[3]) / (2.0 * STEP_S)
            elif nv is not None:
                ax = (nv[2] - vx) / STEP_S
                ay = (nv[3] - vy) / STEP_S
            elif pv is not None:
                ax = (vx - pv[2]) / STEP_S
                ay = (vy - pv[3]) / STEP_S
            else:
                ax = ay = 0.0

            d_boards = min(y, RINK_W - y) / 510.0
            d_goal = min(
                math.hypot(x - GOAL_LINE_LEFT_IN, y - CENTER_Y_IN),
                math.hypot(x - GOAL_LINE_RIGHT_IN, y - CENTER_Y_IN),
            ) / 1200.0

            f = player_feat[t_i, k]
            f[0] = 1.0
            f[1] = interp
            f[2] = border
            f[3] = min(pstd, 60.0) / 60.0
            f[4] = x / RINK_L
            f[5] = y / RINK_W
            f[6] = (y - CENTER_Y_IN) / CENTER_Y_IN
            f[7] = _clip_scalar(vx / 300.0, -2.5, 2.5)
            f[8] = _clip_scalar(vy / 300.0, -2.5, 2.5)
            f[9] = min(spd, 450.0) / 350.0
            f[10] = _clip_scalar(ax / 400.0, -3.0, 3.0)
            f[11] = _clip_scalar(ay / 400.0, -3.0, 3.0)
            f[12] = d_boards
            f[13] = d_goal
            f[14] = 1.0 if m["team"] == "home" else 0.0
            f[15] = 1.0 if m["team"] == "away" else 0.0
            f[16] = 1.0 if m["is_goalie"] else 0.0
            f[17] = 1.0 if m["is_identified"] else 0.0
            f[18] = 1.0 if m["shoots"] == "L" else 0.0
            f[19] = 1.0 if m["shoots"] == "R" else 0.0
            if pk is not None:
                d_pk = math.hypot(px - x, py - y)
                f[20] = 1.0
                f[21] = 1.0 if pstate == 1 else 0.0
                f[22] = 1.0 if pstate == 2 else 0.0
                f[23] = _clip_scalar((px - x) / 300.0, -2.0, 2.0)
                f[24] = _clip_scalar((py - y) / 300.0, -2.0, 2.0)
                f[25] = min(d_pk, 600.0) / 600.0
                f[26] = 1.0 if d_pk <= 84.0 else 0.0
                f[27] = 1.0 if k == nearest_pk_k else 0.0
                f[28] = min(math.hypot(pvx - vx, pvy - vy), 800.0) / 800.0
            else:
                f[25] = 1.0
                f[28] = 0.0
            max_sc_84 = 0.0
            max_sc_48 = 0.0
            min_d_05 = 120.0
            cnt_03 = 0
            for cx, cy, csc in cands:
                dc = math.hypot(cx - x, cy - y)
                if dc <= 84.0:
                    if csc > max_sc_84:
                        max_sc_84 = csc
                    if csc >= 0.03:
                        cnt_03 += 1
                    if dc <= 48.0 and csc > max_sc_48:
                        max_sc_48 = csc
                if csc >= 0.05 and dc < min_d_05:
                    min_d_05 = dc
            f[29] = max_sc_84
            f[30] = max_sc_48
            f[31] = min_d_05 / 120.0
            f[32] = min(cnt_03, 5) / 5.0
            f[33] = top1_score
            f[34] = min(math.hypot(top1_xy[0] - x, top1_xy[1] - y), 600.0) / 600.0 if top1_xy else 1.0
            if has_map and occ_xy is not None:
                sh = occ_shares[k]
                f[35] = 1.0
                f[36] = sh
                f[37] = 1.0 if (sh > 0.0 and sh >= occ_top - 1e-6) else 0.0
                other_best = occ_second if (sh >= occ_top - 1e-6) else occ_top
                f[38] = sh - other_best
                f[39] = min(math.hypot(occ_xy[0] - x, occ_xy[1] - y), 600.0) / 600.0
                f[40] = occ_conf
            else:
                f[39] = 1.0
            d_opp = 600.0
            d_mate = 600.0
            n_opp_96 = 0
            for j in pres_ks:
                if j == k:
                    continue
                dj = math.hypot(player_xy[t_i, j, 0] - x, player_xy[t_i, j, 1] - y)
                if player_team[j] != player_team[k]:
                    if dj < d_opp:
                        d_opp = dj
                    if dj <= 96.0:
                        n_opp_96 += 1
                else:
                    if dj < d_mate:
                        d_mate = dj
            f[41] = min(d_opp, 600.0) / 300.0
            f[42] = min(d_mate, 600.0) / 300.0
            f[43] = min(n_opp_96, 4) / 4.0
            if last_puck_xy is not None and spd > 10.0:
                tx, ty = last_puck_xy[0] - x, last_puck_xy[1] - y
                tn = math.hypot(tx, ty)
                f[44] = (vx * tx + vy * ty) / (spd * tn) if tn > 1e-3 else 0.0
            if occ_xy is not None and spd > 10.0:
                tx, ty = occ_xy[0] - x, occ_xy[1] - y
                tn = math.hypot(tx, ty)
                f[45] = (vx * tx + vy * ty) / (spd * tn) if tn > 1e-3 else 0.0
            f[46] = dt_last / 3.0
            f[47] = dt_next / 3.0

    out = {
        "T": T,
        "K_act": K_act,
        "video_times": video_times,
        "player_feat": player_feat,
        "global_feat": global_feat,
        "player_xy": player_xy,
        "player_present": player_present,
        "player_team": player_team,
        "player_is_goalie": player_is_goalie,
        "player_ids": player_ids,
        "track_ids": track_ids,
        "track_meta": track_meta,
        "non_broadcast": non_broadcast,
        "raw_puck_state": raw_puck_state,
        "raw_puck_xy": raw_puck_xy,
        "occ_peak_xy": occ_peak_xy,
    }
    if player_vel is not None:
        out["_player_vel"] = player_vel
    return out


def refresh_window_puck_features(
    win: dict[str, Any],
    *,
    puck_sampler: _Sampler,
    puck_obs_ts: list[float],
) -> dict[str, Any]:
    """Update only puck-dependent columns of a Pass-1 window for closed-loop Pass-2.

    Produces bit-identical tensors to re-calling :func:`extract_window_features`
    with the updated ``pdoc`` while reusing all unchanged player, candidate, and
    occupancy-map features.
    """
    T = int(win["T"])
    K_act = int(win["K_act"])
    video_times = win["video_times"]
    non_broadcast = win["non_broadcast"]
    player_present = win["player_present"]
    player_xy = win["player_xy"]
    player_vel = win["_player_vel"]

    player_feat = win["player_feat"].copy()
    global_feat = win["global_feat"].copy()
    raw_puck_state = np.zeros((T,), dtype=np.int8)
    raw_puck_xy = np.full((T, 2), np.nan, dtype=np.float32)

    # Zero out puck-dependent slices before re-populating.
    global_feat[:, 0:12] = 0.0
    player_feat[:, :K_act, 20:29] = 0.0
    player_feat[:, :K_act, 44] = 0.0
    player_feat[:, :K_act, 46:48] = 0.0

    last_puck_xy: tuple[float, float] | None = None
    for t_i in range(T):
        t_v = float(video_times[t_i])
        if non_broadcast[t_i]:
            raw_puck_state[t_i] = 3
            global_feat[t_i, 3] = 1.0
            continue

        pk = puck_sampler.at(t_v)
        if pk is not None:
            px, py, pvx, pvy, psig, pstate = pk
            pspd = math.hypot(pvx, pvy)
            raw_puck_state[t_i] = pstate
            raw_puck_xy[t_i] = (px, py)
            last_puck_xy = (px, py)
            global_feat[t_i, 0 if pstate == 1 else 1] = 1.0
            global_feat[t_i, 4] = px / RINK_L
            global_feat[t_i, 5] = py / RINK_W
            global_feat[t_i, 6] = _clip_scalar(pvx / 600.0, -3.0, 3.0)
            global_feat[t_i, 7] = _clip_scalar(pvy / 600.0, -3.0, 3.0)
            global_feat[t_i, 8] = min(pspd, 1200.0) / 800.0
            global_feat[t_i, 9] = min(psig, 120.0) / 60.0
        else:
            px = py = pvx = pvy = 0.0
            pstate = 0
            global_feat[t_i, 2] = 1.0

        idx_p = bisect.bisect_left(puck_obs_ts, t_v)
        dt_last = min(3.0, t_v - puck_obs_ts[idx_p - 1]) if idx_p > 0 else 3.0
        dt_next = min(3.0, puck_obs_ts[idx_p] - t_v) if idx_p < len(puck_obs_ts) else 3.0
        if pk is not None:
            dt_last = 0.0
            dt_next = 0.0
        global_feat[t_i, 10] = dt_last / 3.0
        global_feat[t_i, 11] = dt_next / 3.0

        pres_ks = [k for k in range(K_act) if player_present[t_i, k]]
        nearest_pk_k = None
        if pk is not None and pres_ks:
            nearest_pk_k = min(
                pres_ks,
                key=lambda k: math.hypot(player_xy[t_i, k, 0] - px, player_xy[t_i, k, 1] - py),
            )
        dt_last_s = dt_last / 3.0
        dt_next_s = dt_next / 3.0
        for k in pres_ks:
            x = float(player_vel[t_i, k, 0])
            y = float(player_vel[t_i, k, 1])
            vx = float(player_vel[t_i, k, 2])
            vy = float(player_vel[t_i, k, 3])
            spd = float(player_vel[t_i, k, 4])
            f = player_feat[t_i, k]
            if pk is not None:
                d_pk = math.hypot(px - x, py - y)
                f[20] = 1.0
                f[21] = 1.0 if pstate == 1 else 0.0
                f[22] = 1.0 if pstate == 2 else 0.0
                f[23] = _clip_scalar((px - x) / 300.0, -2.0, 2.0)
                f[24] = _clip_scalar((py - y) / 300.0, -2.0, 2.0)
                f[25] = min(d_pk, 600.0) / 600.0
                f[26] = 1.0 if d_pk <= 84.0 else 0.0
                f[27] = 1.0 if k == nearest_pk_k else 0.0
                f[28] = min(math.hypot(pvx - vx, pvy - vy), 800.0) / 800.0
            else:
                f[25] = 1.0
                f[28] = 0.0
            if last_puck_xy is not None and spd > 10.0:
                tx, ty = last_puck_xy[0] - x, last_puck_xy[1] - y
                tn = math.hypot(tx, ty)
                f[44] = (vx * tx + vy * ty) / (spd * tn) if tn > 1e-3 else 0.0
            f[46] = dt_last_s
            f[47] = dt_next_s

    out = dict(win)
    out["player_feat"] = player_feat
    out["global_feat"] = global_feat
    out["raw_puck_state"] = raw_puck_state
    out["raw_puck_xy"] = raw_puck_xy
    return out


def build_grid_evidence_u8(
    *,
    video_times: np.ndarray,
    maps: ClipMaps | None,
    cand_ts: list[float],
    cand_lists: list[list[tuple[float, float, float]]],
    non_broadcast: np.ndarray | None = None,
    grid_h: int = 34,
    grid_w: int = 80,
) -> np.ndarray:
    """Build compact ``(T, 2, grid_h, grid_w)`` uint8 spatial evidence on the 30-in rink grid.

    Channel 0: occupancy smoother probability map resampled to ``(grid_h, grid_w)``,
               encoded as ``clip(log1p(p / uniform) / 6.0 * 255, 0, 255)``.
    Channel 1: max raw puck-detector candidate score (``>= 0.02``, within ``+/- 60 ms``)
               per ``30 in`` cell, encoded as ``clip(score * 255, 0, 255)``.
    """
    import cv2

    T = int(len(video_times))
    out = np.zeros((T, 2, grid_h, grid_w), dtype=np.uint8)
    cell_x = RINK_L / float(grid_w)
    cell_y = RINK_W / float(grid_h)
    unif = 1.0 / float(grid_h * grid_w)

    for t_i in range(T):
        if non_broadcast is not None and bool(non_broadcast[t_i]):
            continue
        t_v = float(video_times[t_i])
        if maps is not None:
            post = maps.at(t_v, 0.06)
            if post is not None:
                p_arr = np.maximum(post.astype(np.float32, copy=False), 0.0)
                if p_arr.shape != (grid_h, grid_w):
                    p_arr = cv2.resize(p_arr, (grid_w, grid_h), interpolation=cv2.INTER_AREA)
                s = float(p_arr.sum())
                if s > 0.0 and math.isfinite(s):
                    p_arr = p_arr / s
                    enc = np.log1p(p_arr / unif) * (255.0 / 6.0)
                    out[t_i, 0] = np.clip(enc, 0.0, 255.0).astype(np.uint8)

        cands = nearest_cands(cand_ts, cand_lists, t_v, tol=0.06)
        if cands:
            cg = out[t_i, 1]
            for cx, cy, sc in cands:
                ix = int(cx / cell_x)
                iy = int(cy / cell_y)
                if 0 <= ix < grid_w and 0 <= iy < grid_h:
                    v = int(min(255.0, max(0.0, sc * 255.0)))
                    if v > int(cg[iy, ix]):
                        cg[iy, ix] = v
    return out
