"""The production possession gap-filler: features and decision rule.

Moved verbatim from ``deephockeyvision.possession.gapfill`` on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations

import bisect
import math
from collections import defaultdict
import numpy as np
from deephockeyvision.possession import config as p_config
from deephockeyvision.possession.spans import _span_at
from deephockeyvision.possession.heuristic import (
    STEP_S, V0, _segments, _turnovers, attach_teams, clip_stream,
)


LOOKBACK_S = 3.0


LOOKAHEAD_S = 3.0


DWELL_FRAMES = 4


BLIND_ONLY_INTERVENTION = False   # iter-3 knob, measured no-help


# iter-3: fills are allowed only where the puck is genuinely UNOBSERVED —
# dropout no-calls, or frames whose puck sample is a COASTED extrapolation
# (half the production samples). A loose/flight/contested call sitting on a
# TRACKED observation is real evidence; overruling it is where iter-1/2
# fill precision died (.64-.79, floor .90 unreachable).
INTERVENE_STATES = (p_config.LOOSE, p_config.IN_FLIGHT, p_config.CONTESTED)


FEATURES = [
    "dt_last_puck", "d_last_puck", "last_puck_speed",
    "dt_next_puck", "d_next_puck", "next_puck_speed",
    "cand_speed", "align_to_last_puck",
    "was_last_controller", "same_team_last_controller", "dt_last_control",
    "was_next_controller", "same_team_next_controller", "dt_next_control",
    "d_nearest_opp", "d_nearest_mate", "n_within_84",
    "rank_d_last", "gap_to_second",
    "gap_len_s", "pos_in_gap", "n_candidates", "is_goalie", "is_identified",
]


# v002: what the occupancy map says about the candidate
# at this frame — read from the ``occupancy`` block ``possession.occupancy_who``
# attaches to tracker-silent frames. All zero (distance 9999) where a frame
# has no map.
MAP_FEATURES = [
    "map_has", "map_share", "map_top", "map_second", "map_free", "map_conf",
    "map_d_point", "map_is_top",
]


FEATURES_V2 = FEATURES + MAP_FEATURES


def _map_features(frame: dict, pid: str, x: float, y: float) -> list[float]:
    occ = frame.get("occupancy")
    if not occ:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9999.0, 0.0]
    shares = occ.get("shares") or {}
    ranked = sorted(shares.values(), reverse=True)
    top = float(ranked[0]) if ranked else 0.0
    second = float(ranked[1]) if len(ranked) > 1 else 0.0
    mine = float(shares.get(str(pid), 0.0))
    px, py, conf = occ["point"]
    return [1.0, mine, top, second, float(occ.get("free", 0.0)), float(conf),
            math.hypot(x - float(px), y - float(py)),
            1.0 if mine > 0.0 and mine >= top else 0.0]


def _puck_obs(frames) -> list[tuple[float, float, float, float]]:
    out = []
    for fr in frames:
        for e in fr["entities"]:
            if e.get("type") == "puck":
                out.append((fr["time_sec"], e["x"], e["y"],
                            math.hypot(e.get("vx", 0.0), e.get("vy", 0.0))))
                break
    return out


def _players_at(frames, i) -> list[tuple[str, str, float, float]]:
    return [(str(e["player_id"]), e.get("team_abbrev"), e["x"], e["y"])
            for e in frames[i]["entities"] if e.get("type") == "skater"]


def clip_rows(frames, goalies, spans, team_of, pred, *, map_features: bool = False):
    """Candidate rows for one clip's intervention frames.

    Returns ``(X, y, meta, frame_truth)`` where meta rows are
    ``(frame_idx, cand_id, cand_side)`` and frame_truth maps
    frame_idx → (kind ∈ controlled/nobody/unmatched/unscorable, pid).
    With ``map_features`` each row is ``FEATURES_V2`` (v002), else ``FEATURES``.
    """
    times = [fr["time_sec"] for fr in frames]
    obs = _puck_obs(frames)
    obs_ts = [o[0] for o in obs]
    pf = pred["frames"]

    last_ctl: list[tuple | None] = [None] * len(pf)
    next_ctl: list[tuple | None] = [None] * len(pf)
    cur = None
    for i, f in enumerate(pf):
        if f["state"] == p_config.CONTROLLED:
            cur = (str(f["player_id"]), team_of.get(str(f["player_id"])), f["t"])
        last_ctl[i] = cur
    cur = None
    for i in range(len(pf) - 1, -1, -1):
        f = pf[i]
        if f["state"] == p_config.CONTROLLED:
            cur = (str(f["player_id"]), team_of.get(str(f["player_id"])), f["t"])
        next_ctl[i] = cur

    puck_state_at = []
    for fr in frames:
        st = None
        for e in fr["entities"]:
            if e.get("type") == "puck":
                st = e.get("puck_state")
                break
        puck_state_at.append(st)
    is_iv = [
        (f["state"] == p_config.UNKNOWN and f["reason"] == "puck_dropout")
        or (f["state"] in INTERVENE_STATES
            and (not BLIND_ONLY_INTERVENTION or puck_state_at[i] != "tracked"))
        for i, f in enumerate(pf)]
    gap_bounds: list[tuple[int, int]] = []
    gap_of = [-1] * len(pf)
    for i, iv in enumerate(is_iv):
        if not iv:
            continue
        if gap_bounds and i > 0 and is_iv[i - 1]:
            gap_bounds[-1] = (gap_bounds[-1][0], i)
        else:
            gap_bounds.append((i, i))
        gap_of[i] = len(gap_bounds) - 1

    X: list[list[float]] = []
    y: list[float] = []
    meta: list[tuple[int, str, str]] = []
    frame_truth: dict[int, tuple[str, str | None]] = {}

    for i, iv in enumerate(is_iv):
        if not iv:
            continue
        t = times[i]
        truth = _span_at(spans, t) if spans is not None else None
        if spans is not None and (truth is None
                                  or truth["state"] == p_config.UNKNOWN):
            frame_truth[i] = ("unscorable", None)
            continue
        cands = _players_at(frames, i)
        if not cands:
            frame_truth[i] = ("unscorable", None)
            continue
        if spans is None:
            frame_truth[i] = ("unscorable", None)   # emission: no labels
        elif truth["state"] == p_config.CONTROLLED:
            tp = str(truth.get("player_id"))
            if tp in {c[0] for c in cands}:
                frame_truth[i] = ("controlled", tp)
            else:
                frame_truth[i] = ("unmatched", tp)
        else:
            frame_truth[i] = ("nobody", None)

        k = bisect.bisect_left(obs_ts, t)
        last = next((obs[j] for j in range(k - 1, -1, -1)
                     if t - obs[j][0] <= LOOKBACK_S), None)
        nxt = next((obs[j] for j in range(k, len(obs))
                    if obs[j][0] - t <= LOOKAHEAD_S), None)
        g0, g1 = gap_bounds[gap_of[i]]
        gap_len = times[g1] - times[g0] + STEP_S
        pos = (t - times[g0]) / gap_len if gap_len > 0 else 0.0

        prev_xy = {c[0]: (c[2], c[3]) for c in _players_at(frames, max(0, i - 1))}
        next_xy = {c[0]: (c[2], c[3])
                   for c in _players_at(frames, min(len(frames) - 1, i + 1))}

        rows_here = []
        kind, tpid = frame_truth[i]
        for pid, side, x, yv in cands:
            if last is not None:
                dt_l = t - last[0]
                d_last = math.hypot(x - last[1], yv - last[2])
                spd_l = last[3]
            else:
                dt_l, d_last, spd_l = 9.0, 9999.0, -1.0
            if nxt is not None:
                dt_n = nxt[0] - t
                d_next = math.hypot(x - nxt[1], yv - nxt[2])
                spd_n = nxt[3]
            else:
                dt_n, d_next, spd_n = 9.0, 9999.0, -1.0
            pv, nv = prev_xy.get(pid), next_xy.get(pid)
            if pv and nv:
                vx = (nv[0] - pv[0]) / (2 * STEP_S)
                vy = (nv[1] - pv[1]) / (2 * STEP_S)
            else:
                vx = vy = 0.0
            spd = math.hypot(vx, vy)
            if last is not None and spd > 1e-6:
                tx, ty = last[1] - x, last[2] - yv
                nrm = math.hypot(tx, ty)
                align = (vx * tx + vy * ty) / (spd * nrm) if nrm > 1e-6 else 0.0
            else:
                align = 0.0
            lc, nc = last_ctl[i], next_ctl[i]
            others = [(math.hypot(x - ox, yv - oy), oside)
                      for opid, oside, ox, oy in cands if opid != pid]
            feats = [
                dt_l, d_last, spd_l,
                dt_n, d_next, spd_n,
                spd, align,
                1.0 if lc and lc[0] == pid else 0.0,
                1.0 if lc and lc[1] is not None and lc[1] == side else 0.0,
                min(5.0, t - lc[2]) if lc else 9.0,
                1.0 if nc and nc[0] == pid else 0.0,
                1.0 if nc and nc[1] is not None and nc[1] == side else 0.0,
                min(5.0, nc[2] - t) if nc else 9.0,
                min((d for d, s in others if s != side), default=9999.0),
                min((d for d, s in others if s == side), default=9999.0),
                float(sum(1 for d, _ in others if d <= 84.0)),
                0.0,  # rank_d_last (filled below)
                0.0,  # gap_to_second (filled below)
                gap_len, pos, float(len(cands)),
                1.0 if pid in goalies else 0.0,
                0.0 if pid.startswith("trk") else 1.0,
            ]
            rows_here.append((pid, side, feats))
        ranked = sorted((r[2][1], r[0]) for r in rows_here)
        rank = {pid: r + 1 for r, (_, pid) in enumerate(ranked)}
        second_d = ranked[1][0] if len(ranked) > 1 else 9999.0
        xy_of = {c[0]: (c[2], c[3]) for c in cands}
        for pid, side, feats in rows_here:
            feats[17] = float(rank[pid])
            feats[18] = second_d - feats[1]
            if map_features:
                feats = feats + _map_features(frames[i], pid, *xy_of[pid])
            X.append(feats)
            y.append(1.0 if kind == "controlled" and pid == tpid else 0.0)
            meta.append((i, pid, side))
    return X, y, meta, frame_truth


def decide(model, X, meta, theta: float, margin: float) -> dict[int, tuple[str, str]]:
    if not X:
        return {}
    probs = model.predict_proba(np.asarray(X, dtype=np.float32))[:, 1]
    by_frame: dict[int, list] = defaultdict(list)
    for p, (i, pid, side) in zip(probs, meta):
        by_frame[i].append((float(p), pid, side))
    out = {}
    for i, cand in by_frame.items():
        cand.sort(reverse=True)
        p1 = cand[0][0]
        p2 = cand[1][0] if len(cand) > 1 else 0.0
        if p1 >= theta and p1 - p2 >= margin:
            out[i] = (cand[0][1], cand[0][2])
    return out


def filled_pred(pred, decisions: dict[int, tuple[str, str]], team_of) -> dict:
    pf = pred["frames"]
    states = [(f["t"], f["state"], f["player_id"], f["reason"]) for f in pf]
    for i, (pid, _side) in decisions.items():
        states[i] = (states[i][0], p_config.CONTROLLED, pid, None)
    # dwell guard: a filled-only same-player stretch under the dwell reverts,
    # unless it touches a decoder-controlled frame of the same player
    i = 0
    while i < len(states):
        if i not in decisions:
            i += 1
            continue
        j = i
        while (j + 1 in decisions and j + 1 < len(states)
               and decisions[j + 1][0] == decisions[i][0]):
            j += 1
        pid = decisions[i][0]
        before_ok = (i > 0 and pf[i - 1]["state"] == p_config.CONTROLLED
                     and str(pf[i - 1]["player_id"]) == pid)
        after_ok = (j + 1 < len(pf) and pf[j + 1]["state"] == p_config.CONTROLLED
                    and str(pf[j + 1]["player_id"]) == pid)
        if (j - i + 1) < DWELL_FRAMES and not (before_ok or after_ok):
            for k in range(i, j + 1):
                f = pf[k]
                states[k] = (f["t"], f["state"], f["player_id"], f["reason"])
        i = j + 1
    segments = _segments(states)
    for seg in segments:
        if seg["state"] == p_config.CONTROLLED and seg["player_id"]:
            seg["team"] = team_of.get(str(seg["player_id"]))
    return {"frames": [{"t": t, "state": s, "player_id": pid, "reason": r}
                       for t, s, pid, r in states],
            "segments": segments,
            "events": _turnovers(segments, V0, team_of)}


CONFIRM_THETA = 0.9     # frozen: the modal dev-fold choice (4 of 5)


CONFIRM_MARGIN = 0.0
