"""Full-game completed pass ledger derived from EntityPuck segment outputs.

Reads per-segment neural passes decoded by the detached 30 Hz physics & control
``AllPassRefiner`` (``all_pass_v002``, default) or ``PassPointerHead`` (and
10 Hz ownership streams for legacy-segment fallback) from ``entity_puck/``,
production player tracks (``tracks/``), full-game possession metadata
(``metrics/game_possession.json``), the OCR clock database, and NHL play-by-play
to emit ``identity/games/<game>/metrics/game_passes.json`` (contract
``game_passes_v003``).

Runs purely on CPU in a few seconds per full game, reusing the already-computed
Stage 5 EntityPuck outputs with zero additional GPU compute. Pass
``--no-neural-passes`` to roll back to the ownership-stint heuristic decoder
(or pass ``--no-all-pass-head`` in Stage 5 to roll back to ``PassPointerHead``).

Run::

    python -m deephockeyvision.metrics.game_passes --game-id 2026020478 --season-start 2026
"""

from __future__ import annotations

import argparse
import bisect
import math
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.alignment.temporal.data_models import read_json, write_json
from deephockeyvision.metrics.gamedata import (
    DEAD_CLOCK_TAIL_GRACE_SEC,
    build_game_clock,
    identity_game_dir,
    load_play_by_play,
    season_start_from_game_id,
)
from deephockeyvision.metrics.puck_entries import _pbp_semantics
from deephockeyvision.metrics.zones import GamePeriods
from deephockeyvision.puck_entity.all_pass_head import (
    DEFAULT_ALL_PASS_HEAD_CFG,
    DEFAULT_ALL_PASS_PROP_CFG,
)
from deephockeyvision.puck_entity.all_passes import DEFAULT_ALL_PASS_CFG
from deephockeyvision.puck_entity.features import (
    BLUE_LINE_LEFT_IN,
    BLUE_LINE_RIGHT_IN,
    CENTER_Y_IN,
    GOAL_LINE_LEFT_IN,
    GOAL_LINE_RIGHT_IN,
    rink_in_to_pbp_ft,
)

GAME_PASSES_CONTRACT = "game_passes_v003"
DEFAULT_DEAD_CLOCK_PASS_GATING: bool = True
_DEAD_CLOCK_GATING_ENV = "HOCKEYVISION_DEAD_CLOCK_GATING"


def dead_clock_pass_gating_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether dead-clock boundary gating is enabled for ``game_passes``."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_DEAD_CLOCK_GATING_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_DEAD_CLOCK_PASS_GATING)


def _live_run_id(clock: Any, t_sec: float, *, tail_grace_sec: float = 0.0) -> int | None:
    live_fn = getattr(clock, "live_clock_state", None)
    if live_fn is None:
        return 0
    state, run_idx = live_fn(float(t_sec), tail_grace_sec=tail_grace_sec)
    return run_idx if state == "live" else None
STEP_S = 0.1
MERGE_GAP_STEPS = 1
MIN_OWNER_PROB = 0.45
PASS_MIN_FLIGHT_S = 0.10
PASS_MAX_FLIGHT_S = 2.50
PASS_MIN_DIST_IN = 72.0        # 6 ft
PASS_MAX_SPEED_IN_S = 1800.0   # ~102 mph sanity cap
CROSS_ICE_DY_IN = 180.0        # 15 ft lateral
STRETCH_DIST_IN = 480.0        # 40 ft total
STRETCH_FWD_IN = 360.0         # 30 ft forward
SLOT_MAX_DIST_IN = 288.0       # 24 ft from attacked net
SLOT_MAX_ABS_Y_IN = 180.0      # +/- 15 ft from center line
ONE_TOUCH_MAX_HOLD_S = 0.35
IN_PER_S_TO_MPH = 3600.0 / 63360.0


def _team_abbrev(game: GamePeriods, side: str) -> str:
    return game.home_abbrev if side == "home" else game.away_abbrev


def _strength_scope(situations: list[tuple[float, str]], game_sec: float, side: str) -> str:
    if not situations:
        return "other"
    i = bisect.bisect_right(situations, (game_sec, "\xff")) - 1
    if i < 0:
        return "other"
    code = situations[i][1]
    if not code or len(code) != 4 or not code.isdigit():
        return "other"
    if code == "1551":
        return "5v5"
    away_g, away_sk, home_sk, home_g = (int(c) for c in code)
    if side == "home":
        mine, opp, my_g, opp_g = home_sk, away_sk, home_g, away_g
    else:
        mine, opp, my_g, opp_g = away_sk, home_sk, away_g, home_g
    mine_adj = mine - (0 if my_g else 1)
    opp_adj = opp - (0 if opp_g else 1)
    if mine_adj > opp_adj:
        return "PP"
    if mine_adj < opp_adj:
        return "SH"
    return "EV"


def _zone_for_team(x_in: float, defended_side: str) -> str:
    """Return 'D', 'N', or 'O' from the perspective of a team defending ``defended_side``."""
    if defended_side == "left":
        if x_in <= BLUE_LINE_LEFT_IN:
            return "D"
        if x_in >= BLUE_LINE_RIGHT_IN:
            return "O"
        return "N"
    if x_in >= BLUE_LINE_RIGHT_IN:
        return "D"
    if x_in <= BLUE_LINE_LEFT_IN:
        return "O"
    return "N"


def _in_attacking_slot(x_in: float, y_in: float, defended_side: str) -> bool:
    """True when (x_in, y_in) lies in front of the attacked net within the slot envelope."""
    if defended_side == "left":
        # Attacking right net at GOAL_LINE_RIGHT_IN
        if x_in > GOAL_LINE_RIGHT_IN:
            return False
        net_x = GOAL_LINE_RIGHT_IN
    else:
        # Attacking left net at GOAL_LINE_LEFT_IN
        if x_in < GOAL_LINE_LEFT_IN:
            return False
        net_x = GOAL_LINE_LEFT_IN
    dist = math.hypot(x_in - net_x, y_in - CENTER_Y_IN)
    return dist <= SLOT_MAX_DIST_IN and abs(y_in - CENTER_Y_IN) <= SLOT_MAX_ABS_Y_IN


def _build_track_lookup(
    tracks_doc: dict[str, Any],
    poss_players: dict[str, dict[str, Any]],
) -> tuple[dict[str, tuple[list[float], list[tuple[float, float]]]], dict[str, dict[str, Any]]]:
    """Build per-entity time->(x,y) index and canonical player metadata lookup."""
    xy_by_key: dict[str, dict[float, tuple[float, float]]] = defaultdict(dict)
    meta_by_eid: dict[str, dict[str, Any]] = {}

    for eid, pl in poss_players.items():
        meta_by_eid[eid] = {
            "entity_id": eid,
            "player_id": pl.get("player_id"),
            "name": pl.get("name"),
            "sweater": pl.get("sweater"),
            "team": pl.get("team"),
            "team_side": pl.get("team_side"),
            "is_goalie": bool(pl.get("is_goalie")),
        }

    for tr in tracks_doc.get("tracks") or []:
        tid = tr.get("track_id")
        ident = tr.get("identity") or {}
        pid = ident.get("player_id")
        side = tr.get("team_side") or ident.get("team_side")
        eid = f"p_{pid}" if pid is not None else (f"t_{tid}" if tid is not None else None)
        if not eid:
            continue
        if eid not in meta_by_eid:
            meta_by_eid[eid] = {
                "entity_id": eid,
                "player_id": pid,
                "name": ident.get("name"),
                "sweater": ident.get("sweater"),
                "team": None,
                "team_side": side,
                "is_goalie": bool(ident.get("is_goalie")),
            }
        elif not meta_by_eid[eid].get("team_side") and side:
            meta_by_eid[eid]["team_side"] = side

        keys = [eid]
        if pid is not None:
            keys.append(str(pid))
            keys.append(f"p_{pid}")
        if tid is not None:
            keys.append(f"t_{tid}")
        for fr in tr.get("frames") or []:
            tv = fr.get("t_sec")
            if tv is None:
                tv = fr.get("time_sec")
            x = fr.get("x")
            y = fr.get("y")
            if tv is None or x is None or y is None:
                continue
            tf = round(float(tv), 3)
            pt = (float(x), float(y))
            for k in keys:
                xy_by_key[k][tf] = pt

    indexed: dict[str, tuple[list[float], list[tuple[float, float]]]] = {}
    for k, m in xy_by_key.items():
        ts = sorted(m.keys())
        indexed[k] = (ts, [m[t] for t in ts])
    return indexed, meta_by_eid


def _sample_entity_xy(
    indexed: dict[str, tuple[list[float], list[tuple[float, float]]]],
    eid: str,
    t_sec: float,
    max_dt: float = 0.25,
) -> tuple[float, float] | None:
    entry = indexed.get(eid)
    if entry is None:
        return None
    ts, pts = entry
    if not ts:
        return None
    i = bisect.bisect_left(ts, t_sec)
    best_i = None
    best_dt = max_dt + 1e-6
    for cand in (i - 1, i):
        if 0 <= cand < len(ts):
            dt = abs(ts[cand] - t_sec)
            if dt < best_dt:
                best_dt = dt
                best_i = cand
    if best_i is None:
        return None
    return pts[best_i]


def _canonical_player_key(eid: str, meta_by_eid: dict[str, dict[str, Any]]) -> str:
    m = meta_by_eid.get(eid)
    if m and m.get("player_id") is not None:
        return f"pid:{m['player_id']}"
    return f"eid:{eid}"


def _extract_segment_passes(
    seg_id: int,
    ep_doc: dict[str, Any],
    tracks_doc: dict[str, Any],
    poss_players: dict[str, dict[str, Any]],
    clock: Any,
    game: GamePeriods,
    situations: list[tuple[float, str]],
    *,
    dead_clock_gating: bool = False,
) -> list[dict[str, Any]]:
    frames = ep_doc.get("frames") or []
    if not frames:
        return []

    indexed_xy, meta_by_eid = _build_track_lookup(tracks_doc, poss_players)
    gate_clock = bool(dead_clock_gating and getattr(clock, "live_clock_state", None) is not None)

    # Decode filtered owner stream (using EntityPuck frame owner_id + probability threshold)
    n = len(frames)
    times: list[float] = []
    owners: list[str | None] = []
    owner_keys: list[str | None] = []
    owner_probs: list[float] = []
    non_bc: list[bool] = []
    puck_xy: list[tuple[float, float] | None] = []
    live_ids: list[int | None] = []

    for fr in frames:
        t_val = float(fr.get("t") or 0.0)
        times.append(t_val)
        nb = bool(fr.get("non_broadcast"))
        non_bc.append(nb)
        ri = _live_run_id(clock, t_val, tail_grace_sec=DEAD_CLOCK_TAIL_GRACE_SEC) if gate_clock else 0
        live_ids.append(ri)
        oid = fr.get("owner_id")
        op = float(fr.get("owner_prob") or 0.0)
        if nb or (gate_clock and ri is None) or not oid or op < MIN_OWNER_PROB:
            owners.append(None)
            owner_keys.append(None)
            owner_probs.append(0.0)
        else:
            s_oid = str(oid)
            owners.append(s_oid)
            owner_keys.append(_canonical_player_key(s_oid, meta_by_eid))
            owner_probs.append(op)
        px, py = fr.get("x"), fr.get("y")
        puck_xy.append((float(px), float(py)) if (px is not None and py is not None) else None)

    # Group contiguous same-player stints (bridging 1-frame holes, never across stoppage gaps)
    raw_stints: list[list[int]] = []
    for i in range(n):
        key = owner_keys[i]
        if key is None:
            continue
        if (
            raw_stints
            and owner_keys[raw_stints[-1][-1]] == key
            and (i - raw_stints[-1][-1]) <= (MERGE_GAP_STEPS + 1)
            and (not gate_clock or live_ids[i] == live_ids[raw_stints[-1][-1]])
        ):
            prev_i = raw_stints[-1][-1]
            for j in range(prev_i + 1, i + 1):
                raw_stints[-1].append(j)
        else:
            raw_stints.append([i])

    stints: list[dict[str, Any]] = []
    for idxs in raw_stints:
        i0, i1 = idxs[0], idxs[-1]
        if gate_clock and _live_run_id(clock, times[i0], tail_grace_sec=0.0) != live_ids[i0]:
            continue
        # Prefer named eid if multiple tracklets merged under the same player_id
        eids = [owners[j] for j in idxs if owners[j] is not None]
        eid = next((e for e in eids if e.startswith("p_")), eids[0])
        meta = meta_by_eid.get(eid) or {"entity_id": eid}
        side = meta.get("team_side")
        if side not in ("home", "away"):
            continue
        probs = [owner_probs[j] for j in idxs if owner_probs[j] > 0.0]
        stints.append({
            "key": owner_keys[i0],
            "eid": eid,
            "meta": meta,
            "side": side,
            "i0": i0,
            "i1": i1,
            "t0": times[i0],
            "t1": times[i1],
            "duration_s": round(times[i1] - times[i0] + STEP_S, 3),
            "mean_prob": sum(probs) / len(probs) if probs else 0.0,
        })

    out: list[dict[str, Any]] = []
    for k in range(len(stints) - 1):
        a, b = stints[k], stints[k + 1]
        if a["side"] != b["side"] or a["key"] == b["key"]:
            continue
        flight_s = b["t0"] - a["t1"]
        if not (PASS_MIN_FLIGHT_S - 1e-6 <= flight_s <= PASS_MAX_FLIGHT_S + 1e-6):
            continue
        if non_bc[a["i1"]] or non_bc[b["i0"]]:
            continue
        if gate_clock:
            ri_a = _live_run_id(clock, a["t1"], tail_grace_sec=0.0)
            ri_b = _live_run_id(clock, b["t0"], tail_grace_sec=DEAD_CLOCK_TAIL_GRACE_SEC)
            if ri_a is None or ri_b != ri_a:
                continue

        pla = _sample_entity_xy(indexed_xy, a["eid"], a["t1"]) or puck_xy[a["i1"]]
        plb = _sample_entity_xy(indexed_xy, b["eid"], b["t0"]) or puck_xy[b["i0"]]
        if pla is None or plb is None:
            continue

        dist_in = math.hypot(plb[0] - pla[0], plb[1] - pla[1])
        if dist_in < PASS_MIN_DIST_IN:
            continue
        speed_in_s = dist_in / max(flight_s, STEP_S)
        if speed_in_s > PASS_MAX_SPEED_IN_S:
            continue

        located = clock.lookup(a["t1"])
        if located is None:
            located = clock.lookup(b["t0"])
        if located is None:
            continue
        game_sec, period = located
        if not game.is_countable(period):
            continue
        defended = game.side_defended_by(period, a["side"])
        if defended not in ("left", "right"):
            continue

        oz_origin = _zone_for_team(pla[0], defended)
        oz_dest = _zone_for_team(plb[0], defended)
        fwd_in = (plb[0] - pla[0]) if defended == "left" else (pla[0] - plb[0])
        dy_in = abs(plb[1] - pla[1])

        is_oz_pass = oz_origin == "O" and oz_dest == "O"
        crosses_rr = is_oz_pass and ((pla[1] - CENTER_Y_IN) * (plb[1] - CENTER_Y_IN) < 0)
        is_cross_ice = bool(crosses_rr or dy_in >= CROSS_ICE_DY_IN)
        is_breakout = oz_origin == "D" and oz_dest in ("N", "O")
        is_entry_pass = oz_origin in ("D", "N") and oz_dest == "O"
        is_d_to_d = oz_origin == "D" and oz_dest == "D"
        to_slot = _in_attacking_slot(plb[0], plb[1], defended)
        is_stretch = dist_in >= STRETCH_DIST_IN and fwd_in >= STRETCH_FWD_IN
        is_one_touch = b["duration_s"] <= ONE_TOUCH_MAX_HOLD_S + 1e-6

        ox_ft, oy_ft = rink_in_to_pbp_ft(pla[0], pla[1])
        dx_ft, dy_ft = rink_in_to_pbp_ft(plb[0], plb[1])
        abbrev = _team_abbrev(game, a["side"])
        strength = _strength_scope(situations, float(game_sec), a["side"])

        def _actor_dict(st: dict[str, Any]) -> dict[str, Any]:
            m = st["meta"]
            return {
                "entity_id": st["eid"],
                "player_id": m.get("player_id"),
                "name": m.get("name"),
                "sweater": m.get("sweater"),
                "team": m.get("team") or abbrev,
                "team_side": st["side"],
                "is_goalie": bool(m.get("is_goalie")),
            }

        conf = round(min(a["mean_prob"], b["mean_prob"]), 3)
        out.append({
            "pass_id": f"{game.game_id}:seg{seg_id:04d}:{len(out)}",
            "segment": int(seg_id),
            "period": int(period),
            "game_time_sec": round(float(game_sec), 3),
            "video_time_sec": round(float(a["t1"]), 3),
            "t_release_video": round(float(a["t1"]), 3),
            "t_receive_video": round(float(b["t0"]), 3),
            "flight_s": round(float(flight_s), 3),
            "team_side": a["side"],
            "team": abbrev,
            "strength_scope": strength,
            "passer": _actor_dict(a),
            "receiver": _actor_dict(b),
            "origin_xy_in": [round(pla[0], 1), round(pla[1], 1)],
            "dest_xy_in": [round(plb[0], 1), round(plb[1], 1)],
            "origin_xy_ft": [round(ox_ft, 1), round(oy_ft, 1)],
            "dest_xy_ft": [round(dx_ft, 1), round(dy_ft, 1)],
            "origin_zone": oz_origin,
            "dest_zone": oz_dest,
            "dist_ft": round(dist_in / 12.0, 1),
            "lateral_dy_ft": round(dy_in / 12.0, 1),
            "forward_dx_ft": round(fwd_in / 12.0, 1),
            "speed_mph": round(speed_in_s * IN_PER_S_TO_MPH, 1),
            "receiver_hold_s": b["duration_s"],
            "is_breakout": is_breakout,
            "is_zone_entry_pass": is_entry_pass,
            "is_d_to_d": is_d_to_d,
            "is_oz_pass": is_oz_pass,
            "crosses_royal_road": crosses_rr,
            "is_cross_ice": is_cross_ice,
            "to_slot": to_slot,
            "is_stretch_pass": is_stretch,
            "is_one_touch_recv": is_one_touch,
            "confidence": conf,
        })
    return out


def _lookup_actor_meta(
    raw_id: str,
    seg_id: int,
    meta_by_eid: dict[str, dict[str, Any]],
    side: str,
    abbrev: str,
) -> dict[str, Any]:
    """Resolve an EntityPuck player_id/track_id string to full actor metadata."""
    cands = [raw_id]
    if raw_id.isdigit():
        cands.append(f"p_{raw_id}")
    elif raw_id.startswith("p_"):
        cands.append(raw_id[2:])
    elif raw_id.startswith(f"trk{seg_id}_"):
        tid_s = raw_id.split("_", 1)[1]
        cands.extend([f"t_{tid_s}", f"trk{tid_s}"])
    elif raw_id.startswith("trk"):
        tid_s = raw_id[3:]
        cands.append(f"t_{tid_s}")

    m = None
    for k in cands:
        if k in meta_by_eid:
            m = meta_by_eid[k]
            break
    if m is None:
        pid = int(raw_id) if raw_id.isdigit() else None
        eid = f"p_{pid}" if pid is not None else raw_id
        return {
            "entity_id": eid,
            "player_id": pid,
            "name": None,
            "sweater": None,
            "team": abbrev,
            "team_side": side,
            "is_goalie": False,
        }
    return {
        "entity_id": m.get("entity_id") or raw_id,
        "player_id": m.get("player_id"),
        "name": m.get("name"),
        "sweater": m.get("sweater"),
        "team": m.get("team") or abbrev,
        "team_side": m.get("team_side") or side,
        "is_goalie": bool(m.get("is_goalie")),
    }


def _extract_neural_segment_passes(
    seg_id: int,
    ep_doc: dict[str, Any],
    tracks_doc: dict[str, Any],
    poss_players: dict[str, dict[str, Any]],
    clock: Any,
    game: GamePeriods,
    situations: list[tuple[float, str]],
    *,
    dead_clock_gating: bool = False,
) -> list[dict[str, Any]]:
    """Convert Stage 5 neural segment passes (AllPassRefiner or PassPointerHead) into the ledger schema."""
    raw_passes = ep_doc.get("passes")
    if not isinstance(raw_passes, list) or not raw_passes:
        return []
    gate_clock = bool(dead_clock_gating and getattr(clock, "live_clock_state", None) is not None)

    ep_prov = ep_doc.get("provenance") if isinstance(ep_doc.get("provenance"), dict) else {}
    seg_decoder = str(
        ep_prov.get("pass_decoder")
        or (ep_prov.get("all_pass_head_version") if ep_prov.get("all_pass_head") else "pointer")
        or "pointer"
    )
    if seg_decoder == "none":
        seg_decoder = "pointer"

    _indexed_xy, meta_by_eid = _build_track_lookup(tracks_doc, poss_players)
    # Also index meta_by_eid by bare numeric player_id and trk{seg}_{tid}
    for tr in tracks_doc.get("tracks") or []:
        tid = tr.get("track_id")
        ident = tr.get("identity") or {}
        pid = ident.get("player_id")
        eid = f"p_{pid}" if pid is not None else (f"t_{tid}" if tid is not None else None)
        if eid and eid in meta_by_eid:
            if pid is not None:
                meta_by_eid.setdefault(str(pid), meta_by_eid[eid])
            if tid is not None:
                meta_by_eid.setdefault(f"trk{seg_id}_{tid}", meta_by_eid[eid])
                meta_by_eid.setdefault(f"trk{tid}", meta_by_eid[eid])

    out: list[dict[str, Any]] = []
    for p in raw_passes:
        side = str(p.get("team") or "")
        if side not in ("home", "away"):
            continue
        t_rel = float(p["t_release"])
        t_rec = float(p["t_receive"])
        if gate_clock:
            ri_rel = _live_run_id(clock, t_rel, tail_grace_sec=0.0)
            ri_rec = _live_run_id(clock, t_rec, tail_grace_sec=DEAD_CLOCK_TAIL_GRACE_SEC)
            if ri_rel is None or ri_rec != ri_rel:
                continue
        flight_s = float(p.get("flight_s") if p.get("flight_s") is not None else (t_rec - t_rel))
        if not (0.05 - 1e-6 <= flight_s <= 3.5 + 1e-6):
            continue

        ox_xy = p.get("origin_player_xy")
        dx_xy = p.get("dest_player_xy")
        if not ox_xy or not dx_xy or len(ox_xy) < 2 or len(dx_xy) < 2:
            continue
        pla = (float(ox_xy[0]), float(ox_xy[1]))
        plb = (float(dx_xy[0]), float(dx_xy[1]))
        dist_in = math.hypot(plb[0] - pla[0], plb[1] - pla[1])
        if dist_in < 60.0:
            continue
        speed_in_s = dist_in / max(flight_s, STEP_S)
        if speed_in_s > PASS_MAX_SPEED_IN_S:
            continue

        located = clock.lookup(t_rel)
        if located is None:
            located = clock.lookup(t_rec)
        if located is None:
            continue
        game_sec, period = located
        if not game.is_countable(period):
            continue
        defended = game.side_defended_by(period, side)
        if defended not in ("left", "right"):
            continue

        oz_origin = _zone_for_team(pla[0], defended)
        oz_dest = _zone_for_team(plb[0], defended)
        fwd_in = (plb[0] - pla[0]) if defended == "left" else (pla[0] - plb[0])
        dy_in = abs(plb[1] - pla[1])

        is_oz_pass = oz_origin == "O" and oz_dest == "O"
        crosses_rr = is_oz_pass and ((pla[1] - CENTER_Y_IN) * (plb[1] - CENTER_Y_IN) < 0)
        is_cross_ice = bool(crosses_rr or dy_in >= CROSS_ICE_DY_IN)
        is_breakout = oz_origin == "D" and oz_dest in ("N", "O")
        is_entry_pass = oz_origin in ("D", "N") and oz_dest == "O"
        is_d_to_d = oz_origin == "D" and oz_dest == "D"
        to_slot = _in_attacking_slot(plb[0], plb[1], defended)
        is_stretch = dist_in >= STRETCH_DIST_IN and fwd_in >= STRETCH_FWD_IN
        recv_hold_s = float(p.get("receiver_hold_s") or STEP_S)
        is_one_touch = bool(p.get("is_one_timer_recv")) if "is_one_timer_recv" in p else (recv_hold_s <= ONE_TOUCH_MAX_HOLD_S + 1e-6)

        ox_ft, oy_ft = rink_in_to_pbp_ft(pla[0], pla[1])
        dx_ft, dy_ft = rink_in_to_pbp_ft(plb[0], plb[1])
        abbrev = _team_abbrev(game, side)
        strength = _strength_scope(situations, float(game_sec), side)

        passer_actor = _lookup_actor_meta(str(p.get("passer_id") or ""), seg_id, meta_by_eid, side, abbrev)
        receiver_actor = _lookup_actor_meta(str(p.get("receiver_id") or ""), seg_id, meta_by_eid, side, abbrev)
        if (
            passer_actor.get("player_id") is not None
            and passer_actor.get("player_id") == receiver_actor.get("player_id")
        ):
            continue

        conf = round(float(p.get("pass_prob") or 0.0), 4)
        row = {
            "pass_id": f"{game.game_id}:seg{seg_id:04d}:{len(out)}",
            "segment": int(seg_id),
            "period": int(period),
            "game_time_sec": round(float(game_sec), 3),
            "video_time_sec": round(t_rel, 3),
            "t_release_video": round(t_rel, 3),
            "t_receive_video": round(t_rec, 3),
            "flight_s": round(flight_s, 3),
            "team_side": side,
            "team": abbrev,
            "strength_scope": strength,
            "passer": passer_actor,
            "receiver": receiver_actor,
            "origin_xy_in": [round(pla[0], 1), round(pla[1], 1)],
            "dest_xy_in": [round(plb[0], 1), round(plb[1], 1)],
            "origin_xy_ft": [round(ox_ft, 1), round(oy_ft, 1)],
            "dest_xy_ft": [round(dx_ft, 1), round(dy_ft, 1)],
            "origin_zone": oz_origin,
            "dest_zone": oz_dest,
            "dist_ft": round(dist_in / 12.0, 1),
            "lateral_dy_ft": round(dy_in / 12.0, 1),
            "forward_dx_ft": round(fwd_in / 12.0, 1),
            "speed_mph": round(speed_in_s * IN_PER_S_TO_MPH, 1),
            "receiver_hold_s": round(recv_hold_s, 3),
            "is_breakout": is_breakout,
            "is_zone_entry_pass": is_entry_pass,
            "is_d_to_d": is_d_to_d,
            "is_oz_pass": is_oz_pass,
            "crosses_royal_road": crosses_rr,
            "is_cross_ice": is_cross_ice,
            "to_slot": to_slot,
            "is_stretch_pass": is_stretch,
            "is_one_touch_recv": is_one_touch,
            "confidence": conf,
            "passer_mass": round(float(p.get("passer_mass") or 0.0), 4),
            "pointer_peak_prob": round(float(p.get("pointer_peak_prob") or 0.0), 4),
            "decoder": seg_decoder,
        }
        if p.get("refiner_slot_prob") is not None:
            row["refiner_slot_prob"] = round(float(p["refiner_slot_prob"]), 4)
        if p.get("refiner_bin_prob") is not None:
            row["refiner_bin_prob"] = round(float(p["refiner_bin_prob"]), 4)
        out.append(row)
    return out


def _summarize_team(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "passes": 0,
            "breakout": 0,
            "zone_entry": 0,
            "oz": 0,
            "royal_road": 0,
            "cross_ice": 0,
            "to_slot": 0,
            "stretch": 0,
            "one_touch_recv": 0,
            "avg_dist_ft": None,
            "avg_speed_mph": None,
        }
    return {
        "passes": n,
        "breakout": sum(1 for r in rows if r["is_breakout"]),
        "zone_entry": sum(1 for r in rows if r["is_zone_entry_pass"]),
        "oz": sum(1 for r in rows if r["is_oz_pass"]),
        "royal_road": sum(1 for r in rows if r["crosses_royal_road"]),
        "cross_ice": sum(1 for r in rows if r["is_cross_ice"]),
        "to_slot": sum(1 for r in rows if r["to_slot"]),
        "stretch": sum(1 for r in rows if r["is_stretch_pass"]),
        "one_touch_recv": sum(1 for r in rows if r["is_one_touch_recv"]),
        "avg_dist_ft": round(sum(r["dist_ft"] for r in rows) / n, 1),
        "avg_speed_mph": round(sum(r["speed_mph"] for r in rows) / n, 1),
    }


def _summarize_players(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    acc: dict[str, dict[str, Any]] = {}

    def _slot(actor: dict[str, Any]) -> dict[str, Any] | None:
        pid = actor.get("player_id")
        if pid is None:
            return None
        key = str(pid)
        if key not in acc:
            acc[key] = {
                "player_id": pid,
                "name": actor.get("name"),
                "sweater": actor.get("sweater"),
                "team": actor.get("team"),
                "team_side": actor.get("team_side"),
                "passes_made": 0,
                "passes_received": 0,
                "passes_made_5v5": 0,
                "passes_received_5v5": 0,
                "breakout_passes": 0,
                "entry_passes": 0,
                "oz_passes": 0,
                "royal_road_passes": 0,
                "cross_ice_passes": 0,
                "slot_passes": 0,
                "stretch_passes": 0,
                "one_touch_setups": 0,
                "slot_receptions": 0,
            }
        return acc[key]

    for r in rows:
        is_5v5 = r["strength_scope"] == "5v5"
        ps = _slot(r["passer"])
        if ps is not None:
            ps["passes_made"] += 1
            if is_5v5:
                ps["passes_made_5v5"] += 1
            if r["is_breakout"]:
                ps["breakout_passes"] += 1
            if r["is_zone_entry_pass"]:
                ps["entry_passes"] += 1
            if r["is_oz_pass"]:
                ps["oz_passes"] += 1
            if r["crosses_royal_road"]:
                ps["royal_road_passes"] += 1
            if r["is_cross_ice"]:
                ps["cross_ice_passes"] += 1
            if r["to_slot"]:
                ps["slot_passes"] += 1
            if r["is_stretch_pass"]:
                ps["stretch_passes"] += 1
            if r["is_one_touch_recv"]:
                ps["one_touch_setups"] += 1

        rc = _slot(r["receiver"])
        if rc is not None:
            rc["passes_received"] += 1
            if is_5v5:
                rc["passes_received_5v5"] += 1
            if r["to_slot"]:
                rc["slot_receptions"] += 1

    return sorted(acc.values(), key=lambda x: (-x["passes_made"], -x["passes_received"], str(x["player_id"])))


def build_game_passes(
    game_id: str,
    season_start: int,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
    *,
    game_dir: Path | None = None,
    game_db: Path | None = None,
    use_neural_passes: bool = True,
    dead_clock_gating: bool | None = None,
) -> dict[str, Any]:
    """Build the full-game completed pass ledger from Stage 5 EntityPuck outputs.

    Uses neural pointer-decoded segment passes by default (``use_neural_passes=True``),
    automatically falling back to the ownership-stint heuristic on legacy segments
    that lack a ``"passes"`` list. Pass ``use_neural_passes=False`` (or
    ``--no-neural-passes``) for explicit rollback.
    """
    gate_dead_clock = dead_clock_pass_gating_enabled(dead_clock_gating)
    gdir = Path(game_dir) if game_dir else identity_game_dir(game_id, season_start, base_directory)
    ep_dir = gdir / "entity_puck"
    tracks_dir = gdir / "tracks"
    poss_path = gdir / "metrics" / "game_possession.json"

    if not ep_dir.is_dir():
        raise FileNotFoundError(f"missing entity_puck segment directory: {ep_dir}")

    pbp = load_play_by_play(game_id, season_start, base_directory)
    game = GamePeriods.from_play_by_play(pbp)
    _stops, situations, _faceoffs = _pbp_semantics(pbp, game)
    clock = build_game_clock(gdir, game, game_db=game_db)

    poss_doc = read_json(poss_path) if poss_path.is_file() else {}
    ep_meta = (poss_doc.get("entity_puck") or {}) if isinstance(poss_doc, dict) else {}
    poss_players: dict[str, dict[str, Any]] = {}
    for pl in (poss_doc.get("players") or []) if isinstance(poss_doc, dict) else []:
        eid = str(pl.get("entity_id") or "")
        if eid:
            poss_players[eid] = pl

    ep_files = sorted(ep_dir.glob(f"{game_id}_seg*.json"))
    all_passes: list[dict[str, Any]] = []
    seg_prov: dict[str, Any] = {}
    segments_scanned = 0
    neural_segments = 0
    refined_segments = 0
    pointer_segments = 0
    heuristic_segments = 0

    for ep_path in ep_files:
        ep_doc = read_json(ep_path)
        if not isinstance(ep_doc, dict):
            continue
        if not seg_prov and isinstance(ep_doc.get("provenance"), dict):
            seg_prov = dict(ep_doc["provenance"])
        seg_id = int(ep_doc.get("segment") if ep_doc.get("segment") is not None
                     else ep_path.stem.rsplit("_seg", 1)[-1])
        t_path = tracks_dir / f"{game_id}_seg{seg_id:04d}.tracks.json"
        tracks_doc = read_json(t_path) if t_path.is_file() else {}
        if use_neural_passes and "passes" in ep_doc and isinstance(ep_doc.get("passes"), list):
            seg_passes = _extract_neural_segment_passes(
                seg_id,
                ep_doc,
                tracks_doc if isinstance(tracks_doc, dict) else {},
                poss_players,
                clock,
                game,
                situations,
                dead_clock_gating=gate_dead_clock,
            )
            neural_segments += 1
            ep_p = ep_doc.get("provenance") if isinstance(ep_doc.get("provenance"), dict) else {}
            if bool(ep_p.get("all_pass_head")) or str(ep_p.get("pass_decoder") or "").startswith("all_pass"):
                refined_segments += 1
            else:
                pointer_segments += 1
        else:
            seg_passes = _extract_segment_passes(
                seg_id,
                ep_doc,
                tracks_doc if isinstance(tracks_doc, dict) else {},
                poss_players,
                clock,
                game,
                situations,
                dead_clock_gating=gate_dead_clock,
            )
            heuristic_segments += 1
        all_passes.extend(seg_passes)
        segments_scanned += 1

    all_passes.sort(key=lambda r: (r["game_time_sec"], r["video_time_sec"]))
    for i, row in enumerate(all_passes):
        row["pass_index"] = i

    by_team_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_team_5v5: dict[str, list[dict[str, Any]]] = defaultdict(list)
    zone_trans = Counter()
    for r in all_passes:
        by_team_all[r["team"]].append(r)
        if r["strength_scope"] == "5v5":
            by_team_5v5[r["team"]].append(r)
        zone_trans[f"{r['origin_zone']}->{r['dest_zone']}"] += 1

    all_pass_ver = seg_prov.get("all_pass_head_version") or ep_meta.get("all_pass_head_version")
    all_pass_sha = seg_prov.get("all_pass_head_sha256") or ep_meta.get("all_pass_head_sha256")
    if use_neural_passes and refined_segments > 0:
        base_ver = str(all_pass_ver or "all_pass_v002")
        decoder_mode = (
            base_ver if (pointer_segments == 0 and heuristic_segments == 0) else f"{base_ver}_with_fallback"
        )
    elif use_neural_passes and (pointer_segments > 0 or segments_scanned == 0):
        decoder_mode = "pointer" if heuristic_segments == 0 else "pointer_with_fallback"
    else:
        decoder_mode = "heuristic"

    if not use_neural_passes or decoder_mode == "heuristic":
        decoder_params = None
    elif refined_segments > 0:
        decoder_params = {
            "pass_thresh": DEFAULT_ALL_PASS_HEAD_CFG.pass_thresh,
            "pass_thresh_rec_only": DEFAULT_ALL_PASS_HEAD_CFG.pass_thresh_rec_only,
            "ptr_weight": DEFAULT_ALL_PASS_HEAD_CFG.ptr_weight,
            "binary_blend": DEFAULT_ALL_PASS_HEAD_CFG.binary_blend,
            "own_thresh": DEFAULT_ALL_PASS_PROP_CFG.own_thresh,
            "ctrl_thresh": DEFAULT_ALL_PASS_PROP_CFG.ctrl_thresh,
            "rec_peak_thresh": DEFAULT_ALL_PASS_PROP_CFG.rec_peak_thresh,
            "nms_tol_s": DEFAULT_ALL_PASS_HEAD_CFG.nms_tol_s,
            "nms_same_recv_s": DEFAULT_ALL_PASS_HEAD_CFG.nms_same_recv_s,
        }
    else:
        decoder_params = {
            "tau_pass": DEFAULT_ALL_PASS_CFG.tau_pass,
            "tau_pass_rec_only": DEFAULT_ALL_PASS_CFG.tau_pass_rec_only,
            "own_thresh": DEFAULT_ALL_PASS_CFG.own_thresh,
            "rec_peak_thresh": DEFAULT_ALL_PASS_CFG.rec_peak_thresh,
            "nms_tol_s": DEFAULT_ALL_PASS_CFG.nms_tol_s,
            "nms_same_recv_s": DEFAULT_ALL_PASS_CFG.nms_same_recv_s,
        }

    prov = {
        "model_version": seg_prov.get("model_version") or ep_meta.get("version"),
        "model_sha256": seg_prov.get("model_sha256") or ep_meta.get("model_sha256"),
        "visual": bool(seg_prov.get("visual") if "visual" in seg_prov else ep_meta.get("visual")),
        "possession_contract": poss_doc.get("contract") if isinstance(poss_doc, dict) else None,
        "segments_scanned": segments_scanned,
        "decoder": decoder_mode,
        "use_neural_passes": bool(use_neural_passes),
        "all_pass_head": bool(refined_segments > 0),
        "all_pass_head_version": all_pass_ver if refined_segments > 0 else None,
        "all_pass_head_sha256": all_pass_sha if refined_segments > 0 else None,
        "neural_segments": neural_segments,
        "refined_segments": refined_segments,
        "pointer_segments": pointer_segments,
        "heuristic_segments": heuristic_segments,
        "decoder_params": decoder_params,
    }

    named_passer = sum(1 for r in all_passes if r["passer"].get("player_id") is not None)
    named_receiver = sum(1 for r in all_passes if r["receiver"].get("player_id") is not None)
    n_tot = len(all_passes)

    return {
        "contract": GAME_PASSES_CONTRACT,
        "game_id": str(game_id),
        "season_start": int(season_start),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "teams": {"home": game.home_abbrev, "away": game.away_abbrev},
        "provenance": prov,
        "summary": {
            "n_passes": n_tot,
            "n_passes_5v5": sum(1 for r in all_passes if r["strength_scope"] == "5v5"),
            "n_breakout": sum(1 for r in all_passes if r["is_breakout"]),
            "n_zone_entry": sum(1 for r in all_passes if r["is_zone_entry_pass"]),
            "n_oz": sum(1 for r in all_passes if r["is_oz_pass"]),
            "n_royal_road": sum(1 for r in all_passes if r["crosses_royal_road"]),
            "n_cross_ice": sum(1 for r in all_passes if r["is_cross_ice"]),
            "n_to_slot": sum(1 for r in all_passes if r["to_slot"]),
            "n_stretch": sum(1 for r in all_passes if r["is_stretch_pass"]),
            "n_one_touch_recv": sum(1 for r in all_passes if r["is_one_touch_recv"]),
            "named_passer_frac": round(named_passer / n_tot, 4) if n_tot else 0.0,
            "named_receiver_frac": round(named_receiver / n_tot, 4) if n_tot else 0.0,
            "zone_transitions": dict(sorted(zone_trans.items())),
        },
        "by_team_all": {
            abbr: _summarize_team(by_team_all.get(abbr, []))
            for abbr in (game.home_abbrev, game.away_abbrev)
        },
        "by_team_5v5": {
            abbr: _summarize_team(by_team_5v5.get(abbr, []))
            for abbr in (game.home_abbrev, game.away_abbrev)
        },
        "players": _summarize_players(all_passes),
        "passes": all_passes,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game-id", required=True)
    ap.add_argument("--season-start", type=int, default=None)
    ap.add_argument("--base-directory", default=str(t_config.DEFAULT_BASE_DIRECTORY))
    ap.add_argument("--game-dir", default=None)
    ap.add_argument("--game-db", default=None)
    ap.add_argument(
        "--neural-passes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use Stage 5 neural pointer-decoded segment passes (production default; "
             "--no-neural-passes rolls back to ownership-stint heuristic)",
    )
    ap.add_argument(
        "--dead-clock-gating",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="gate confirmed dead-clock heads, tails, and internal stoppage gaps "
             "(defaults to HOCKEYVISION_DEAD_CLOCK_GATING / DEFAULT_DEAD_CLOCK_PASS_GATING; "
             "--no-dead-clock-gating rolls back bit-identically)",
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    season = args.season_start or season_start_from_game_id(args.game_id)
    gdir = Path(args.game_dir) if args.game_dir else identity_game_dir(
        args.game_id, season, args.base_directory
    )
    payload = build_game_passes(
        args.game_id,
        season,
        args.base_directory,
        game_dir=gdir,
        game_db=Path(args.game_db) if args.game_db else None,
        use_neural_passes=args.neural_passes,
        dead_clock_gating=args.dead_clock_gating,
    )
    out_path = Path(args.out) if args.out else (gdir / "metrics" / "game_passes.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_path, payload)
    s = payload["summary"]
    print(
        f"[game_passes] {args.game_id}: {s['n_passes']} passes ({s['n_passes_5v5']} at 5v5) | "
        f"breakout={s['n_breakout']} entry={s['n_zone_entry']} OZ={s['n_oz']} "
        f"RR={s['n_royal_road']} slot={s['n_to_slot']} | "
        f"named passer={100*s['named_passer_frac']:.1f}% recv={100*s['named_receiver_frac']:.1f}%"
    )
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
