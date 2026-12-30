"""EntityPuck-powered zone-entry and zone-exit crossing, typing, and actor attribution.

Consumes the full-game EntityPuck products (30 Hz ``puck_retracked/``, continuous
10 Hz ``entity_puck/``, and ``metrics/game_possession.json``) to provide:

- Hybrid blue-line crossing claims: 30 Hz ``puck_retracked`` primary claims
  supplemented by continuous 10 Hz ``entity_puck`` crossings inside tracker-silent
  gaps (with tracked-puck contradiction gating and spatial hysteresis).
- Strict post-line ownership typing: distinguishes carries (player retains control
  strictly past the blue line), controlled pass-ins / pass-outs, dumps / clears,
  and deep chips (via continuous 6 s forward depth).
- Player actor attribution (carrier, passer, dumper, or clearer) and causal-team
  verification (separating attacking entries from defensive self-entries and
  defending exits from attacker pull-backs).
"""

from __future__ import annotations

from collections import Counter
import math
import os
from pathlib import Path
from typing import Any

from deephockeyvision.alignment.temporal.data_models import read_json
from deephockeyvision.events import camera_claims as _cc
from deephockeyvision.events.entry_policy import apply_policy, production_policy
from deephockeyvision.events.exit_depth import depth_out
from deephockeyvision.events.exit_policy import (
    CAMERA_SPEED_GATE_IN_S,
    OUTWARD_CONTRADICTION_WINDOW_S,
    camera_outward_speed,
    exit_claims,
    production_exit_recipe,
)
from deephockeyvision.events.production_puck import ProdPuck, crossing_candidates
from deephockeyvision.events.zone_geometry import BLUE_LEFT, BLUE_RIGHT

# Production default (promoted 2026-12-12) for pass-aware exit & entry ownership
# typing and passer actor attribution. Set HOCKEYVISION_PASS_AWARE_TRANSITIONS=0
# (or pass --no-pass-aware) to roll back to legacy crossing ownership typing.
DEFAULT_PASS_AWARE_TRANSITIONS = True

# Transition attribution & crossing-alignment v2 (promoted 2026-12-15, Tier A
# auto-promote; full-game-only exempt for production_goal_run).
# Set HOCKEYVISION_TRANSITION_ATTRIBUTION_V2=0 (or --no-transition-v2) to roll back.
# Fixes:
#   1. Exit cam_mode="none" truthiness bug (restores 10 Hz entity_puck exits before
#      properly gated500 camera fallback).
#   2. 10 Hz crossing-time alignment + outward-progress breakout pass envelope
#      (half-wall/top-of-circle receptions up to 340 in inside BL, >=60 in outward).
#   3. Contested-clear defending actor recovery (when opponent briefly deflects pre-line).
#   4. Entry wrong-team opponent actor veto, recent 10 Hz touch & pre-line pass-tip
#      receiver attribution, own-D-zone (>600 in) dump-actor guard, and phantom
#      never-left-OZ jitter suppression.
DEFAULT_TRANSITION_ATTRIBUTION_V2 = True

# Transition typing, recall & attribution v3 (full-game-only exempt for
# production_goal_run; goal clips do not emit puck_zone_entries/exits.json).
# Set HOCKEYVISION_TRANSITION_TYPING_V3=0 (or pass --no-transition-v3) to roll
# back bit-identically to transition_v2.
# Fixes:
#   1. Entries: symmetric cross-line pass-in ownership & passer attribution
#      (strict pre-line carry span guard, cross-line pass-in & stint-handoff
#      passer credit with stretch-pass envelope and opponent-free self-chip
#      recovery, plus post-line retained-possession gate for brief dump spans).
#   2. Exits (recall): short non-broadcast/camera-gate gap bridging (<= 6.0 s,
#      >= 60 in pre/post depth) in 10 Hz crossing detection, latest-sample
#      tracked-puck contradiction check, and relaxed 1.0 s faceoff adjacency
#      veto on 10 Hz exits (preserving DZ faceoff breakouts).
#   3. Exits (typing & actor): enable stint-handoff breakout-pass fallback on
#      modern segments with outward progression, dual-confirmed neural breakout
#      pass probability gate, post-line retained-possession gate for controlled
#      exits (carry/fwd_kept -> fwd_lost on immediate turnovers), and contested-
#      clear defending actor recovery when opponent intercepts at the blue line.
DEFAULT_TRANSITION_TYPING_V3 = True

ENTITY_ENTRY_MIN_PRE_IN = 24.0
ENTITY_ENTRY_MIN_POST_IN = 36.0
ENTITY_ENTRY_DEBOUNCE_S = 2.5
ENTITY_EXIT_MIN_PRE_IN = 24.0
ENTITY_EXIT_MIN_POST_IN = 36.0
ENTITY_EXIT_DEBOUNCE_S = 3.0
ENTITY_EXIT_GAP_BRIDGE_MAX_S = 6.0
ENTITY_EXIT_GAP_MIN_DEPTH_IN = 60.0
ENTITY_EXIT_GAP_CLEAR_MAX_S = 3.5
ENTITY_EXIT_GAP_CLEAR_MAX_POST_OUT_IN = 600.0
ENTITY_EXIT_FACEOFF_VETO_V3_S = 1.0
CARRY_MAX_SPEED_IN_S = 520.0
PASS_IN_MAX_DT_S = 0.75
PASS_IN_MAX_DT_V3_S = 1.10
SELF_CHIP_MAX_DT_V3_S = 1.0
ENTRY_SPAN_PRE_V3_S = 0.05
ENTRY_RETAIN_MIN_S = 0.50
CROSS_PASS_ENTRY_MIN_PROB_V3 = 0.45
CROSS_PASS_ENTRY_MAX_REC_V3_S = 1.25
PASS_OUT_MAX_DT_S = 0.75
PASS_OUT_MAX_FLIGHT_S = 1.75
EXIT_SPAN_PRE_S = 0.15
CROSS_PASS_EXIT_MIN_PROB = 0.45
CROSS_PASS_ENTRY_MIN_PROB = 0.50
NEAR_BL_PASS_PRE_S = 0.90
NEAR_BL_PASS_MAX_DEPTH_IN = 120.0
NEAR_BL_PASS_MIN_PROB = 0.60
EXIT_BREAKOUT_PASS_PRE_S = 1.35
EXIT_BREAKOUT_PASS_MAX_DEPTH_IN = 340.0
EXIT_BREAKOUT_PASS_MIN_PROB = 0.65
EXIT_BREAKOUT_PASS_MIN_PROGRESS_IN = 60.0
EXIT_BREAKOUT_DUAL_NEAR_MIN_PROB_V3 = 0.38
EXIT_BREAKOUT_DUAL_DEEP_MIN_PROB_V3 = 0.42
EXIT_STINT_HANDOFF_PRE_V3_S = 1.25
EXIT_STINT_HANDOFF_MAX_DEPTH_V3_IN = 220.0
EXIT_RETAIN_WINDOW_S = 2.0
EXIT_RETAIN_MIN_S = 0.40
EXIT_RETAIN_OPP_FIRST_MIN_S = 0.45
EXIT_RETAIN_CONTESTED_MAX_S = 0.80
ENTRY_PASS_TIP_MIN_PROB = 0.38
ENTRY_PASS_TIP_MAX_OUTSIDE_IN = 360.0
ENTRY_PASS_TIP_MIN_PROGRESS_IN = 60.0
ENTRY_OWN_DZ_RELEASE_IN = 600.0
ENTRY_NEVER_LEFT_OZ_MIN_DEPTH_IN = 12.0
EXIT_OUTWARD_CONTRADICT_IN = 60.0


def use_pass_aware_transitions(explicit: bool | None = None) -> bool:
    """Resolve pass-aware transition typing gate (explicit arg > env > module default)."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("HOCKEYVISION_PASS_AWARE_TRANSITIONS")
    if raw is not None and raw.strip() != "":
        val = raw.strip().lower()
        if val in ("1", "true", "yes", "on"):
            return True
        if val in ("0", "false", "no", "off"):
            return False
    return bool(DEFAULT_PASS_AWARE_TRANSITIONS)


def use_transition_attribution_v2(explicit: bool | None = None) -> bool:
    """Resolve transition attribution v2 gate (explicit arg > env > module default)."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("HOCKEYVISION_TRANSITION_ATTRIBUTION_V2")
    if raw is not None and raw.strip() != "":
        val = raw.strip().lower()
        if val in ("1", "true", "yes", "on"):
            return True
        if val in ("0", "false", "no", "off"):
            return False
    return bool(DEFAULT_TRANSITION_ATTRIBUTION_V2)


def use_transition_typing_v3(explicit: bool | None = None) -> bool:
    """Resolve transition typing & exit recall v3 gate (explicit arg > env > module default)."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("HOCKEYVISION_TRANSITION_TYPING_V3")
    if raw is not None and raw.strip() != "":
        val = raw.strip().lower()
        if val in ("1", "true", "yes", "on"):
            return True
        if val in ("0", "false", "no", "off"):
            return False
    return bool(DEFAULT_TRANSITION_TYPING_V3)


class EntityPossessionIndex:
    """Fast per-segment lookup over ``metrics/game_possession.json``."""

    def __init__(self, game_poss: dict[str, Any]) -> None:
        self.game_poss = game_poss
        self.by_segment: dict[int, list[tuple[float, float, str, str | None]]] = {}
        for seg in game_poss.get("segments") or []:
            sid = int(seg["segment"])
            self.by_segment[sid] = [
                (float(s[0]), float(s[1]), str(s[2]), s[3])
                for s in (seg.get("states") or [])
            ]
        self.players_by_eid: dict[str, dict[str, Any]] = {}
        for pl in game_poss.get("players") or []:
            eid = str(pl.get("entity_id") or "")
            if eid:
                self.players_by_eid[eid] = pl

    @classmethod
    def load(cls, game_dir: Path) -> EntityPossessionIndex | None:
        path = Path(game_dir) / "metrics" / "game_possession.json"
        if not path.is_file():
            return None
        doc = read_json(path)
        if not (doc.get("entity_puck") or {}).get("used"):
            return None
        return cls(doc)

    @property
    def provenance(self) -> dict[str, Any]:
        ep = self.game_poss.get("entity_puck") or {}
        return {
            "possession_contract": self.game_poss.get("contract"),
            "model_version": ep.get("version"),
            "model_sha256": ep.get("model_sha256"),
            "visual": bool(ep.get("visual")),
            "traj3d": bool(ep.get("traj3d")),
            "control_turnover_head": bool(ep.get("control_turnover_head")),
        }

    def _lookup_player(self, eid: str | None) -> dict[str, Any] | None:
        if not eid:
            return None
        s = str(eid)
        pl = self.players_by_eid.get(s)
        if pl is not None:
            return pl
        if s.startswith("p_"):
            return self.players_by_eid.get(s[2:])
        if s.isdigit():
            return self.players_by_eid.get(f"p_{s}")
        return None

    def side_of(self, eid: str | None) -> str | None:
        pl = self._lookup_player(eid)
        return pl.get("team_side") if pl else None

    def actor_info(self, eid: str | None) -> dict[str, Any] | None:
        if not eid:
            return None
        pl = self._lookup_player(eid)
        if not pl:
            return {
                "entity_id": str(eid),
                "player_id": None,
                "name": None,
                "sweater": None,
                "team": None,
            }
        return {
            "entity_id": str(pl.get("entity_id") or eid),
            "player_id": pl.get("player_id"),
            "name": pl.get("name"),
            "sweater": pl.get("sweater"),
            "team": pl.get("team"),
        }


def load_entity_puck_segment(game_dir: Path, clip_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load 10 Hz frames and neural segment passes (if present) from ``entity_puck/<clip_id>.json``."""
    path = Path(game_dir) / "entity_puck" / f"{clip_id}.json"
    if not path.is_file():
        return [], []
    doc = read_json(path)
    frames = doc.get("frames") or []
    raw_passes = doc.get("passes")
    passes = raw_passes if isinstance(raw_passes, list) else []
    return frames, passes


def load_entity_puck_frames(game_dir: Path, clip_id: str) -> list[dict[str, Any]]:
    frames, _passes = load_entity_puck_segment(game_dir, clip_id)
    return frames


def load_retracked_puck(game_dir: Path, clip_id: str) -> dict[str, Any] | None:
    path = Path(game_dir) / "puck_retracked" / f"{clip_id}.puck.json"
    if not path.is_file():
        return None
    return read_json(path)


def ep_crossings_10hz(
    ep_frames: list[dict[str, Any]],
    side: str,
    *,
    direction: str,
    min_pre_in: float = ENTITY_ENTRY_MIN_PRE_IN,
    min_post_in: float = ENTITY_ENTRY_MIN_POST_IN,
    debounce_s: float = ENTITY_ENTRY_DEBOUNCE_S,
    max_gap_bridge_s: float = 0.6,
    gap_min_pre_in: float = ENTITY_EXIT_GAP_MIN_DEPTH_IN,
    gap_min_post_in: float = ENTITY_EXIT_GAP_MIN_DEPTH_IN,
) -> list[dict[str, Any]]:
    """Detect clean blue-line crossings on continuous 10 Hz ``entity_puck`` XY.

    When ``max_gap_bridge_s > 0.6``, also bridges brief non-broadcast or
    camera-gate gaps up to ``max_gap_bridge_s`` seconds when the bracketing
    points are deeply inside and deeply outside the blue line
    (``>= gap_min_pre_in`` / ``>= gap_min_post_in``).
    """
    pts: list[tuple[float, float, float, float]] = []
    for f in ep_frames:
        if f.get("non_broadcast"):
            continue
        x, y = f.get("x"), f.get("y")
        if x is None or y is None:
            continue
        pts.append((float(f["t"]), float(x), float(y), float(f.get("prob") or 0.0)))
    if len(pts) < 4:
        return []

    bl = BLUE_LEFT if side == "left" else BLUE_RIGHT

    def _in_zone(x: float) -> bool:
        return (x < bl) if side == "left" else (x > bl)

    def _depth(x: float) -> float:
        return (bl - x) if side == "left" else (x - bl)

    crossings: list[dict[str, Any]] = []
    last_t = -1e9
    for i in range(1, len(pts)):
        t0, x0, _, _ = pts[i - 1]
        t1, x1, _, _ = pts[i]
        dt = t1 - t0
        if dt > max_gap_bridge_s:
            continue
        in0, in1 = _in_zone(x0), _in_zone(x1)
        if direction == "entry" and not ((not in0) and in1):
            continue
        if direction == "exit" and not (in0 and (not in1)):
            continue
        is_gap = dt > 0.6
        if is_gap:
            d0, d1 = _depth(x0), _depth(x1)
            if direction == "entry":
                if not (d0 <= -gap_min_pre_in and d1 >= gap_min_post_in):
                    continue
            else:
                if not (d0 >= gap_min_pre_in and d1 <= -gap_min_post_in):
                    continue
        frac = (bl - x0) / (x1 - x0) if abs(x1 - x0) > 1e-6 else 0.5
        tc = t0 + max(0.0, min(1.0, frac)) * dt
        if tc - last_t < debounce_s:
            continue
        if not is_gap:
            pre = [_depth(x) for t, x, _, _ in pts if tc - 1.5 <= t <= tc]
            post = [_depth(x) for t, x, _, _ in pts if tc <= t <= tc + 1.5]
            if not pre or not post:
                continue
            if direction == "entry":
                if min(pre) > -min_pre_in or max(post) < min_post_in:
                    continue
            else:
                if max(pre) < min_pre_in or min(post) > -min_post_in:
                    continue
        last_t = tc
        crossings.append({"t": tc, "side": side})
    return crossings


def entity_entry_claims(
    retrack_doc: dict[str, Any] | None,
    ep_frames: list[dict[str, Any]],
    *,
    policy=None,
    camera_payload: dict[str, Any] | None = None,
    transition_v2: bool | None = None,
    transition_v3: bool | None = None,
) -> list[dict[str, Any]]:
    """Hybrid entry claims: 30 Hz ``puck_retracked`` + 10 Hz ``entity_puck`` gap-fill."""
    v2 = use_transition_attribution_v2(transition_v2)
    _ = transition_v3  # reserved for claim-level parity; v3 keeps exact v2 entry claim boundaries
    policy = policy or production_policy()
    prod = ProdPuck(retrack_doc) if retrack_doc is not None else None
    tracked_tx = (
        [(t, xy[0]) for t, xy, st in zip(prod.t, prod.xy, prod.state) if st == "tracked"]
        if prod is not None else []
    )
    claims: list[dict[str, Any]] = []
    for side in ("left", "right"):
        puck_times: list[float] = []
        bl = BLUE_LEFT if side == "left" else BLUE_RIGHT
        if prod is not None:
            table = crossing_candidates(prod, side)
            for cand in apply_policy(table, policy):
                tv = float(cand["t"])
                if any(abs(tv - pt) < 2.0 for pt in puck_times):
                    continue
                if v2 and ep_frames:
                    # Suppress 1-frame retrack jitter phantoms where continuous 10 Hz XY
                    # stayed strictly inside the offensive zone throughout [-0.85, +0.15]s.
                    win = [
                        (bl - float(f["x"])) if side == "left" else (float(f["x"]) - bl)
                        for f in ep_frames
                        if not f.get("non_broadcast") and f.get("x") is not None
                        and tv - 0.85 <= float(f["t"]) <= tv + 0.15
                    ]
                    if len(win) >= 6 and min(win) >= ENTRY_NEVER_LEFT_OZ_MIN_DEPTH_IN:
                        continue
                puck_times.append(tv)
                claims.append({
                    "video_time_sec": tv,
                    "entered_side": side,
                    "source": "puck_retracked",
                    "type": "DK",
                    "actor": None,
                    "evidence": {
                        k: cand.get(k)
                        for k in (
                            "observation_gap_s",
                            "emit_dt_s",
                            "bridges_output_hole",
                            "cross_segment",
                            "implied_speed_in_s",
                            "bridge_seg_ok",
                        )
                    },
                })
        prior_times = list(puck_times)
        if ep_frames:
            for cr in ep_crossings_10hz(
                ep_frames,
                side,
                direction="entry",
                min_pre_in=ENTITY_ENTRY_MIN_PRE_IN,
                min_post_in=ENTITY_ENTRY_MIN_POST_IN,
                debounce_s=ENTITY_ENTRY_DEBOUNCE_S,
            ):
                tv = float(cr["t"])
                if any(abs(tv - pt) <= ENTITY_ENTRY_DEBOUNCE_S for pt in prior_times):
                    continue
                if tracked_tx and _cc.contradicted_by_puck(tv, tracked_tx, side):
                    continue
                prior_times.append(tv)
                claims.append({
                    "video_time_sec": tv,
                    "entered_side": side,
                    "source": "entity_puck_10hz",
                    "type": "DK",
                    "actor": None,
                    "evidence": {"puck_silent": True, "entity_puck_10hz": True},
                })
        elif policy.camera_source and camera_payload is not None:
            trace = _cc.target_trace(camera_payload)
            for t_video in _cc.suppress_near(_cc.camera_crossings(trace, side), puck_times):
                if tracked_tx and _cc.contradicted_by_puck(t_video, tracked_tx, side):
                    continue
                claims.append({
                    "video_time_sec": float(t_video),
                    "entered_side": side,
                    "source": "camera_lookat",
                    "type": "DK",
                    "actor": None,
                    "evidence": {"puck_silent": True},
                })
    claims.sort(key=lambda r: r["video_time_sec"])
    return claims


def entity_exit_claims(
    retrack_doc: dict[str, Any] | None,
    ep_frames: list[dict[str, Any]],
    *,
    recipe: dict[str, Any] | None = None,
    camera_payload: dict[str, Any] | None = None,
    track_frames: list[dict[str, Any]] = (),
    transition_v2: bool | None = None,
    transition_v3: bool | None = None,
) -> list[dict[str, Any]]:
    """Hybrid exit claims: 30 Hz ``puck_retracked`` + 10 Hz ``entity_puck`` gap-fill."""
    v2 = use_transition_attribution_v2(transition_v2)
    v3 = v2 and use_transition_typing_v3(transition_v3)
    recipe = recipe or production_exit_recipe()
    trace = _cc.target_trace(camera_payload) if camera_payload is not None else []
    prod = ProdPuck(retrack_doc) if retrack_doc is not None else None
    tracked_tx = (
        [(t, xy[0]) for t, xy, st in zip(prod.t, prod.xy, prod.state) if st == "tracked"]
        if prod is not None else []
    )
    claims: list[dict[str, Any]] = []
    for side in ("left", "right"):
        puck_times: list[float] = []
        if prod is not None:
            # v2 fixes the truthy string "none" bug that bypassed gated500 and let
            # ungated, delayed camera claims suppress accurate 10 Hz entity_puck exits.
            cam_mode = (None if ep_frames else recipe["camera_mode"]) if v2 else ("none" if ep_frames else recipe["camera_mode"])
            fused = exit_claims(
                prod, trace, side, 0.0, -1e9, 1e9,
                recipe["policy"], cam_mode, player_frames=track_frames,
            )
            last_t = None
            for tv, src in fused:
                if last_t is not None and tv - last_t < ENTITY_EXIT_DEBOUNCE_S:
                    continue
                last_t = tv
                puck_times.append(float(tv))
                claims.append({
                    "video_time_sec": float(tv),
                    "exited_side": side,
                    "source": "puck_retracked" if src != "camera" else "camera",
                })
        prior_times = list(puck_times)
        bl = BLUE_LEFT if side == "left" else BLUE_RIGHT
        for cr in ep_crossings_10hz(
            ep_frames,
            side,
            direction="exit",
            min_pre_in=ENTITY_EXIT_MIN_PRE_IN,
            min_post_in=ENTITY_EXIT_MIN_POST_IN,
            debounce_s=ENTITY_EXIT_DEBOUNCE_S,
            max_gap_bridge_s=(ENTITY_EXIT_GAP_BRIDGE_MAX_S if v3 else 0.6),
            gap_min_pre_in=ENTITY_EXIT_GAP_MIN_DEPTH_IN,
            gap_min_post_in=ENTITY_EXIT_GAP_MIN_DEPTH_IN,
        ):
            tv = float(cr["t"])
            if any(abs(tv - pt) <= ENTITY_EXIT_DEBOUNCE_S for pt in prior_times):
                continue
            contradicted = False
            if v3:
                # Forward-looking latest-sample contradiction (matches camera_claims.contradicted_by_puck):
                # a single early tracked glint does not refute an exit when later tracked samples
                # confirm the puck is clearly outside the blue line.
                last_tr: tuple[float, float] | None = None
                for tt, tx in tracked_tx:
                    if tv + 0.2 <= tt <= tv + 1.5:
                        if last_tr is None or tt > last_tr[0]:
                            last_tr = (tt, tx)
                if last_tr is not None:
                    dep_in = (bl - last_tr[1]) if side == "left" else (last_tr[1] - bl)
                    if dep_in >= EXIT_OUTWARD_CONTRADICT_IN:
                        contradicted = True
            else:
                for tt, tx in tracked_tx:
                    if tv + 0.2 <= tt <= tv + 1.5:
                        dep_in = (bl - tx) if side == "left" else (tx - bl)
                        if dep_in >= EXIT_OUTWARD_CONTRADICT_IN:
                            contradicted = True
                            break
            if contradicted:
                continue
            prior_times.append(tv)
            claims.append({
                "video_time_sec": tv,
                "exited_side": side,
                "source": "entity_puck_10hz",
            })
        if v2 and ep_frames and trace and recipe.get("camera_mode") == "gated500":
            # Tier-3 fallback: properly speed-gated camera claims only where BOTH
            # 30 Hz puck_retracked and 10 Hz entity_puck are silent (e.g. cutaways).
            for tv in _cc.suppress_near(_cc.camera_crossings(trace, side, direction="outward"), prior_times):
                if _cc.contradicted_by_puck(
                    tv, tracked_tx, side, direction="outward",
                    window_s=OUTWARD_CONTRADICTION_WINDOW_S,
                ):
                    continue
                if camera_outward_speed(trace, tv, side) < CAMERA_SPEED_GATE_IN_S:
                    continue
                if any(abs(tv - pt) <= ENTITY_EXIT_DEBOUNCE_S for pt in prior_times):
                    continue
                prior_times.append(float(tv))
                claims.append({
                    "video_time_sec": float(tv),
                    "exited_side": side,
                    "source": "camera",
                })
    claims.sort(key=lambda r: r["video_time_sec"])
    return claims


def _line_speed_10hz(ep_frames: list[dict[str, Any]], t_v: float) -> float | None:
    pts = [
        (float(f["t"]), float(f["x"]), float(f["y"]))
        for f in ep_frames
        if not f.get("non_broadcast") and f.get("x") is not None and abs(float(f["t"]) - t_v) <= 0.25
    ]
    if len(pts) < 2:
        return None
    dt = pts[-1][0] - pts[0][0]
    if dt < 0.05:
        return None
    return math.hypot(pts[-1][1] - pts[0][1], pts[-1][2] - pts[0][2]) / dt


def max_exit_depth_6s(
    retrack_doc: dict[str, Any] | None,
    ep_frames: list[dict[str, Any]],
    t_v: float,
    exited_side: str,
) -> float | None:
    """Maximum outward depth reached within ``[t_v, t_v + 6.0]`` across retracked + 10 Hz XY."""
    best: float | None = None
    if retrack_doc is not None:
        for f in retrack_doc.get("frames") or []:
            tt = float(f["t"])
            if t_v <= tt <= t_v + 6.0:
                d = depth_out(float(f["x"]), exited_side)
                if best is None or d > best:
                    best = d
    for f in ep_frames:
        if f.get("non_broadcast") or f.get("x") is None:
            continue
        tt = float(f["t"])
        if t_v <= tt <= t_v + 6.0:
            d = depth_out(float(f["x"]), exited_side)
            if best is None or d > best:
                best = d
    return best


def _frame_owner(f: dict[str, Any]) -> tuple[str | None, float]:
    if "ctrl_owner_id" in f:
        return f.get("ctrl_owner_id"), float(f.get("ctrl_owner_prob") or 0.0)
    return f.get("owner_id"), float(f.get("owner_prob") or 0.0)


def _classify_crossing_ownership(
    poss_idx: EntityPossessionIndex,
    seg_id: int,
    ep_frames: list[dict[str, Any]],
    t_v: float,
    expected_side: str,
    *,
    kind: str,
) -> dict[str, Any]:
    seg_states = poss_idx.by_segment.get(int(seg_id), [])
    opp_side = "away" if expected_side == "home" else "home"
    spd = _line_speed_10hz(ep_frames, t_v)

    spans_across_exp = [
        (t0, t1, pid)
        for t0, t1, st, pid in seg_states
        if st == "controlled" and pid and poss_idx.side_of(pid) == expected_side
        and t0 <= t_v + 0.15 and t1 >= t_v + 0.25
    ]

    pre_near = [
        f for f in ep_frames
        if not f.get("non_broadcast") and (t_v - 0.40 <= float(f["t"]) <= t_v + 0.05)
    ]
    post_near = [
        f for f in ep_frames
        if not f.get("non_broadcast") and (t_v + 0.05 <= float(f["t"]) <= t_v + 0.55)
    ]
    pre_exp: Counter = Counter()
    post_exp: Counter = Counter()
    for f in pre_near:
        oid, op = _frame_owner(f)
        if oid and op >= 0.45 and poss_idx.side_of(oid) == expected_side:
            pre_exp[str(oid)] += 1
    for f in post_near:
        oid, op = _frame_owner(f)
        if oid and op >= 0.45 and poss_idx.side_of(oid) == expected_side:
            post_exp[str(oid)] += 1

    same_across_pid = None
    for pid, n_post in post_exp.most_common():
        if n_post >= 2 and pre_exp.get(pid, 0) >= 1:
            same_across_pid = pid
            break
    strong_post_pid = None
    if post_exp:
        top_p, top_n = post_exp.most_common(1)[0]
        if top_n >= 3 and (spd is None or spd < CARRY_MAX_SPEED_IN_S):
            strong_post_pid = top_p

    pre_ctl = [
        (t0, t1, pid)
        for t0, t1, st, pid in seg_states
        if st == "controlled" and pid and t0 <= t_v + 0.15 and t1 >= t_v - 3.0
    ]
    last_pre_pid = None
    if pre_ctl:
        last_pre_pid = max(pre_ctl, key=lambda r: min(r[1], t_v + 0.15))[2]
    else:
        ep_pre = [
            f for f in ep_frames
            if not f.get("non_broadcast") and (t_v - 2.5 <= float(f["t"]) <= t_v + 0.10)
        ]
        for f in reversed(ep_pre):
            oid, op = _frame_owner(f)
            if oid and op >= 0.45:
                last_pre_pid = str(oid)
                break

    post_ctl = [
        (t0, t1, pid)
        for t0, t1, st, pid in seg_states
        if st == "controlled" and pid and t1 >= t_v + 0.30 and t0 <= t_v + 4.0
    ]
    first_post_pid = None
    first_post_dt = 99.0
    for t0, _t1, pid in sorted(post_ctl, key=lambda r: max(r[0], t_v)):
        first_post_pid = pid
        first_post_dt = max(0.0, t0 - t_v)
        break
    if first_post_pid is None:
        ep_post = [
            f for f in ep_frames
            if not f.get("non_broadcast") and (t_v + 0.15 <= float(f["t"]) <= t_v + 3.5)
        ]
        for idx_f in range(len(ep_post) - 1):
            o1, p1 = _frame_owner(ep_post[idx_f])
            o2, p2 = _frame_owner(ep_post[idx_f + 1])
            if o1 and o1 == o2 and p1 >= 0.45 and p2 >= 0.45:
                first_post_pid = str(o1)
                first_post_dt = float(ep_post[idx_f]["t"]) - t_v
                break

    pre_side = poss_idx.side_of(last_pre_pid)
    post_side = poss_idx.side_of(first_post_pid)
    is_strict_carry = bool(spans_across_exp or same_across_pid or strong_post_pid)
    carry_pid = (
        spans_across_exp[0][2] if spans_across_exp
        else (same_across_pid or strong_post_pid)
    )

    opp_spans_line = any(
        poss_idx.side_of(pid) == opp_side and t0 <= t_v + 0.15 and t1 >= t_v + 0.25
        for t0, t1, st, pid in seg_states if st == "controlled" and pid
    )
    opp_pre = any(
        poss_idx.side_of(pid) == opp_side and t0 <= t_v + 0.10 and t1 >= t_v - 1.5
        for t0, t1, st, pid in seg_states if st == "controlled" and pid
    )
    opp_post = any(
        poss_idx.side_of(pid) == opp_side and t0 <= t_v + 1.5 and t1 >= t_v + 0.20
        for t0, t1, st, pid in seg_states if st == "controlled" and pid
    )
    exp_any = any(
        poss_idx.side_of(pid) == expected_side and t0 <= t_v + 0.8 and t1 >= t_v - 1.5
        for t0, t1, st, pid in seg_states if st == "controlled" and pid
    )
    unambiguous_opposite = bool(opp_spans_line or (opp_pre and opp_post and not exp_any))

    if kind == "entry":
        if is_strict_carry:
            etype, actor_pid, conf = "C", carry_pid, "high"
        elif (
            pre_side == expected_side
            and post_side == expected_side
            and first_post_pid != last_pre_pid
            and first_post_dt <= PASS_IN_MAX_DT_S
        ):
            etype, actor_pid, conf = "C", first_post_pid, "med"
        elif pre_side == expected_side:
            etype = "D"
            actor_pid = last_pre_pid
            conf = "high" if (post_side != expected_side or first_post_dt > 0.9) else "med"
        else:
            etype = "D" if (pre_side is not None or post_side is not None) else "DK"
            actor_pid = (
                last_pre_pid if pre_side == expected_side
                else (first_post_pid if post_side == expected_side else last_pre_pid)
            )
            conf = "low"
        entering = (
            "attacking" if (pre_side == expected_side or is_strict_carry)
            else ("defending" if pre_side is not None else "unknown")
        )
        return {
            "type": etype,
            "confidence": conf,
            "entering_team": entering,
            "team_assignment": (
                "entity_puck_verified" if entering != "unknown" else "offensive_end_assumption_unverified"
            ),
            "unambiguous_self_entry": unambiguous_opposite,
            "actor": poss_idx.actor_info(actor_pid),
            "line_speed_in_s": round(spd, 1) if spd is not None else None,
        }

    if is_strict_carry:
        xtype, actor_pid, conf = "carry", carry_pid, "high"
    elif post_side == expected_side:
        if last_pre_pid and first_post_pid == last_pre_pid and first_post_dt <= 0.45:
            xtype = "carry"
        else:
            xtype = "fwd_kept"
        actor_pid = last_pre_pid if pre_side == expected_side else first_post_pid
        conf = "high" if pre_side == expected_side else "med"
    elif post_side is not None and post_side != expected_side:
        xtype = "fwd_lost"
        actor_pid = last_pre_pid if pre_side == expected_side else None
        conf = "high"
    else:
        xtype = "fwd_lost" if pre_side == expected_side else "DK"
        actor_pid = last_pre_pid if pre_side == expected_side else None
        conf = "low"
    anchor = (
        "defending" if (pre_side == expected_side or is_strict_carry)
        else ("attacking" if pre_side is not None else "unknown")
    )
    return {
        "type": xtype,
        "confidence": conf,
        "exiting_team_anchor": anchor,
        "unambiguous_pullback": unambiguous_opposite,
        "actor": poss_idx.actor_info(actor_pid),
        "line_speed_in_s": round(spd, 1) if spd is not None else None,
    }


def _inward_depth_from_x(x_in: float, zone_side: str | None) -> float | None:
    if zone_side not in ("left", "right"):
        return None
    bl = BLUE_LEFT if zone_side == "left" else BLUE_RIGHT
    return (bl - x_in) if zone_side == "left" else (x_in - bl)


def _inward_depth_at_t(
    ep_frames: list[dict[str, Any]],
    t_q: float,
    zone_side: str | None,
) -> float | None:
    if zone_side not in ("left", "right"):
        return None
    best_x: float | None = None
    best_dt = 0.25
    for f in ep_frames:
        if f.get("non_broadcast") or f.get("x") is None:
            continue
        dt = abs(float(f["t"]) - t_q)
        if dt < best_dt:
            best_dt = dt
            best_x = float(f["x"])
    return _inward_depth_from_x(best_x, zone_side) if best_x is not None else None


def _pass_inward_depth(xy: Any, zone_side: str | None) -> float | None:
    if zone_side not in ("left", "right") or not xy or len(xy) < 2:
        return None
    return _inward_depth_from_x(float(xy[0]), zone_side)


def _canonical_id(poss_idx: EntityPossessionIndex, eid: str | None) -> str | None:
    if not eid:
        return None
    pl = poss_idx._lookup_player(eid)
    if pl and pl.get("player_id") is not None:
        return f"pid:{pl['player_id']}"
    return str(eid)


def _nearest_ep_crossing(
    ep_frames: list[dict[str, Any]],
    t_v: float,
    zone_side: str | None,
    direction: str,
    max_dt: float = 0.45,
) -> float | None:
    """Nearest clean 10 Hz blue-line crossing within ``max_dt`` of ``t_v``."""
    if zone_side not in ("left", "right") or not ep_frames:
        return None
    bl = BLUE_LEFT if zone_side == "left" else BLUE_RIGHT
    pts = [
        (float(f["t"]), float(f["x"]))
        for f in ep_frames
        if not f.get("non_broadcast") and f.get("x") is not None
        and abs(float(f["t"]) - t_v) <= max_dt + 0.25
    ]
    best: float | None = None
    for i in range(1, len(pts)):
        t0, x0 = pts[i - 1]
        t1, x1 = pts[i]
        if t1 - t0 > 0.6:
            continue
        in0 = (x0 < bl) if zone_side == "left" else (x0 > bl)
        in1 = (x1 < bl) if zone_side == "left" else (x1 > bl)
        if direction == "entry" and not ((not in0) and in1):
            continue
        if direction == "exit" and not (in0 and (not in1)):
            continue
        frac = (bl - x0) / (x1 - x0) if abs(x1 - x0) > 1e-6 else 0.5
        tc = t0 + max(0.0, min(1.0, frac)) * (t1 - t0)
        if abs(tc - t_v) <= max_dt:
            if best is None or abs(tc - t_v) < abs(best - t_v):
                best = tc
    return best


def _outside_dist_at_t(
    ep_frames: list[dict[str, Any]],
    t_q: float,
    zone_side: str | None,
) -> float | None:
    """Distance outside the blue line (> 0 outside zone, < 0 inside zone)."""
    d = _inward_depth_at_t(ep_frames, t_q, zone_side)
    return (-d) if d is not None else None


def _bracketing_blackout_gap(
    ep_frames: list[dict[str, Any]],
    t_ref: float,
) -> tuple[float, float, float | None] | None:
    """If ``t_ref`` lies strictly inside a ``> 0.6 s`` non-broadcast/blackout gap
    in valid 10 Hz frames, return ``(t_pre_gap, t_post_gap, x_post_gap)``."""
    t_pre: float | None = None
    t_post: float | None = None
    x_post: float | None = None
    for f in ep_frames:
        if f.get("non_broadcast") or f.get("x") is None:
            continue
        t = float(f["t"])
        if t <= t_ref:
            if t_pre is None or t > t_pre:
                t_pre = t
        else:
            if t_post is None or t < t_post:
                t_post = t
                x_post = float(f["x"])
    if t_pre is not None and t_post is not None and (t_post - t_pre) > 0.6:
        return t_pre, t_post, x_post
    return None


def _classify_gap_bridged_exit(
    poss_idx: EntityPossessionIndex,
    seg_states: list[tuple[float, float, str, str | None]],
    ep_frames: list[dict[str, Any]],
    t_pre_gap: float,
    t_post_gap: float,
    x_post_gap: float | None,
    expected_side: str,
    zone_side: str | None,
) -> dict[str, Any]:
    """Classify an exit whose crossing fell inside a non-broadcast/camera-gate
    blackout gap ``(t_pre_gap, t_post_gap)``.

    Anchors pre-gap ownership to ``t_pre_gap`` and post-gap ownership & 2.0 s
    possession retention to ``t_post_gap`` (the first valid broadcast frame
    after the blackout) instead of evaluating empty blackout frames around the
    interpolated timestamp. Emits honest ``DK`` (with ``skip_kinematic_fallback``)
    when the blackout was too long or play moved past the neutral zone without
    defending possession so unobservable gaps are never misclassified as ``fwd_lost``.
    """
    opp_side = "away" if expected_side == "home" else "home"
    gap_s = t_post_gap - t_pre_gap

    # 1. Pre-gap owner anchored at t_pre_gap
    pre_ctl = [
        (t0, t1, pid)
        for t0, t1, st, pid in seg_states
        if st == "controlled" and pid and t0 <= t_pre_gap + 0.05 and t1 >= t_pre_gap - 3.0
    ]
    last_pre_pid: str | None = None
    if pre_ctl:
        last_pre_pid = max(pre_ctl, key=lambda r: min(r[1], t_pre_gap))[2]
    else:
        ep_pre = [
            f for f in ep_frames
            if not f.get("non_broadcast") and (t_pre_gap - 2.5 <= float(f["t"]) <= t_pre_gap + 0.02)
        ]
        for f in reversed(ep_pre):
            oid, op = _frame_owner(f)
            if oid and op >= 0.45:
                last_pre_pid = str(oid)
                break

    pre_ctl_exp = [
        (t0, t1, pid)
        for t0, t1, st, pid in seg_states
        if st == "controlled" and pid and poss_idx.side_of(pid) == expected_side
        and t0 <= t_pre_gap + 0.05 and t1 >= t_pre_gap - 2.5
    ]
    last_pre_exp = max(pre_ctl_exp, key=lambda r: min(r[1], t_pre_gap)) if pre_ctl_exp else None

    # 2. Post-gap first owner anchored at t_post_gap
    post_ctl = [
        (t0, t1, pid)
        for t0, t1, st, pid in seg_states
        if st == "controlled" and pid and t1 >= t_post_gap + 0.25 and t0 <= t_post_gap + 3.0
    ]
    first_post_pid: str | None = None
    first_post_dt = 99.0
    for t0, _t1, pid in sorted(post_ctl, key=lambda r: max(r[0], t_post_gap)):
        first_post_pid = pid
        first_post_dt = max(0.0, t0 - t_post_gap)
        break
    if first_post_pid is None:
        ep_post = [
            f for f in ep_frames
            if not f.get("non_broadcast") and (t_post_gap <= float(f["t"]) <= t_post_gap + 3.0)
        ]
        for idx_f in range(len(ep_post) - 1):
            o1, p1 = _frame_owner(ep_post[idx_f])
            o2, p2 = _frame_owner(ep_post[idx_f + 1])
            if o1 and o1 == o2 and p1 >= 0.45 and p2 >= 0.45:
                first_post_pid = str(o1)
                first_post_dt = max(0.0, float(ep_post[idx_f]["t"]) - t_post_gap)
                break

    pre_side = poss_idx.side_of(last_pre_pid)
    post_side = poss_idx.side_of(first_post_pid)

    # 3. Post-gap 2.0 s possession retention anchored at t_post_gap
    def_2s = sum(
        max(0.0, min(t1, t_post_gap + EXIT_RETAIN_WINDOW_S) - max(t0, t_post_gap))
        for t0, t1, st, pid in seg_states
        if st == "controlled" and pid and poss_idx.side_of(pid) == expected_side
    )
    opp_2s = sum(
        max(0.0, min(t1, t_post_gap + EXIT_RETAIN_WINDOW_S) - max(t0, t_post_gap))
        for t0, t1, st, pid in seg_states
        if st == "controlled" and pid and poss_idx.side_of(pid) == opp_side
    )
    retained_def = (
        post_side == expected_side
        and first_post_dt <= PASS_OUT_MAX_DT_S
        and def_2s >= EXIT_RETAIN_MIN_S
        and not (def_2s < EXIT_RETAIN_CONTESTED_MAX_S and opp_2s > def_2s)
    )

    d_post_out: float | None = None
    if x_post_gap is not None and zone_side in ("left", "right"):
        inward_post = _inward_depth_from_x(x_post_gap, zone_side)
        if inward_post is not None:
            d_post_out = -inward_post

    def_pre_actor = (
        last_pre_pid if pre_side == expected_side
        else (last_pre_exp[2] if last_pre_exp is not None else None)
    )
    skip_kinematic_fallback = False

    if retained_def:
        same_p = (
            pre_side == expected_side
            and last_pre_pid is not None
            and first_post_pid is not None
            and _canonical_id(poss_idx, last_pre_pid) == _canonical_id(poss_idx, first_post_pid)
        )
        if same_p:
            xtype, actor_pid, conf = "carry", last_pre_pid, "med"
        elif pre_side == expected_side:
            xtype, actor_pid, conf = "fwd_kept", last_pre_pid, "med"
        elif first_post_dt <= 0.35 and def_2s >= EXIT_RETAIN_CONTESTED_MAX_S and opp_2s <= 0.0:
            xtype, actor_pid, conf = "fwd_kept", first_post_pid, "med"
        else:
            xtype, actor_pid, conf = "DK", def_pre_actor, "low"
            skip_kinematic_fallback = True
    elif (
        gap_s <= ENTITY_EXIT_GAP_CLEAR_MAX_S
        and (d_post_out is None or d_post_out <= ENTITY_EXIT_GAP_CLEAR_MAX_POST_OUT_IN)
        and def_2s < EXIT_RETAIN_MIN_S
        and ((post_side == opp_side and first_post_dt <= PASS_OUT_MAX_DT_S) or post_side is None)
    ):
        xtype, actor_pid, conf = "fwd_lost", def_pre_actor, "med"
    else:
        # Unobservable blackout gap (long gap, far-end return, or contested/ambiguous)
        xtype, actor_pid, conf = "DK", def_pre_actor, "low"
        skip_kinematic_fallback = True

    opp_only = (pre_side == opp_side and post_side == opp_side and def_pre_actor is None and def_2s <= 0.0)
    anchor = (
        "defending" if (pre_side == expected_side or retained_def or def_pre_actor is not None)
        else ("attacking" if opp_only else "unknown")
    )
    return {
        "type": xtype,
        "confidence": conf,
        "exiting_team_anchor": anchor,
        "unambiguous_pullback": opp_only,
        "actor": poss_idx.actor_info(actor_pid),
        "line_speed_in_s": None,
        "skip_kinematic_fallback": skip_kinematic_fallback,
    }


def _classify_crossing_ownership_pass_aware(
    poss_idx: EntityPossessionIndex,
    seg_id: int,
    ep_frames: list[dict[str, Any]],
    t_v: float,
    expected_side: str,
    *,
    kind: str,
    ep_passes: list[dict[str, Any]] | None = None,
    zone_side: str | None = None,
    transition_v2: bool | None = None,
    transition_v3: bool | None = None,
) -> dict[str, Any]:
    """Pass-aware crossing ownership typing and actor attribution.

    Fixes three structural exit bugs in the legacy classifier while preserving
    entry precision/recall:
      1. Pre-line owner lookup requires ``t0 <= t_v - 0.05`` so a post-line
         pass receiver never hijacks ``last_pre_pid``.
      2. Exit ``spans_across_exp`` requires ``t0 <= t_v - 0.15`` and
         ``strong_post_pid`` is vetoed when a different teammate owned the puck
         before the line or when the opponent controlled pre-line.
      3. Consumes Stage 5 neural ``passes`` (``all_pass_v002`` / ``PassPointerHead``)
         for cross-line and near-blue-line breakout passes (with a stint-handoff
         fallback for legacy segments lacking ``"passes"``) and credits the
         passer on pass-out exits, while capping loose-clear recovery delays
         (``PASS_OUT_MAX_DT_S`` / ``PASS_OUT_MAX_FLIGHT_S``).

    When ``transition_v2`` is enabled (via explicit arg, env var, or module default):
      - Refines crossing evaluation timestamp ``t_ref`` to the actual 10 Hz
        blue-line crossing when 30 Hz ``puck_retracked`` is offset.
      - Entries: never attributes an attacking entry to an opponent, prioritizes
        recent 10 Hz touches over stale Viterbi stints, credits the forward
        receiver on pre-line pass-then-tip/dump plays, and guards against
        attributing own-D-zone (>600 in) clears/stretch passes as dump actors.
      - Exits: expands breakout pass matching to half-wall / top-of-circle
        receptions (<=340 in inside BL with >=60 in outward progression and
        prob >= 0.65), and recovers defending clearers when an opponent briefly
        deflected the puck pre-line (non-pullbacks).

    When ``transition_v3`` is enabled (requires ``transition_v2``):
      - Entries: symmetric cross-line pass-in ownership & passer attribution
        (prevents post-line pass receivers from hijacking solo carry spans,
        credits the passer on cross-line neural pass-ins & stint handoffs up to
        1.10 s, recovers opponent-free self-chip-and-retrieves up to 1.0 s, and
        requires >= 0.50 s post-line attacking control on solo carries so brief
        pre-dump Viterbi overhang does not mislabel dumps as carries).
      - Exits: enables stint-handoff breakout-pass fallback even on segments
        with neural passes (respecting outward progression), uses dual-confirmed
        receiver probability thresholds for near-blue-line breakout passes,
        enforces a 2.0 s post-line retained-possession gate for controlled exits
        (carry/fwd_kept -> fwd_lost on immediate neutral-zone turnovers), and
        recovers defending clearers when an opponent intercepts right at the
        blue line after recent defending control.
    """
    v2 = use_transition_attribution_v2(transition_v2)
    v3 = v2 and use_transition_typing_v3(transition_v3)
    seg_states = poss_idx.by_segment.get(int(seg_id), [])
    opp_side = "away" if expected_side == "home" else "home"

    t_ref = t_v
    if v2:
        tc = _nearest_ep_crossing(ep_frames, t_v, zone_side, kind, max_dt=0.45)
        if tc is not None:
            t_ref = tc
    if v3 and kind == "exit" and ep_frames:
        gap = _bracketing_blackout_gap(ep_frames, t_ref)
        if gap is not None:
            return _classify_gap_bridged_exit(
                poss_idx, seg_states, ep_frames, gap[0], gap[1], gap[2], expected_side, zone_side
            )
    spd = _line_speed_10hz(ep_frames, t_ref)

    # 1. Strictly pre-line last owner (started before crossing, never a post-line receiver)
    pre_ctl = [
        (t0, t1, pid)
        for t0, t1, st, pid in seg_states
        if st == "controlled" and pid and t0 <= t_ref - 0.05 and t1 >= t_ref - 3.0
    ]
    last_pre_pid = None
    last_pre_t1: float | None = None
    if pre_ctl:
        best_pre = max(pre_ctl, key=lambda r: min(r[1], t_ref))
        last_pre_pid = best_pre[2]
        last_pre_t1 = best_pre[1]
    else:
        ep_pre = [
            f for f in ep_frames
            if not f.get("non_broadcast") and (t_ref - 2.5 <= float(f["t"]) <= t_ref - 0.02)
        ]
        for f in reversed(ep_pre):
            oid, op = _frame_owner(f)
            if oid and op >= 0.45:
                last_pre_pid = str(oid)
                last_pre_t1 = float(f["t"])
                break

    # v2: recent expected-side touch in 10 Hz frames supersedes a stale (>0.35s) pre-line stint
    if v2 and last_pre_t1 is not None and (t_ref - last_pre_t1) >= 0.35:
        win_ep = [
            f for f in ep_frames
            if not f.get("non_broadcast") and (last_pre_t1 + 0.12 <= float(f["t"]) <= t_ref - 0.02)
        ]
        counts_exp: Counter = Counter()
        last_t_exp: dict[str, float] = {}
        max_p_exp: dict[str, float] = {}
        for f in win_ep:
            oid, op = _frame_owner(f)
            if oid and op >= 0.45 and poss_idx.side_of(oid) == expected_side:
                sid = str(oid)
                counts_exp[sid] += 1
                last_t_exp[sid] = float(f["t"])
                max_p_exp[sid] = max(max_p_exp.get(sid, 0.0), op)
        cand_touches = [
            (last_t_exp[p], p)
            for p, n in counts_exp.items()
            if (n >= 2 or max_p_exp[p] >= 0.58)
        ]
        if cand_touches:
            cand_touches.sort()
            new_t, new_pid = cand_touches[-1]
            if kind == "entry" or poss_idx.side_of(last_pre_pid) == expected_side:
                last_pre_pid = new_pid
                last_pre_t1 = new_t

    pre_ctl_exp = [
        (t0, t1, pid)
        for t0, t1, st, pid in seg_states
        if st == "controlled" and pid and poss_idx.side_of(pid) == expected_side
        and t0 <= t_ref - 0.05 and t1 >= t_ref - 2.5
    ]
    last_pre_exp = max(pre_ctl_exp, key=lambda r: min(r[1], t_ref)) if pre_ctl_exp else None

    # 2. Post-line first owner
    post_t1_min = t_ref + (0.30 if kind == "entry" else 0.25)
    post_ctl = [
        (t0, t1, pid)
        for t0, t1, st, pid in seg_states
        if st == "controlled" and pid and t1 >= post_t1_min and t0 <= t_ref + 4.0
    ]
    first_post_pid = None
    first_post_t0 = 99.0
    first_post_dt = 99.0
    for t0, _t1, pid in sorted(post_ctl, key=lambda r: max(r[0], t_ref)):
        first_post_pid = pid
        first_post_t0 = t0
        first_post_dt = max(0.0, t0 - t_ref)
        break
    if first_post_pid is None:
        ep_post = [
            f for f in ep_frames
            if not f.get("non_broadcast") and (t_ref + 0.15 <= float(f["t"]) <= t_ref + 3.5)
        ]
        for idx_f in range(len(ep_post) - 1):
            o1, p1 = _frame_owner(ep_post[idx_f])
            o2, p2 = _frame_owner(ep_post[idx_f + 1])
            if o1 and o1 == o2 and p1 >= 0.45 and p2 >= 0.45:
                first_post_pid = str(o1)
                first_post_t0 = float(ep_post[idx_f]["t"])
                first_post_dt = first_post_t0 - t_ref
                break

    pre_side = poss_idx.side_of(last_pre_pid)
    post_side = poss_idx.side_of(first_post_pid)

    # Opposite-team causality check
    opp_spans_list = [
        (t0, t1, pid)
        for t0, t1, st, pid in seg_states
        if st == "controlled" and pid and poss_idx.side_of(pid) == opp_side
        and t0 <= (t_ref - 0.05 if (v3 and kind == "entry") else t_ref + 0.15)
        and t1 >= t_ref + 0.25
    ]
    opp_spans_line = bool(opp_spans_list)
    opp_pre = any(
        poss_idx.side_of(pid) == opp_side and t0 <= t_ref + 0.10 and t1 >= t_ref - 1.5
        for t0, t1, st, pid in seg_states if st == "controlled" and pid
    )
    opp_post = any(
        poss_idx.side_of(pid) == opp_side and t0 <= t_ref + 1.5 and t1 >= t_ref + 0.20
        for t0, t1, st, pid in seg_states if st == "controlled" and pid
    )
    exp_any = any(
        poss_idx.side_of(pid) == expected_side and t0 <= t_ref + 0.8 and t1 >= t_ref - 1.5
        for t0, t1, st, pid in seg_states if st == "controlled" and pid
    )
    unambiguous_opposite = bool(opp_spans_line or (opp_pre and opp_post and not exp_any))

    def _passer_with_fallback(raw_pid: str, t_rel: float) -> str:
        info = poss_idx.actor_info(raw_pid)
        if info and info.get("player_id") is not None:
            return raw_pid
        if last_pre_exp is not None and abs(last_pre_exp[1] - t_rel) <= 0.35:
            fb = poss_idx.actor_info(last_pre_exp[2])
            if fb and fb.get("player_id") is not None:
                return last_pre_exp[2]
        return raw_pid

    if kind == "entry":
        # On entries, both solo carry-in and controlled pass-in are controlled ("C").
        # Under v3, symmetric with exits: prevent post-line pass receivers from
        # hijacking solo carry spans, credit the passer on cross-line pass-ins &
        # stint handoffs, recover opponent-free self-chips, and enforce post-line
        # retained attacking control on solo carries.
        if v3:
            span_t0_max = t_ref - ENTRY_SPAN_PRE_V3_S
            spans_across_exp = [
                (t0, t1, pid)
                for t0, t1, st, pid in seg_states
                if st == "controlled" and pid and poss_idx.side_of(pid) == expected_side
                and t0 <= span_t0_max and t1 >= t_ref + 0.25
            ]
            if not spans_across_exp:
                late_spans = [
                    (t0, t1, pid)
                    for t0, t1, st, pid in seg_states
                    if st == "controlled" and pid and poss_idx.side_of(pid) == expected_side
                    and span_t0_max < t0 <= t_ref + 0.15 and t1 >= t_ref + 0.25
                ]
                if late_spans:
                    sp = late_spans[0]
                    diff_pre = (
                        last_pre_exp is not None
                        and _canonical_id(poss_idx, last_pre_exp[2]) != _canonical_id(poss_idx, sp[2])
                        and (t_ref - last_pre_exp[1]) <= 1.2
                    )
                    if not diff_pre:
                        spans_across_exp = [sp]
        else:
            spans_across_exp = [
                (t0, t1, pid)
                for t0, t1, st, pid in seg_states
                if st == "controlled" and pid and poss_idx.side_of(pid) == expected_side
                and t0 <= t_ref + 0.15 and t1 >= t_ref + 0.25
            ]
        pre_near = [
            f for f in ep_frames
            if not f.get("non_broadcast") and (t_ref - 0.40 <= float(f["t"]) <= (t_ref - 0.02 if v3 else t_ref + 0.05))
        ]
        post_near = [
            f for f in ep_frames
            if not f.get("non_broadcast") and (t_ref + 0.05 <= float(f["t"]) <= t_ref + 0.55)
        ]
        pre_exp: Counter = Counter()
        post_exp: Counter = Counter()
        for f in pre_near:
            oid, op = _frame_owner(f)
            if oid and op >= 0.45 and poss_idx.side_of(oid) == expected_side:
                pre_exp[str(oid)] += 1
        for f in post_near:
            oid, op = _frame_owner(f)
            if oid and op >= 0.45 and poss_idx.side_of(oid) == expected_side:
                post_exp[str(oid)] += 1

        same_across_pid = None
        for pid, n_post in post_exp.most_common():
            if n_post >= 2 and pre_exp.get(pid, 0) >= 1:
                same_across_pid = pid
                break
        strong_post_pid = None
        if post_exp and (not v3 or pre_side != opp_side):
            top_p, top_n = post_exp.most_common(1)[0]
            top_canon = _canonical_id(poss_idx, top_p)
            diff_pre_mate = v3 and (
                (last_pre_exp is not None
                 and _canonical_id(poss_idx, last_pre_exp[2]) != top_canon
                 and (t_ref - last_pre_exp[1]) <= 1.2)
                or any(_canonical_id(poss_idx, p) != top_canon for p in pre_exp)
            )
            if top_n >= 3 and (spd is None or spd < CARRY_MAX_SPEED_IN_S) and not diff_pre_mate:
                strong_post_pid = top_p

        cross_pass_in = None
        if ep_passes:
            p_min = CROSS_PASS_ENTRY_MIN_PROB_V3 if v3 else CROSS_PASS_ENTRY_MIN_PROB
            rel_min = t_ref - (2.2 if v3 else 2.0)
            rec_min = t_ref - (0.10 if v3 else 0.05)
            rec_max = t_ref + (CROSS_PASS_ENTRY_MAX_REC_V3_S if v3 else 1.0)
            cands = []
            for p in ep_passes:
                if p.get("team") != expected_side:
                    continue
                pa = str(p.get("passer_id") or "")
                pb = str(p.get("receiver_id") or "")
                ca = _canonical_id(poss_idx, pa)
                cb = _canonical_id(poss_idx, pb)
                if v3 and (not pa or not pb):
                    continue
                if ca == cb:
                    continue
                if float(p.get("pass_prob") or 0.0) < p_min:
                    continue
                t_rel = float(p["t_release"])
                t_rec = float(p["t_receive"])
                if not (rel_min <= t_rel <= t_ref + 0.05):
                    continue
                if not (rec_min <= t_rec <= rec_max):
                    continue
                if v3 and any(
                    _canonical_id(poss_idx, pid) == ca and t1 >= t_ref + 0.15
                    for _t0, t1, pid in spans_across_exp
                ) and t_rel > t_ref - 0.05:
                    continue
                cands.append(p)
            if cands:
                cross_pass_in = max(cands, key=lambda p: float(p.get("pass_prob") or 0.0))

        is_strict_carry = bool(spans_across_exp or same_across_pid or strong_post_pid)
        carry_pid = (
            spans_across_exp[0][2] if spans_across_exp
            else (same_across_pid or strong_post_pid)
        )
        if v3:
            same_pre_post = (
                last_pre_pid is not None
                and first_post_pid is not None
                and _canonical_id(poss_idx, last_pre_pid) == _canonical_id(poss_idx, first_post_pid)
            )
            opp_between = any(
                poss_idx.side_of(pid) == opp_side
                and t1 >= (last_pre_t1 if last_pre_t1 is not None else t_ref - 0.5)
                and t0 <= first_post_t0
                for t0, t1, st, pid in seg_states if st == "controlled" and pid
            )
            if cross_pass_in is not None:
                etype = "C"
                actor_pid = _passer_with_fallback(
                    str(cross_pass_in["passer_id"]), float(cross_pass_in["t_release"])
                )
                conf = "high"
            elif is_strict_carry:
                etype, actor_pid, conf = "C", carry_pid, "high"
            elif (
                pre_side == expected_side
                and post_side == expected_side
                and not same_pre_post
                and first_post_dt <= PASS_IN_MAX_DT_V3_S
                and not opp_between
            ):
                etype, actor_pid, conf = "C", last_pre_pid, "med"
            elif (
                pre_side == expected_side
                and post_side == expected_side
                and same_pre_post
                and first_post_dt <= SELF_CHIP_MAX_DT_V3_S
                and not opp_between
            ):
                etype, actor_pid, conf = "C", last_pre_pid, "med"
            elif pre_side == expected_side:
                etype = "D"
                actor_pid = last_pre_pid
                conf = "high" if (post_side != expected_side or first_post_dt > 0.9) else "med"
            else:
                etype = "D" if (pre_side is not None or post_side is not None) else "DK"
                actor_pid = (
                    last_pre_pid if pre_side == expected_side
                    else (first_post_pid if post_side == expected_side
                          else (last_pre_exp[2] if (last_pre_exp is not None and not unambiguous_opposite) else None))
                )
                conf = "low"

            # v3: solo carry requires genuine post-line attacking retention (>= 0.50 s in 2.0 s)
            # so brief pre-dump Viterbi overhang does not mislabel dump-ins as carries.
            if etype == "C" and cross_pass_in is None:
                att_2s = sum(
                    max(0.0, min(t1, t_ref + EXIT_RETAIN_WINDOW_S) - max(t0, t_ref))
                    for t0, t1, st, pid in seg_states
                    if st == "controlled" and pid and poss_idx.side_of(pid) == expected_side
                )
                if att_2s < ENTRY_RETAIN_MIN_S:
                    etype = "D"
                    conf = "med"
        else:
            if is_strict_carry:
                etype, actor_pid, conf = "C", carry_pid, "high"
            elif cross_pass_in is not None:
                etype, actor_pid, conf = "C", str(cross_pass_in["receiver_id"]), "high"
            elif (
                pre_side == expected_side
                and post_side == expected_side
                and first_post_pid != last_pre_pid
                and first_post_dt <= PASS_IN_MAX_DT_S
            ):
                etype, actor_pid, conf = "C", first_post_pid, "med"
            elif pre_side == expected_side:
                etype = "D"
                actor_pid = last_pre_pid
                conf = "high" if (post_side != expected_side or first_post_dt > 0.9) else "med"
            else:
                etype = "D" if (pre_side is not None or post_side is not None) else "DK"
                if v2:
                    # Never credit an opponent as the attacking zone-entry actor.
                    actor_pid = (
                        last_pre_pid if pre_side == expected_side
                        else (first_post_pid if post_side == expected_side
                              else (last_pre_exp[2] if (last_pre_exp is not None and not unambiguous_opposite) else None))
                    )
                else:
                    actor_pid = (
                        last_pre_pid if pre_side == expected_side
                        else (first_post_pid if post_side == expected_side else last_pre_pid)
                    )
                conf = "low"

        # v2: pre-line / near-line pass-then-tip/dump attributes the forward receiver,
        # not the upstream defenseman passer.
        pass_tip_receiver = None
        if v2 and etype == "D" and ep_passes:
            tip_cands = []
            for p in ep_passes:
                if p.get("team") != expected_side:
                    continue
                pa = str(p.get("passer_id") or "")
                pb = str(p.get("receiver_id") or "")
                if not pa or not pb or _canonical_id(poss_idx, pa) == _canonical_id(poss_idx, pb):
                    continue
                t_rel = float(p["t_release"])
                t_rec = float(p["t_receive"])
                prob = float(p.get("pass_prob") or 0.0)
                if prob < ENTRY_PASS_TIP_MIN_PROB:
                    continue
                if not (t_ref - 2.5 <= t_rel <= t_ref + 0.05):
                    continue
                if not (t_ref - 0.95 <= t_rec <= t_ref + 0.35):
                    continue
                dd_dest = _pass_inward_depth(p.get("dest_player_xy"), zone_side)
                dd_orig = _pass_inward_depth(p.get("origin_player_xy"), zone_side)
                if dd_dest is not None and (-dd_dest) > ENTRY_PASS_TIP_MAX_OUTSIDE_IN:
                    continue
                if dd_orig is not None and dd_dest is not None and (dd_dest - dd_orig) < ENTRY_PASS_TIP_MIN_PROGRESS_IN:
                    continue
                tip_cands.append(p)
            if tip_cands:
                best_tip = max(tip_cands, key=lambda p: (float(p["t_receive"]), float(p.get("pass_prob") or 0.0)))
                pass_tip_receiver = str(best_tip["receiver_id"])
                actor_pid = pass_tip_receiver

        # v2: do not attribute an offensive dump-in actor to a player whose last control
        # ended inside their own defensive zone (>600 in behind their own blue line).
        if v2 and etype == "D" and pass_tip_receiver is None and actor_pid is not None:
            rel_t: float | None = None
            if _canonical_id(poss_idx, actor_pid) == _canonical_id(poss_idx, last_pre_pid):
                rel_t = last_pre_t1
            elif last_pre_exp is not None and _canonical_id(poss_idx, actor_pid) == _canonical_id(poss_idx, last_pre_exp[2]):
                rel_t = last_pre_exp[1]
            if rel_t is not None:
                rel_out = _outside_dist_at_t(ep_frames, rel_t, zone_side)
                if rel_out is not None and rel_out > ENTRY_OWN_DZ_RELEASE_IN:
                    actor_pid = None

        entering = (
            "attacking" if (pre_side == expected_side or is_strict_carry or cross_pass_in is not None or pass_tip_receiver is not None)
            else ("defending" if pre_side is not None else "unknown")
        )
        return {
            "type": etype,
            "confidence": conf,
            "entering_team": entering,
            "team_assignment": (
                "entity_puck_verified" if entering != "unknown" else "offensive_end_assumption_unverified"
            ),
            "unambiguous_self_entry": unambiguous_opposite,
            "actor": poss_idx.actor_info(actor_pid),
            "line_speed_in_s": round(spd, 1) if spd is not None else None,
        }

    # --- EXIT CLASSIFICATION (kind == "exit") ---
    # 3. True same-player span across blue line: must own strictly BEFORE and AFTER t_ref
    spans_across_exp = [
        (t0, t1, pid)
        for t0, t1, st, pid in seg_states
        if st == "controlled" and pid and poss_idx.side_of(pid) == expected_side
        and t0 <= t_ref - EXIT_SPAN_PRE_S and t1 >= t_ref + 0.20
    ]

    pre_near = [
        f for f in ep_frames
        if not f.get("non_broadcast") and (t_ref - 0.45 <= float(f["t"]) <= t_ref - 0.02)
    ]
    post_near = [
        f for f in ep_frames
        if not f.get("non_broadcast") and (t_ref + 0.05 <= float(f["t"]) <= t_ref + 0.55)
    ]
    pre_exp: Counter = Counter()
    post_exp: Counter = Counter()
    for f in pre_near:
        oid, op = _frame_owner(f)
        if oid and op >= 0.45 and poss_idx.side_of(oid) == expected_side:
            pre_exp[str(oid)] += 1
    for f in post_near:
        oid, op = _frame_owner(f)
        if oid and op >= 0.45 and poss_idx.side_of(oid) == expected_side:
            post_exp[str(oid)] += 1

    same_across_pid = None
    for pid, n_post in post_exp.most_common():
        if n_post >= 2 and pre_exp.get(pid, 0) >= 1:
            same_across_pid = pid
            break

    # strong_post_pid is vetoed if a different teammate held pre-line or opponent held pre-line
    strong_post_pid = None
    if post_exp and pre_side != opp_side:
        top_p, top_n = post_exp.most_common(1)[0]
        top_canon = _canonical_id(poss_idx, top_p)
        diff_pre_mate = (
            (last_pre_exp is not None and _canonical_id(poss_idx, last_pre_exp[2]) != top_canon)
            or any(_canonical_id(poss_idx, p) != top_canon for p in pre_exp)
        )
        if top_n >= 3 and (spd is None or spd < CARRY_MAX_SPEED_IN_S) and not diff_pre_mate:
            strong_post_pid = top_p

    raw_carry = bool(spans_across_exp or same_across_pid or strong_post_pid)
    carry_pid = (
        spans_across_exp[0][2] if spans_across_exp
        else (same_across_pid or strong_post_pid)
    )
    carry_canon = _canonical_id(poss_idx, carry_pid)

    # 4. Neural breakout pass matching (cross-line & near-blue-line)
    cross_pass = None
    near_pre_pass = None
    rejected_sideways_pairs: set[tuple[str | None, str | None]] = set()
    if ep_passes:
        cross_cands = []
        rel_pad = 0.05 if v2 else 0.03
        for p in ep_passes:
            if p.get("team") != expected_side:
                continue
            pid_a = str(p.get("passer_id") or "")
            pid_b = str(p.get("receiver_id") or "")
            ca = _canonical_id(poss_idx, pid_a)
            cb = _canonical_id(poss_idx, pid_b)
            if not pid_a or not pid_b or ca == cb:
                continue
            t_rel = float(p["t_release"])
            t_rec = float(p["t_receive"])
            prob = float(p.get("pass_prob") or 0.0)
            if prob < CROSS_PASS_EXIT_MIN_PROB or (t_rec - t_rel) > 2.4:
                continue
            if t_rel > t_ref + rel_pad or t_rel < t_ref - 2.5:
                continue
            # Do not relabel a solo carry that passes AFTER crossing the blue line
            if any(_canonical_id(poss_idx, pid) == ca and t1 >= t_ref + 0.15 for _t0, t1, pid in spans_across_exp) and t_rel > t_ref - 0.05:
                continue
            if t_ref - 0.10 <= t_rec <= t_ref + 1.5:
                cross_cands.append(p)
        if cross_cands:
            cross_pass = max(
                cross_cands,
                key=lambda p: (float(p.get("pass_prob") or 0.0), -abs(float(p["t_receive"]) - t_ref)),
            )

        if cross_pass is None:
            near_cands = []
            max_pre_s = EXIT_BREAKOUT_PASS_PRE_S if v2 else NEAR_BL_PASS_PRE_S
            for p in ep_passes:
                if p.get("team") != expected_side:
                    continue
                pid_a = str(p.get("passer_id") or "")
                pid_b = str(p.get("receiver_id") or "")
                ca = _canonical_id(poss_idx, pid_a)
                cb = _canonical_id(poss_idx, pid_b)
                if not pid_a or not pid_b or ca == cb:
                    continue
                t_rel = float(p["t_release"])
                t_rec = float(p["t_receive"])
                prob = float(p.get("pass_prob") or 0.0)
                if not (t_ref - max_pre_s <= t_rec < t_ref - 0.10):
                    continue
                if t_rel < t_ref - (3.0 if v2 else 2.5):
                    continue
                dd = _pass_inward_depth(p.get("dest_player_xy"), zone_side)
                if not v2:
                    if prob < NEAR_BL_PASS_MIN_PROB:
                        continue
                    if dd is not None and dd > NEAR_BL_PASS_MAX_DEPTH_IN:
                        continue
                else:
                    dd_orig = _pass_inward_depth(p.get("origin_player_xy"), zone_side)
                    outward_ok = (
                        dd_orig is not None
                        and dd is not None
                        and (dd_orig - dd) >= EXIT_BREAKOUT_PASS_MIN_PROGRESS_IN
                    )
                    recv_confirmed = v3 and (carry_canon is not None and cb == carry_canon)
                    near_p_min = EXIT_BREAKOUT_DUAL_NEAR_MIN_PROB_V3 if recv_confirmed else NEAR_BL_PASS_MIN_PROB
                    deep_p_min = EXIT_BREAKOUT_DUAL_DEEP_MIN_PROB_V3 if recv_confirmed else EXIT_BREAKOUT_PASS_MIN_PROB
                    if dd is None or dd <= NEAR_BL_PASS_MAX_DEPTH_IN:
                        if prob < near_p_min or t_rec < t_ref - NEAR_BL_PASS_PRE_S:
                            if not (prob >= deep_p_min and outward_ok):
                                continue
                    elif dd <= EXIT_BREAKOUT_PASS_MAX_DEPTH_IN:
                        if prob < deep_p_min or not outward_ok:
                            if v3 and not outward_ok:
                                rejected_sideways_pairs.add((ca, cb))
                            continue
                    else:
                        if v3:
                            rejected_sideways_pairs.add((ca, cb))
                        continue
                near_cands.append(p)
            if near_cands:
                near_pre_pass = max(
                    near_cands,
                    key=lambda p: (float(p["t_receive"]), float(p.get("pass_prob") or 0.0)),
                )

    # 5. Stint-handoff fallback for near-blue-line breakout passes.
    # Under v3, enabled on modern segments as well whenever neural passes missed
    # the breakout pass (respecting outward progression and not overriding an
    # explicitly rejected sideways/deep neural pass between the same pair).
    stint_handoff_passer = None
    if (v3 or not ep_passes) and cross_pass is None and near_pre_pass is None and spans_across_exp:
        sp_t0, _sp_t1, sp_pid = spans_across_exp[0]
        max_h_pre = EXIT_STINT_HANDOFF_PRE_V3_S if v3 else NEAR_BL_PASS_PRE_S
        max_h_depth = EXIT_STINT_HANDOFF_MAX_DEPTH_V3_IN if v3 else NEAR_BL_PASS_MAX_DEPTH_IN
        if t_ref - max_h_pre <= sp_t0 <= t_ref - 0.05:
            dd = _inward_depth_at_t(ep_frames, sp_t0, zone_side)
            if dd is None or dd <= max_h_depth:
                sp_canon = _canonical_id(poss_idx, sp_pid)
                prev_mates = [
                    (t0, t1, pid)
                    for t0, t1, st, pid in seg_states
                    if st == "controlled" and pid
                    and _canonical_id(poss_idx, pid) != sp_canon
                    and poss_idx.side_of(pid) == expected_side
                    and sp_t0 - 1.6 <= t1 <= sp_t0 + 0.05
                ]
                if prev_mates:
                    pm = max(prev_mates, key=lambda r: r[1])
                    pm_canon = _canonical_id(poss_idx, pm[2])
                    if v3 and (pm_canon, sp_canon) in rejected_sideways_pairs:
                        stint_handoff_passer = None
                    elif v3 and dd is not None and dd > NEAR_BL_PASS_MAX_DEPTH_IN:
                        dd_rel = _inward_depth_at_t(ep_frames, pm[1], zone_side)
                        if dd_rel is not None and (dd_rel - dd) >= EXIT_BREAKOUT_PASS_MIN_PROGRESS_IN:
                            stint_handoff_passer = pm[2]
                    else:
                        stint_handoff_passer = pm[2]

    pass_exit_fired = False

    if cross_pass is not None:
        xtype = "fwd_kept"
        actor_pid = _passer_with_fallback(str(cross_pass["passer_id"]), float(cross_pass["t_release"]))
        conf = "high"
        pass_exit_fired = True
    elif raw_carry and near_pre_pass is not None:
        recv_canon = _canonical_id(poss_idx, near_pre_pass.get("receiver_id"))
        carry_named = (poss_idx.actor_info(carry_pid) or {}).get("player_id") is not None
        if not carry_pid or recv_canon == carry_canon or not carry_named:
            xtype = "fwd_kept"
            actor_pid = _passer_with_fallback(str(near_pre_pass["passer_id"]), float(near_pre_pass["t_release"]))
            conf = "high"
            pass_exit_fired = True
        else:
            xtype, actor_pid, conf = "carry", carry_pid, "high"
    elif raw_carry and stint_handoff_passer is not None:
        xtype = "fwd_kept"
        actor_pid = stint_handoff_passer
        conf = "high"
        pass_exit_fired = True
    elif raw_carry:
        xtype, actor_pid, conf = "carry", carry_pid, "high"
    elif post_side == expected_side:
        if last_pre_pid and _canonical_id(poss_idx, first_post_pid) == _canonical_id(poss_idx, last_pre_pid) and first_post_dt <= 0.45:
            xtype = "carry"
            actor_pid = last_pre_pid
            conf = "high"
        else:
            ok_pre = (pre_side == expected_side) if v3 else (pre_side != opp_side)
            ok_dt = (first_post_dt <= PASS_OUT_MAX_DT_S)
            ok_flt = (
                True
                if (last_pre_t1 is None or pre_side != expected_side)
                else ((first_post_t0 - last_pre_t1) <= PASS_OUT_MAX_FLIGHT_S)
            )
            if ok_pre and ok_dt and ok_flt:
                xtype = "fwd_kept"
                actor_pid = last_pre_pid if pre_side == expected_side else first_post_pid
                conf = "high" if pre_side == expected_side else "med"
                pass_exit_fired = True
            else:
                xtype = "fwd_lost"
                actor_pid = last_pre_pid if pre_side == expected_side else None
                conf = "med" if pre_side == expected_side else "low"
    elif post_side is not None and post_side != expected_side:
        xtype = "fwd_lost"
        actor_pid = last_pre_pid if pre_side == expected_side else None
        conf = "high"
    else:
        xtype = "fwd_lost" if pre_side == expected_side else "DK"
        actor_pid = last_pre_pid if pre_side == expected_side else None
        conf = "low"

    # v3: controlled exits (carry / fwd_kept) require genuine post-line possession
    # retention within 2.0 s; immediate neutral-zone turnovers classify as fwd_lost.
    if v3 and xtype in ("fwd_kept", "carry"):
        def_2s = sum(
            max(0.0, min(t1, t_ref + EXIT_RETAIN_WINDOW_S) - max(t0, t_ref))
            for t0, t1, st, pid in seg_states
            if st == "controlled" and pid and poss_idx.side_of(pid) == expected_side
        )
        opp_2s = sum(
            max(0.0, min(t1, t_ref + EXIT_RETAIN_WINDOW_S) - max(t0, t_ref))
            for t0, t1, st, pid in seg_states
            if st == "controlled" and pid and poss_idx.side_of(pid) == opp_side
        )
        if (
            (post_side == opp_side and def_2s < EXIT_RETAIN_OPP_FIRST_MIN_S)
            or (def_2s < EXIT_RETAIN_MIN_S)
            or (def_2s < EXIT_RETAIN_CONTESTED_MAX_S and opp_2s > def_2s)
        ):
            xtype = "fwd_lost"
            conf = "med"

    # v2/v3: recover defending clearer when an opposing forechecker briefly deflected
    # or intercepted the puck at the blue line after recent defending control.
    recovered_def_actor = False
    intercepted_clear = (
        v3
        and bool(opp_spans_list)
        and last_pre_exp is not None
        and min(r[0] for r in opp_spans_list) >= t_ref - 0.45
        and last_pre_exp[1] <= min(r[0] for r in opp_spans_list) + 0.10
        and (t_ref - last_pre_exp[1]) <= 1.5
    )
    if v2 and actor_pid is None and (not unambiguous_opposite or intercepted_clear) and xtype in ("fwd_lost", "DK"):
        if last_pre_exp is not None and (t_ref - last_pre_exp[1]) <= 2.2:
            actor_pid = last_pre_exp[2]
            recovered_def_actor = True
            if xtype == "DK":
                xtype = "fwd_lost"
                conf = "med"
        else:
            ep_def = [
                f for f in ep_frames
                if not f.get("non_broadcast") and (t_ref - 1.5 <= float(f["t"]) <= t_ref)
            ]
            for f in reversed(ep_def):
                oid, op = _frame_owner(f)
                if oid and op >= 0.45 and poss_idx.side_of(oid) == expected_side:
                    actor_pid = str(oid)
                    recovered_def_actor = True
                    if xtype == "DK":
                        xtype = "fwd_lost"
                        conf = "low"
                    break

    anchor = (
        "defending" if (pre_side == expected_side or raw_carry or pass_exit_fired or recovered_def_actor)
        else ("attacking" if pre_side is not None else "unknown")
    )
    return {
        "type": xtype,
        "confidence": conf,
        "exiting_team_anchor": anchor,
        "unambiguous_pullback": (unambiguous_opposite and not intercepted_clear),
        "actor": poss_idx.actor_info(actor_pid),
        "line_speed_in_s": round(spd, 1) if spd is not None else None,
    }


def classify_entry_ownership(
    poss_idx: EntityPossessionIndex,
    seg_id: int,
    ep_frames: list[dict[str, Any]],
    t_v: float,
    att_side: str,
    *,
    ep_passes: list[dict[str, Any]] | None = None,
    zone_side: str | None = None,
    pass_aware: bool | None = None,
    transition_v2: bool | None = None,
    transition_v3: bool | None = None,
) -> dict[str, Any]:
    if use_pass_aware_transitions(pass_aware):
        return _classify_crossing_ownership_pass_aware(
            poss_idx,
            seg_id,
            ep_frames,
            t_v,
            att_side,
            kind="entry",
            ep_passes=ep_passes,
            zone_side=zone_side,
            transition_v2=transition_v2,
            transition_v3=transition_v3,
        )
    return _classify_crossing_ownership(poss_idx, seg_id, ep_frames, t_v, att_side, kind="entry")


def classify_exit_ownership(
    poss_idx: EntityPossessionIndex,
    seg_id: int,
    ep_frames: list[dict[str, Any]],
    t_v: float,
    def_side: str,
    *,
    ep_passes: list[dict[str, Any]] | None = None,
    zone_side: str | None = None,
    pass_aware: bool | None = None,
    transition_v2: bool | None = None,
    transition_v3: bool | None = None,
) -> dict[str, Any]:
    if use_pass_aware_transitions(pass_aware):
        return _classify_crossing_ownership_pass_aware(
            poss_idx,
            seg_id,
            ep_frames,
            t_v,
            def_side,
            kind="exit",
            ep_passes=ep_passes,
            zone_side=zone_side,
            transition_v2=transition_v2,
            transition_v3=transition_v3,
        )
    return _classify_crossing_ownership(poss_idx, seg_id, ep_frames, t_v, def_side, kind="exit")
