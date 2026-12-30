"""Contextual sparse-puck zone-exit admission (experimental v002).

Version v001 learned that detector-segment support alone does not transfer:
some false puck fragments are long and fast.  V002 asks for independent
hockey context around the same 2--8 second bracket: meaningful penetration
outside the line and a plausible skater at the last honest in-zone sighting.
A very strong outward camera move can relax (not remove) the skater-proximity
gate when player tracking is weak.

This remains default-off until it has an evaluation surface not used to set
these gates.  The code is nevertheless production-computable and shares the
same function between the evaluator and full-game emitter.
"""

from __future__ import annotations

import math

from deephockeyvision.events.exit_depth import depth_out

SPARSE_EXIT_CONTEXT_VERSION = "exit_sparse_context_v002"
CONTEXT_MIN_GAP_S = 2.0
CONTEXT_MAX_GAP_S = 8.0
CONTEXT_MIN_DIRECTIONAL_SPEED_IN_S = 150.0
CONTEXT_MIN_BEFORE_SUPPORT = 5
CONTEXT_MIN_AFTER_SUPPORT = 3
CONTEXT_MIN_POST_DEPTH_IN = 120.0
CONTEXT_NEAR_SKATER_IN = 180.0
CONTEXT_CAMERA_OVERRIDE_SPEED_IN_S = 700.0
CONTEXT_CAMERA_OVERRIDE_NEAR_IN = 360.0
CONTEXT_PLAYER_TOL_S = 0.5
CONTEXT_CAMERA_CHAIN_MAX_DT_S = 0.25


def sparse_exit_context_structural(candidate: dict) -> bool:
    """Cheap candidate-only part of the v002 gate."""
    return (
        candidate.get("direction") == "outward"
        and CONTEXT_MIN_GAP_S
        < float(candidate.get("observation_gap_s", 0.0))
        <= CONTEXT_MAX_GAP_S
        and candidate.get("cross_segment") is True
        and int(candidate.get("before_segment_support", 0))
        >= CONTEXT_MIN_BEFORE_SUPPORT
        and int(candidate.get("after_segment_support", 0))
        >= CONTEXT_MIN_AFTER_SUPPORT
        and float(candidate.get("directional_speed_in_s", 0.0))
        >= CONTEXT_MIN_DIRECTIONAL_SPEED_IN_S
    )

def _nearest_skater_in(frames: list, t_v: float, xy: tuple[float, float]) -> float | None:
    fr = min(frames, key=lambda row: abs(float(row["video_time_sec"]) - t_v),
             default=None)
    if fr is None or abs(float(fr["video_time_sec"]) - t_v) > CONTEXT_PLAYER_TOL_S:
        return None
    distances = []
    for player in fr.get("players") or []:
        if player.get("clf") not in ("home", "away") or not player.get("on_rink"):
            continue
        x = player.get("x_smooth_in", player.get("x_in"))
        y = player.get("y_smooth_in", player.get("y_in"))
        if x is not None and y is not None:
            distances.append(math.hypot(float(x) - xy[0], float(y) - xy[1]))
    return min(distances, default=None)


def _camera_outward_speed(trace: list[tuple[float, float, float]], t_v: float,
                          side: str) -> float:
    win = [(t, depth_out(x, side)) for t, x, _y in trace
           if t_v - 0.5 <= t <= t_v + 1.0]
    best = 0.0
    for (t0, d0), (t1, d1) in zip(win, win[1:]):
        if 0.0 < t1 - t0 <= CONTEXT_CAMERA_CHAIN_MAX_DT_S:
            best = max(best, (d1 - d0) / (t1 - t0))
    return best


def sparse_exit_context_admitted(candidate: dict, *, frames: list,
                                  trace: list[tuple[float, float, float]],
                                  side: str) -> bool:
    """Full v002 decision from puck endpoints + players + camera."""
    if not sparse_exit_context_structural(candidate):
        return False
    after_xy = candidate.get("after_xy")
    before_xy = candidate.get("before_xy")
    before_t = candidate.get("before_t")
    if after_xy is None or before_xy is None or before_t is None:
        return False
    if depth_out(float(after_xy[0]), side) < CONTEXT_MIN_POST_DEPTH_IN:
        return False
    near = _nearest_skater_in(frames, float(before_t),
                              (float(before_xy[0]), float(before_xy[1])))
    if near is None:
        return False
    if near <= CONTEXT_NEAR_SKATER_IN:
        return True
    return (
        near <= CONTEXT_CAMERA_OVERRIDE_NEAR_IN
        and _camera_outward_speed(trace, float(candidate["t"]), side)
        >= CONTEXT_CAMERA_OVERRIDE_SPEED_IN_S
    )
