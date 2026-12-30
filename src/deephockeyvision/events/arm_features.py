"""Feature arm for the production zone-entry typer at one crossing.

Moved verbatim from ``deephockeyvision.events.source_grid`` on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations

import math
from deephockeyvision.events.zone_geometry import _zone_of
from deephockeyvision.events.crossing_window import FEATURES_VERSION, POST_S, _players, _puck_xy


NEAR_IN = 120.0            # ~10 ft: the reach radius the ablation kept


def arm_features(*, grid, puck_at, players_at, t_cross, attack) -> dict | None:
    """The three team-blind features from an arbitrary (puck, player) pair.

    ``grid`` is the shared 10 Hz sample clock, so the dwell integral is
    the same denominator in every arm.
    """
    pk = puck_at(t_cross)
    pl = players_at(t_cross)
    if pk is None or not pl:
        return None
    nearest = min(math.hypot(x - pk[0], y - pk[1]) for x, y in pl)
    inside = sum(1 for x, _y in pl if _zone_of(x, attack) == "inside")

    # The dwell integral is CENSORED, and the censoring is label-relevant: a
    # sample with no puck or no players contributes nothing, so an unobserved
    # window reads as "nobody near the puck", which is exactly what a dump
    # looks like. Report how much of the window was actually observed, plus
    # the optimistic bound where every unobserved sample counts as in-reach,
    # so a consumer can tell "measured 0.0 s" from "saw nothing".
    reach = 0.0
    seen = total = 0
    for t in grid:
        if t < t_cross or t > t_cross + POST_S:
            continue
        total += 1
        p2, l2 = puck_at(t), players_at(t)
        if p2 is None or not l2:
            continue
        seen += 1
        if min(math.hypot(x - p2[0], y - p2[1]) for x, y in l2) <= NEAR_IN:
            reach += 0.1
    return {
        "nearest_any_in": round(nearest, 1),
        "players_inside_any": inside,
        "any_reach_s": round(reach, 1),
        "reach_coverage": round(seen / total, 3) if total else None,
        "any_reach_s_upper": round(reach + 0.1 * (total - seen), 1),
    }
