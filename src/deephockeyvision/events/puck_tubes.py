"""Speed-bounded tubes of possible puck positions between sightings.

Moved verbatim from ``deephockeyvision.events.candidate_rescue`` on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations

import math


MAX_SPEED_IN_S = 2400.0  # the tracker's own physical cap (~136 mph)


def build_tubes(det_frames: list[dict], t_lo: float, t_hi: float) -> list[list[tuple]]:
    """Greedy candidate chains under the speed cap. (t, x, y, score) nodes."""
    frames = []
    for df in det_frames:
        t = float(df.get("t", -1))
        if not (t_lo <= t <= t_hi):
            continue
        cands = [(t, float(c["x"]), float(c["y"]), float(c["score"]))
                 for c in df.get("rink_candidates") or [] if c.get("x") is not None]
        if cands:
            frames.append((t, cands))
    frames.sort()
    tubes: list[list[tuple]] = []
    for t, cands in frames:
        for node in cands:
            best, bd = None, None
            for tube in tubes:
                lt, lx, ly, _ls = tube[-1]
                dt = t - lt
                if dt <= 0 or dt > 0.25:
                    continue
                d = math.hypot(node[1] - lx, node[2] - ly)
                if d / dt <= MAX_SPEED_IN_S and (bd is None or d < bd):
                    best, bd = tube, d
            if best is not None:
                best.append(node)
            else:
                tubes.append([node])
    return tubes
