"""The production puck track as a zone-crossing source: samples, crossings and bridged gaps.

Moved verbatim from ``deephockeyvision.events.source_grid`` on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations

import bisect
import math
from deephockeyvision.events.zone_geometry import _zone_of


PUCK_TOL_S = 0.15          # how close a puck sample must be to count


def _nearest(times: list[float], t: float, tol: float) -> int | None:
    """Index of the sample nearest ``t``, or None if the gap exceeds ``tol``."""
    if not times:
        return None
    i = bisect.bisect_left(times, t)
    best = None
    for j in (i - 1, i, i + 1):
        if 0 <= j < len(times) and abs(times[j] - t) <= tol:
            if best is None or abs(times[j] - t) < abs(times[best] - t):
                best = j
    return best


class ProdPuck:
    """Production tracker output, indexed by video seconds.

    ``coasted`` frames are the tracker's own interpolation across a gap; the
    product consumes them, so ``allow_coasted`` defaults on and the
    tracked-only view is reported alongside as the pessimistic bound.
    """

    def __init__(self, payload: dict, *, allow_coasted: bool = True):
        rows = [
            (float(f["t"]), float(f["x"]), float(f["y"]),
             str(f.get("state") or ""), f.get("sigma"), f.get("seg"))
            for f in payload.get("frames") or []
            if allow_coasted or f.get("state") == "tracked"
        ]
        rows.sort(key=lambda r: r[0])
        self.t = [r[0] for r in rows]
        self.xy = [(r[1], r[2]) for r in rows]
        self.state = [r[3] for r in rows]
        self.sigma = [r[4] for r in rows]
        # tracker segment id per sample; None on payloads
        # written before 2026-08-02 — consumers must treat None as unknown,
        # never as "same segment"
        self.segment = [r[5] for r in rows]
        # per-segment tracked support from the payload's segments summary
        # (backfilled 2026-08-02; empty dict on unannotated payloads)
        self.seg_support = {s["id"]: int(s.get("n_tracked") or 0)
                            for s in payload.get("segments") or []}
        # the tracked lattice: where the DETECTOR actually spoke
        self.t_tracked = [r[0] for r in rows if r[3] == "tracked"]

    def puck_at(self, t_video: float):
        i = _nearest(self.t, t_video, PUCK_TOL_S)
        return None if i is None else self.xy[i]

    def evidence_at(self, t_video: float) -> dict:
        """What kind of evidence backs the sample nearest ``t_video``.

        The tracker emits a state at every sampled frame, filling gaps with
        ``coasted`` interpolation. So consecutive *output* frames are always
        close together and any gap rule applied to them measures nothing —
        the honest quantity is the distance between the bracketing frames
        the detector actually produced.
        """
        i = _nearest(self.t, t_video, PUCK_TOL_S)
        if i is None:
            return {"state": "missing", "observation_gap_s": None, "sigma_in": None}
        prev_tracked = next((t for t in reversed(self.t_tracked) if t <= self.t[i]), None)
        next_tracked = next((t for t in self.t_tracked if t >= self.t[i]), None)
        gap = (next_tracked - prev_tracked
               if prev_tracked is not None and next_tracked is not None else None)
        return {
            "state": self.state[i] or "unknown",
            "observation_gap_s": None if gap is None else round(gap, 3),
            "sigma_in": None if self.sigma[i] is None else round(float(self.sigma[i]), 1),
        }


# Fast-flight bridge admission + placement (M3 sweep
# 2026-08-03). A beyond-bracket bridge is admissible only as the
# fast-flight MECHANISM: endpoint segment ids KNOWN and different, both
# endpoint segments carrying >= BRIDGE_MIN_SEG_SUPPORT tracked frames, and
# implied chord speed in (BRIDGE_SPEED_LO, BRIDGE_SPEED_HI] — above a
# skater's ceiling (no one carried it), below physics (not a teleport to a
# ghost). Placement for any fast bridge uses the frozen shot prior from
# the honest last sighting instead of chord-proportional interpolation
# (linear placement lands mid-rim, +0.66 s late on the motivating
# specimen). Measured (v2 metric, paired vs shipped): +0.0183 with camera
# claims on (CI [-0.011, +0.050], 88% > 0), +0.0197 puck-only (91% > 0),
# dump recall 0.489 -> 0.533, puck false/min 0.230 -> 0.245 (cap 0.30).
# CIs span zero at this cohort size — OPT-IN policy, not the default.
BRIDGE_SPEED_LO = 440.0     # in/s ~ a fast skater's ceiling


BRIDGE_SPEED_HI = 1800.0    # in/s ~ the hardest NHL shot


BRIDGE_MIN_SEG_SUPPORT = 3  # tracked frames each endpoint segment must have


BRIDGE_SHOT_PRIOR_IN_S = 1200.0


def crossing_candidates(prod: ProdPuck, attack: str, *,
                        direction: str = "inward") -> list[dict]:
    """Every blue-line crossing in a puck track, WITH its evidence.

    THE single definition of "our puck claims a crossing here". Both
    `prod_crossings` (diagnostics, evidence surfaces) and the canonical
    evaluator filter this table rather than re-deriving it — they were two
    implementations until 2026-08-01, and they had already drifted: on a
    track too sparse to establish its own cadence, one failed closed and the
    other failed OPEN, admitting exactly the stitched crossings the guard
    exists to reject (codex r1).

    ``attack`` names the zone side the transition is measured against
    ("inside" = that zone). ``direction="inward"`` (entries) fires on
    outside→inside; ``direction="outward"`` (exits) fires on
    inside→outside — callers pass the DEFENDED side there. The evidence
    contract is identical in both directions: the shot prior is the flight
    time from the honest last sighting to the line, wherever the puck is
    heading.

    Bracket-independent by design, so a policy sweep is a cheap filter.
    `emit_dt_s` / `bridges_output_hole` expose whether the crossing rides a
    continuous coast or jumps a hole in the tracker's emitted output — the
    distinguishing fact for whether two samples belong to one trajectory.
    """
    from deephockeyvision.events.zone_geometry import BLUE_LEFT, BLUE_RIGHT

    if direction not in ("inward", "outward"):
        raise ValueError(f"direction must be inward|outward, got {direction!r}")
    from_zone, to_zone = (("outside", "inside") if direction == "inward"
                          else ("inside", "outside"))
    line = BLUE_RIGHT if attack == "right" else BLUE_LEFT
    tracked = prod.t_tracked
    deltas = sorted(b - a for a, b in zip(prod.t, prod.t[1:]))
    # A track too sparse to establish its own cadence must NOT disable the
    # continuity test — that fails open. Fall back to the nominal stride-2
    # sampling period at 60 fps.
    cadence = deltas[len(deltas) // 2] if len(deltas) >= 3 else 2.0 / 59.94
    idx_of = {t: i for i, t in enumerate(prod.t)}
    seg_of = dict(zip(prod.t, prod.segment))
    out, prev = [], None
    for t, (x, _y) in zip(prod.t, prod.xy):
        zone = _zone_of(x, attack)
        if prev is not None and prev[1] == from_zone and zone == to_zone:
            before = next((s for s in reversed(tracked) if s <= prev[0]), None)
            after = next((s for s in tracked if s >= t), None)
            if before is not None and after is not None:
                x0 = prev[2]
                sa, sb = seg_of.get(prev[0]), seg_of.get(t)
                bx, by = prod.xy[idx_of[before]]
                ax, ay = prod.xy[idx_of[after]]
                gap = after - before
                chord = math.hypot(ax - bx, ay - by)
                seg_b = seg_of.get(before)
                seg_a = seg_of.get(after)
                # Chord speed alone cannot distinguish real travel through
                # the line from a large lateral teleport.  Sparse-event
                # consumers also need to know whether the last honest puck
                # segment was sustained or a one-frame false anchor.  Keep
                # this evidence on the shared, bracket-independent table so
                # every policy scores the same physical candidate.
                progress_sign = (
                    1.0 if ((attack == "right") == (direction == "inward"))
                    else -1.0
                )
                directional_speed = (
                    progress_sign * (ax - bx) / gap
                    if gap > 0 else float("inf")
                )
                before_support = prod.seg_support.get(seg_b, 0)
                after_support = prod.seg_support.get(seg_a, 0)
                out.append({
                    "t": (prev[0] + (line - x0) / (x - x0) * (t - prev[0])
                          if x != x0 else t),
                    "observation_gap_s": gap,
                    "emit_dt_s": t - prev[0],
                    "bridges_output_hole": (t - prev[0]) > cadence * 2.5,
                    # None when segment ids are absent (pre-2026-08-02
                    # payloads) — unknown is NOT "same segment"
                    "cross_segment": (None if sa is None or sb is None
                                      else sa != sb),
                    # fast-flight bridge evidence: implied
                    # chord speed of the DETECTOR bracket, whether both
                    # endpoint segments are known-distinct with real
                    # support, and the shot-prior placement alternative
                    "implied_speed_in_s": (chord / gap if gap > 0
                                           else float("inf")),
                    "directional_speed_in_s": directional_speed,
                    "before_segment_support": before_support,
                    "after_segment_support": after_support,
                    "before_t": before,
                    "after_t": after,
                    "before_xy": (bx, by),
                    "after_xy": (ax, ay),
                    "bridge_seg_ok": (
                        seg_b is not None and seg_a is not None
                        and seg_b != seg_a
                        and before_support >= BRIDGE_MIN_SEG_SUPPORT
                        and after_support >= BRIDGE_MIN_SEG_SUPPORT),
                    "t_shot_prior": min(max(
                        before + abs(bx - line) / BRIDGE_SHOT_PRIOR_IN_S,
                        before), after),
                    "attack": attack,
                    "direction": direction,
                })
        prev = (t, zone, x)
    return out
