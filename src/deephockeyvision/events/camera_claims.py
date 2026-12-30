"""Camera look-at crossings: the broadcast operator as an entry sensor.

The solved camera stores a per-frame look-at target (`target_xy_inches`).
The operator tracks the puck precisely when our detector is blind (hard
dumps, rims, board flights), so the target's blue-line crossings are an
independent claim source for zone entries. Measured on the 2024-25 HIGH dev
cohort: the target crosses inward within 2.5 s of truth on
136-145 of the 156 rows the puck cannot cover, |dt| p50 0.24 s, lag
centered. On the specimen that motivated this (`2024021029_865`, a 4.6 s
puck blackout), the target crossed at +0.35 s vs truth and even reproduced
the in-zone dwell to 0.05 s.

Continuity contract — "no time hole AND no target jump", deliberately NOT
"same segment_id" (2026-08-02): a scene cut teleports the
look-at target hundreds of inches, but the P1 smoother also flips
`segment_id` on mere gate flickers between temporally-adjacent, spatially
continuous samples — on `2024021029_865` the id changes at the exact
crossing frame with a 21 in step. Chaining on segment id alone rejects real
crossings; chaining on time+step rejects exactly the cuts.

A claim is confirmed only when the target then penetrates
``MIN_PENETRATION_IN`` into the zone without leaving or breaking the chain,
which kills line-hover jitter. Camera claims are meant as a SECOND source:
``suppress_near`` drops them wherever the puck already claims a crossing,
so the puck path stays authoritative when it speaks.
"""

from __future__ import annotations

import math

from deephockeyvision.events.zone_geometry import BLUE_LEFT, BLUE_RIGHT

# A hole in the gate-passed solve breaks continuity (trace cadence ~0.067 s).
CHAIN_MAX_DT_S = 0.25
# A scene cut teleports the target; real pans step 10-50 in/frame (745 in/s
# peak pan measured = 50 in/frame). 120 in per step is far above any pan.
TARGET_JUMP_IN = 120.0
# Confirm a crossing only when the target gets this deep before returning.
MIN_PENETRATION_IN = 60.0
# Keep camera claims only where the puck source is silent.
SUPPRESS_NEAR_PUCK_S = 1.5
# Debounce: one claim per line per second.
MIN_CLAIM_SPACING_S = 1.0
# Wrong-camera veto (found in an audit, `2024020520_1094` f288+): after a
# broadcast cut the solver falls back cold on the wrong camera, the RAW gate
# fails and prior deviation explodes (129 -> 1506 px there), yet the P1
# smoother's output trust stays True and keeps emitting targets — measured
# cohort-wide: 3,144 trusted frames (2.3%) over 192/816 clips are cold with
# prior deviation > 200 px. Cold solves with LOW deviation are kept — those
# are the legitimate rescues P1 exists for; warm high-deviation frames are
# untouched (the near-gate class).
COLD_PRIOR_DEV_MAX_PX = 200.0
# MEASURED AND REJECTED (2026-08-03): a sustained-cold-run veto (>=15
# processed frames regardless of deviation) for the residual wrong-camera
# class found on `2025030315` seg21 f105256+ (on-glass camera, cold,
# chamfer ~0, deviation oscillating BELOW 200). It killed the specimen and
# 6 full-game junk claims at flat recall — but cost the 2024-25 dev cohort
# 28 correct camera-found rows and −2.0 balanced points: long cold runs on
# goal clips are frequently the RIGHT camera riding out a hard pan, so
# persistence alone does not separate the classes. The low-deviation
# wrong-camera residual belongs to the upstream smoother/camera-ID work
# work, not to a claim-side heuristic.


def target_trace(cam_payload: dict) -> list[tuple[float, float, float]]:
    """(video_time_sec, x_in, y_in) of the look-at target, gate-passed only,
    excluding cold-restart frames whose solve disagrees hard with the prior
    (the wrong-camera class — see COLD_PRIOR_DEV_MAX_PX)."""
    rows = []
    for fr in cam_payload.get("frames") or []:
        t = fr.get("video_time_sec")
        if t is None or not fr.get("passed_gate"):
            continue
        cam = fr.get("camera") or {}
        if "cold" in str(fr.get("solve_mode") or ""):
            pd = cam.get("prior_deviation_px")
            if pd is not None and float(pd) > COLD_PRIOR_DEV_MAX_PX:
                continue
        tgt = cam.get("target_xy_inches")
        if tgt:
            rows.append((float(t), float(tgt[0]), float(tgt[1])))
    rows.sort()
    return rows


def camera_crossings(trace: list[tuple[float, float, float]], attack: str,
                     *, direction: str = "inward") -> list[float]:
    """Blue-line crossings of the look-at target, in video seconds.

    ``direction="inward"`` (entries): the target enters the ``attack`` zone
    and must penetrate ``MIN_PENETRATION_IN`` INSIDE to confirm.
    ``direction="outward"`` (exits): ``attack`` names the DEFENDED
    zone; the target leaves it and must get ``MIN_PENETRATION_IN`` OUTSIDE
    to confirm — the same state machine under a sign flip.

    Linear interpolation between the bracketing samples; a chain break
    (time hole or target jump) voids any unconfirmed crossing — a cut must
    never manufacture one.
    """
    if direction not in ("inward", "outward"):
        raise ValueError(f"direction must be inward|outward, got {direction!r}")
    line = BLUE_RIGHT if attack == "right" else BLUE_LEFT
    sign = 1.0 if attack == "right" else -1.0
    if direction == "outward":
        sign = -sign
    out: list[float] = []
    prev: tuple[float, float, float] | None = None
    pending: float | None = None
    for t, x, y in trace:
        if prev is not None:
            dt = t - prev[0]
            step = math.hypot(x - prev[1], y - prev[2])
            if not (0.0 < dt <= CHAIN_MAX_DT_S and step <= TARGET_JUMP_IN):
                pending = None
            else:
                if pending is None and sign * (prev[1] - line) <= 0 < sign * (x - line):
                    frac = (line - prev[1]) / (x - prev[1])
                    pending = prev[0] + frac * dt
                if pending is not None:
                    depth = sign * (x - line)
                    if depth >= MIN_PENETRATION_IN:
                        if not out or pending - out[-1] >= MIN_CLAIM_SPACING_S:
                            out.append(pending)
                        pending = None
                    elif depth <= 0.0:
                        pending = None
        prev = (t, x, y)
    return out


def suppress_near(camera_ts: list[float], puck_ts: list[float],
                  window_s: float = SUPPRESS_NEAR_PUCK_S) -> list[float]:
    """Camera claims surviving suppression by same-direction puck claims."""
    return [t for t in camera_ts
            if all(abs(t - p) > window_s for p in puck_ts)]


# Evidence hierarchy (`2024030157_160`): tracked puck outranks the
# camera — a player was waiting with the puck between the lines while the
# camera drifted deep. The refutation is FORWARD-LOOKING: what disproves an
# entry claim is the puck still being tracked clearly OUTSIDE the zone
# AFTER it. A symmetric window over-fires catastrophically (measured
# −2.85 pt balanced): on a real dump the wind-up is tracked 300 in outside
# less than a second BEFORE the camera whips across, so pre-claim outside
# evidence must never refute. Rule: among detector-backed samples in
# [t, t + WINDOW], take the LATEST; refute iff it is still > MARGIN
# outside. Blackouts (no samples) never refute; coasted samples never
# refute (tracker interpolation is not evidence).
PUCK_CONTRADICTION_WINDOW_S = 1.5
PUCK_CONTRADICTION_OUTSIDE_IN = 60.0


def contradicted_by_puck(t_video: float, tracked_tx: list[tuple[float, float]],
                         attack: str, *, direction: str = "inward",
                         window_s: float = PUCK_CONTRADICTION_WINDOW_S) -> bool:
    """True when tracked puck evidence AFTER the claim refutes it.

    Inward: refuted iff the latest tracked sample in the window is still
    well OUTSIDE the entered zone. Outward (``attack`` = defended zone):
    refuted iff it is still well INSIDE — the puck demonstrably never
    left. Same latest-sample forward-looking rule either way.
    """
    from deephockeyvision.events.zone_geometry import BLUE_LEFT as _L, BLUE_RIGHT as _R
    if direction not in ("inward", "outward"):
        raise ValueError(f"direction must be inward|outward, got {direction!r}")
    line = _R if attack == "right" else _L
    sign = 1.0 if attack == "right" else -1.0
    if direction == "outward":
        sign = -sign
    last = None
    for t, x in tracked_tx:
        if -0.1 <= t - t_video <= window_s:
            if last is None or t > last[0]:
                last = (t, x)
    return last is not None and sign * (last[1] - line) < -PUCK_CONTRADICTION_OUTSIDE_IN
