"""Experimental, truth-free relative-motion veto of proximity-based control.

Offline only: uses a local window of four or five observations. A robust
puck-minus-player velocity challenges existing control; it never chooses a
new owner. Apply AFTER the fixed gap-filler so fills cannot undo the veto.
The production default decoder is unchanged.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from statistics import median

from deephockeyvision.possession import config
from deephockeyvision.possession.heuristic import (
    STEP_S, V0, _rows, _segments, _speeds, attach_teams,
)


@dataclass(frozen=True)
class MotionSpec:
    max_relative_speed_in_s: float = 180.0

    def __post_init__(self):
        object.__setattr__(self, "max_relative_speed_in_s", float(self.max_relative_speed_in_s))
        if not math.isfinite(self.max_relative_speed_in_s) or self.max_relative_speed_in_s <= 0:
            raise ValueError("Relative-speed limit must be finite and positive")

    def manifest(self) -> dict:
        return {"version": "relative_motion_v003", **asdict(self),
                "window_samples": 5, "min_samples": 4, "step_sec": STEP_S,
                "window_boundary": "inside_proposed_control_run",
                "motion_support": "raw_observations_or_tracked_only",
                "min_dwell_sec": V0.min_dwell_s,
                "placement": "after_gapfill", "status": "experimental"}

    def sha(self) -> str:
        return hashlib.sha256(json.dumps(self.manifest(), sort_keys=True).encode()).hexdigest()[:10]


MOTION_V1 = MotionSpec()


def relative_speed(rows: list[dict], players: list[dict], i: int, pid: str, *,
                   start: int, end: int, observed: list[bool]) -> float | None:
    """Median pairwise x/y slopes, staying inside the proposed control run.

    Missing puck/player samples, nonfinite positions and grid gaps provide no
    veto evidence. Coasts never count as independent observations; at least
    four directly supported puck samples must remain. No interpolation,
    endpoint extrapolation or truth inputs.
    Using relative position preserves rapid skating with a carried puck.
    Constraining the fit to the run excludes the incoming pass / released
    shot outside its boundaries, which otherwise erases real short controls.
    ``end`` is exclusive; shifting the window keeps support at either edge.
    """
    if end - start < 4:
        return None
    lo = max(start, min(i - 2, end - 5))
    hi = min(end, lo + 5)
    points = []
    for j in range(lo, hi):
        puck, player = rows[j]["puck"], players[j].get(pid)
        if puck is None or player is None:
            return None
        if j > lo and abs(rows[j]["t"] - rows[j - 1]["t"] - STEP_S) > 1e-4:
            return None
        x, y = puck[0] - player[0], puck[1] - player[1]
        if not all(math.isfinite(v) for v in (x, y, rows[j]["t"])):
            return None
        if observed[j]:
            points.append((rows[j]["t"], x, y))
    if len(points) < 4:
        return None
    slopes = [((b[1] - a[1]) / (b[0] - a[0]), (b[2] - a[2]) / (b[0] - a[0]))
              for k, a in enumerate(points) for b in points[k + 1:]]
    return math.hypot(median(s[0] for s in slopes), median(s[1] for s in slopes))


def apply_motion_guard(frames: list[dict], pred: dict, goalies: frozenset[str], *,
                       spec: MotionSpec = MOTION_V1) -> dict:
    """Veto incompatible motion, enforce unchanged dwell, rebuild ALL events.

    A rejected observed control becomes free puck, not a fabricated battle.
    Surviving fragments of an affected control run must still clear 0.4 s.
    Unknown/dead-play samples are never turned into control or free puck.
    Inputs and the unguarded stream are not mutated.
    """
    rows = _rows(frames)
    pf = pred["frames"]
    if len(rows) != len(pf) or any(abs(r["t"] - f["t"]) > .00051 for r, f in zip(rows, pf)):
        raise ValueError("Motion guard requires the prediction's exact input grid")
    players = [{pid: (x, y) for x, y, _team, pid in r["players"]} for r in rows]
    # Position-only input has no tracker-state field. Once an input supplies
    # tracker states, absent/unknown values fail closed too. Production coasts
    # are predictions and can invent relative travel through a true carry.
    puck_at = {round(float(f["time_sec"]), 6): next(
        (e for e in f.get("entities", [])
         if e.get("type") == "puck" or str(e.get("entity_id")) == "puck"), {})
        for f in frames if f.get("time_sec") is not None}
    tracked_input = any("puck_state" in e for e in puck_at.values())
    observed = [bool(puck_at.get(round(r["t"], 6))) and
                (not tracked_input or puck_at[round(r["t"], 6)].get("puck_state") == "tracked")
                for r in rows]
    speeds = _speeds(rows, V0)
    rejected: dict[int, str] = {}
    evidence = []
    # Recheck only affected original runs. Do not globally change old censoring
    # or missingness behavior as an accidental second experimental variable.
    i = 0
    while i < len(pf):
        if pf[i]["state"] != config.CONTROLLED:
            i += 1
            continue
        j = i + 1
        while (j < len(pf) and pf[j]["state"] == config.CONTROLLED
               and pf[j]["player_id"] == pf[i]["player_id"]
               and pf[j]["t"] - pf[j - 1]["t"] <= STEP_S + 1e-4):
            j += 1
        for k in range(i, j):
            f = pf[k]
            speed = relative_speed(rows, players, k, str(f["player_id"]),
                                   start=i, end=j, observed=observed)
            if speed is not None and speed > spec.max_relative_speed_in_s:
                rejected[k] = "relative_motion"
                evidence.append({"t": f["t"], "player_id": f["player_id"],
                                 "relative_speed_in_s": round(speed, 3)})
        if any(k in rejected for k in range(i, j)):
            k = i
            while k < j:
                if k in rejected:
                    k += 1
                    continue
                end = k + 1
                while end < j and end not in rejected:
                    end += 1
                if pf[end - 1]["t"] - pf[k]["t"] + STEP_S < V0.min_dwell_s - 1e-9:
                    for n in range(k, end):
                        rejected[n] = "subdwell_after_motion"
                k = end
        i = j

    states = []
    for i, f in enumerate(pf):
        state, pid, reason = f["state"], f["player_id"], f["reason"]
        if i in rejected:
            pid = None
            if rows[i]["puck"] is None:
                state, reason = config.UNKNOWN, "puck_dropout"
            else:
                state = (config.IN_FLIGHT if (speeds.get(i) or 0) >= V0.flight_speed else config.LOOSE)
                reason = None
        states.append((f["t"], state, pid, reason))
    segments = _segments(states)
    occupancy = Counter()
    for _t, state, _pid, _reason in states:
        occupancy[state] += STEP_S
    return attach_teams({**pred,
        "frames": [{"t": t, "state": s, "player_id": pid, "reason": reason}
                   for t, s, pid, reason in states],
        "segments": segments,
        "occupancy_s": {k: round(v, 2) for k, v in sorted(occupancy.items())},
        "goalie_controlled_s": round(sum(STEP_S for _, s, pid, _ in states
                                         if s == config.CONTROLLED and pid in goalies), 2),
        "motion_control": {**spec.manifest(), "config_sha": spec.sha(),
                           "removed_frames": len(rejected), "reasons": dict(Counter(rejected.values())),
                           "evidence": evidence},
    }, frames)
