"""Players and puck around a blue-line crossing.

Moved verbatim from ``deephockeyvision.events.entry_features`` on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations



FEATURES_VERSION = "entry_features_v002"


PRE_S, POST_S = 3.0, 2.0          # window around the crossing for kinematics


def _puck_xy(frame: dict):
    for e in frame.get("entities") or []:
        if e.get("type") == "puck":
            return float(e["x"]), float(e["y"])
    return None


def _players(frame: dict):
    out = []
    for e in frame.get("entities") or []:
        if e.get("type") != "puck":
            out.append(
                (float(e["x"]), float(e["y"]), e.get("team_abbrev"), e.get("player_id"),
                 e.get("sweater_number"))
            )
    return out
