"""Blue-line positions, zone of a rink point, and which end each team attacks per period.

Moved verbatim from another module on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations

import json
from pathlib import Path


BLUE_LEFT = 900.0


BLUE_RIGHT = 1500.0


def _defending_side_by_period(pbp_path: Path) -> dict[int, str]:
    try:
        pbp = json.loads(pbp_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    out: dict[int, str] = {}
    for play in pbp.get("plays") or []:
        period = (play.get("periodDescriptor") or {}).get("number")
        side = play.get("homeTeamDefendingSide")
        if period and side and period not in out:
            out[period] = side
    return out


def _attacking_zone(team_is_home: bool, defending_side: str) -> str:
    home_attacks = "right" if defending_side == "left" else "left"
    return home_attacks if team_is_home else ("left" if home_attacks == "right" else "right")


def _zone_of(x: float, attack: str) -> str:
    """'outside' / 'inside' the attacking zone, or 'neutral band'."""
    if attack == "right":
        return "inside" if x > BLUE_RIGHT else "outside"
    return "inside" if x < BLUE_LEFT else "outside"
