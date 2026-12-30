"""How far the puck travelled out of the zone.

Moved verbatim from ``deephockeyvision.events.exit_features`` on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations

from deephockeyvision.events.zone_geometry import BLUE_LEFT, BLUE_RIGHT, _attacking_zone, _defending_side_by_period


def depth_out(x: float, own: str) -> float:
    """Signed inches OUTSIDE the own zone (negative = inside)."""
    return (x - BLUE_LEFT) if own == "left" else (BLUE_RIGHT - x)
