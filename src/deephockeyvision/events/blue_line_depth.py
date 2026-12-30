"""Signed depth of a rink point past the attacking blue line.

Moved verbatim from ``deephockeyvision.events.player_only_probe`` on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations

from deephockeyvision.events.zone_geometry import BLUE_LEFT, BLUE_RIGHT, _zone_of


def _depth(x: float, attack: str) -> float:
    line = BLUE_RIGHT if attack == "right" else BLUE_LEFT
    return (x - line) if attack == "right" else (line - x)
