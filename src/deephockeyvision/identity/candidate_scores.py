"""Production-safe roster posteriors from pooled crop evidence.

These scores deliberately exclude shifts, cross-track exclusions, and the
game gallery.  They preserve the local number/team/position evidence that the
final assignment solver otherwise collapses to one name, so a downstream
identity graph can reconsider a small ambiguous component without ground-truth tracking data.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from deephockeyvision.identity.assign import AssignConfig, TEAM_SIDE_INDEX
from deephockeyvision.identity.game_roster import GamePlayer


def pooled_player_scores(
    evidence,
    players: Iterable[GamePlayer],
    config: AssignConfig,
) -> dict[str, float]:
    """Return a normalized roster distribution for one pooled tracklet."""
    roster = list(players)
    if not roster:
        return {}
    logits: list[float] = []
    for player in roster:
        sweater = int(player.sweater_number)
        value = config.w_number * float(evidence.number_logp[sweater]) if 0 <= sweater < 100 else -20.0
        value += config.w_team * float(evidence.team_logp[TEAM_SIDE_INDEX[player.team_side]])
        if player.is_goalie:
            value += config.w_position * float(evidence.position_logp[0])
        else:
            skater = float(np.logaddexp(evidence.position_logp[1], evidence.position_logp[2]))
            value += config.w_position * skater
        logits.append(value)

    peak = max(logits)
    weights = [math.exp(max(value - peak, -60.0)) for value in logits]
    total = sum(weights)
    return {str(player.player_id): weight / total for player, weight in zip(roster, weights)}
