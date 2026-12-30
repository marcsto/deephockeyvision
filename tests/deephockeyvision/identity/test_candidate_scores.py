from types import SimpleNamespace

import numpy as np

from deephockeyvision.identity.assign import AssignConfig
from deephockeyvision.identity.candidate_scores import pooled_player_scores
from deephockeyvision.identity.game_roster import GamePlayer


def _player(pid: int, sweater: int, side: str, position: str = "C") -> GamePlayer:
    return GamePlayer(pid, sweater, position, side, 1, side.upper(), f"P{pid}")


def test_pooled_player_scores_preserves_roster_distribution():
    number = np.full(100, -20.0)
    number[12] = np.log(0.8)
    number[34] = np.log(0.2)
    evidence = SimpleNamespace(
        number_logp=number,
        team_logp=np.log(np.array([0.9, 0.1])),
        position_logp=np.log(np.array([0.05, 0.7, 0.25])),
    )

    scores = pooled_player_scores(
        evidence,
        [_player(1, 12, "home"), _player(2, 34, "away")],
        AssignConfig(),
    )

    assert set(scores) == {"1", "2"}
    assert abs(sum(scores.values()) - 1.0) < 1e-9
    assert scores["1"] > scores["2"]
