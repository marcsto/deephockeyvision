"""identity.team_mode (2026-11-23): sweater numbers + the shift chart
decide whether the colour head's home/away is right, reversed or blind."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from deephockeyvision.identity import team_mode as tm
from deephockeyvision.identity.evidence import TrackletEvidence


def evidence(number, number_prob, home_prob, tid=0):
    number_p = np.full(100, (1 - number_prob) / 99)
    number_p[number] = number_prob
    team = np.array([home_prob, 1 - home_prob, 1e-3, 1e-3, 1e-3])
    team = team / team.sum()
    return TrackletEvidence(tracklet_id=tid, number_logp=np.log(number_p), team_logp=np.log(team),
                            position_logp=np.log(np.full(3, 1 / 3)), embedding=np.zeros(4),
                            frames_used=10, number_peak=number_prob)


def player(pid, number, side):
    return SimpleNamespace(player_id=pid, sweater_number=number, team_side=side)


# Home #24 and away #17 are on the ice; home #17 and away #24 are on the bench.
ROSTER = SimpleNamespace(players={1: player(1, 24, "home"), 2: player(2, 24, "away"),
                                  3: player(3, 17, "home"), 4: player(4, 17, "away")})


class Shifts:
    def player_ids_on_ice(self, period, elapsed, slack_sec=0.0):
        return {1, 4}


CLOCK = SimpleNamespace(valid=True, period=1, elapsed_at=lambda t: 100.0 + t)
SPANS = [(0.0, 2.0)] * 8


def batch(home_prob_for_24, home_prob_for_17, n=4):
    return ([evidence(24, 0.95, home_prob_for_24, i) for i in range(n)]
            + [evidence(17, 0.95, home_prob_for_17, n + i) for i in range(n)])


def test_votes_and_modes():
    right = tm.team_votes(batch(0.9, 0.1), SPANS, ROSTER, CLOCK, Shifts())
    assert (right["agree"], right["disagree"]) == (8, 0)
    assert tm.decide(right) == "normal"
    flipped = tm.team_votes(batch(0.1, 0.9), SPANS, ROSTER, CLOCK, Shifts())
    assert (flipped["agree"], flipped["disagree"]) == (0, 8)
    assert tm.decide(flipped) == "reversed"
    # Mixed verdicts: the head is no guide.
    assert tm.decide(Counter(agree=5, disagree=5, tracklets=10, head_home=5, head_away=5)) == "inseparable"
    assert tm.decide(Counter(agree=2, disagree=1, tracklets=3, head_home=2, head_away=1)) == "undecided"


def test_one_sided_head_is_inseparable():
    votes = Counter(tracklets=40, head_home=37, head_away=3, agree=20, disagree=17)
    assert tm.decide(votes) == "inseparable"


def test_unclear_numbers_and_numbers_on_both_benches_do_not_vote():
    unclear = [evidence(24, 0.5, 0.9, 0)]
    assert tm.team_votes(unclear, SPANS[:1], ROSTER, CLOCK, Shifts())["agree"] == 0
    both_on = SimpleNamespace(player_ids_on_ice=lambda period, elapsed, slack_sec=0.0: {1, 2})
    votes = tm.team_votes([evidence(24, 0.95, 0.9, 0)], SPANS[:1], ROSTER, CLOCK, both_on)
    assert votes["unresolved"] == 1 and votes["agree"] == 0


def test_apply_swaps_or_flattens_only_home_and_away():
    ev = batch(0.9, 0.9, n=1)
    before = [e.team_logp.copy() for e in ev]
    tm.apply_team_mode(ev, "reversed")
    for e, b in zip(ev, before):
        assert e.team_logp[0] == pytest.approx(b[1]) and e.team_logp[1] == pytest.approx(b[0])
        assert e.team_logp[2:] == pytest.approx(b[2:])
    tm.apply_team_mode(ev, "inseparable")
    for e in ev:
        assert e.team_logp[0] == pytest.approx(e.team_logp[1])
    assert tm.apply_team_mode(ev, "normal") == 0


def test_resolve_pools_earlier_votes_and_respects_the_rule():
    ev = batch(0.1, 0.9, n=1)  # two reversed votes: too few alone
    for rule in ("off", "join"):  # neither touches identity evidence
        untouched = tm.resolve(ev, SPANS[:2], ROSTER, CLOCK, Shifts(), rule=rule,
                               prior=Counter(agree=0, disagree=6, tracklets=6, head_home=3, head_away=3))
        assert untouched["mode"] == "normal" and untouched["tracklets_changed"] == 0
    alone = tm.resolve(batch(0.1, 0.9, n=1), SPANS[:2], ROSTER, CLOCK, Shifts(), rule="votes")
    assert alone["mode"] == "undecided"
    pooled = tm.resolve(ev, SPANS[:2], ROSTER, CLOCK, Shifts(), rule="votes",
                        prior=Counter(agree=0, disagree=6, tracklets=6, head_home=3, head_away=3))
    assert pooled["mode"] == "reversed" and pooled["votes"]["disagree"] == 2
    assert pooled["tracklets_changed"] == 2
    with pytest.raises(ValueError):
        tm.resolve(ev, SPANS[:2], ROSTER, CLOCK, Shifts(), rule="colour")


def test_production_rule_is_votes():
    """Production since 2026-12-08: "votes" checks both identity and join."""
    assert tm.TEAM_MODE_RULE == "votes"
    assert tm.identity_rule() == "votes" and tm.identity_rule("join") == "off"
