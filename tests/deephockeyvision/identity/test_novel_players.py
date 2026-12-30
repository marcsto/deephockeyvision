"""Players the crop net does not know under tonight's number."""
from types import SimpleNamespace

from deephockeyvision.identity.assign import novel_player_plan


def _p(pid, number, side="home"):
    return SimpleNamespace(player_id=pid, sweater_number=number, team_side=side)


def test_known_players_are_left_alone_and_the_feature_needs_a_map():
    roster = [_p(1, 17), _p(2, 71)]
    assert novel_player_plan(roster, None) == {}
    assert novel_player_plan(roster, {1: frozenset({17}), 2: frozenset({71, 8})}) == {}


def test_never_seen_player_has_no_alias():
    assert novel_player_plan([_p(1, 17), _p(9, 92)], {1: frozenset({17})}) == {9: ()}


def test_number_change_uses_the_old_number_unless_a_teammate_wears_it():
    trained = {1: frozenset({20}), 2: frozenset({22}), 3: frozenset({20})}
    # player 1 now wears 22; nobody dressed on his side wears 20 -> 20 is a usable alias
    assert novel_player_plan([_p(1, 22), _p(4, 9)], {**trained, 4: frozenset({9})}) == {1: (20,)}
    # a teammate wears 20 tonight -> the alias would steal his reads, so it is dropped
    assert novel_player_plan([_p(1, 22), _p(3, 20)], trained) == {1: ()}
    # the same number on the OTHER team does not block the alias
    assert novel_player_plan([_p(1, 22), _p(3, 20, "away")], trained) == {1: (20,)}
