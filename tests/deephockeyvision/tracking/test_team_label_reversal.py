"""A clip whose track team labels are reversed wholesale (home team in white) keeps its names."""
from deephockeyvision.tracking.game_tracks import (
    DEFAULT_JOIN,
    detect_team_label_reversal,
    reverse_team_labels,
)


def _payload(preds):
    tracks = []
    for tid, pred in enumerate(preds):
        probs = {"home": [0.93, 0.05, 0.01, 0.01], "away": [0.05, 0.93, 0.01, 0.01], "ref": [0.02, 0.02, 0.95, 0.01]}[pred]
        tracks.append({"track_id": tid, "team": pred, "clf": {"pred": pred, "probs": list(probs)}, "frames": []})
    return {"tracks": tracks}


def _raw(sides, strong=True):
    cfg = DEFAULT_JOIN
    n = cfg.min_join_frames + 20 if strong else 0
    return {(tid, 1000 + tid): {"n": n, "cov": 1.0, "pur": 1.0, "conf": 0.99, "meta": (1000 + tid, tid, f"P{tid}", side)}
            for tid, side in enumerate(sides)}


def test_wholesale_conflict_is_a_reversal():
    payload = _payload(["home"] * 4 + ["away"] * 4)
    check = detect_team_label_reversal(payload, _raw(["away"] * 4 + ["home"] * 4), DEFAULT_JOIN)
    assert check == {"agree": 0, "conflict": 8, "reversed": True}


def test_a_few_conflicts_are_not_a_reversal():
    payload = _payload(["home"] * 6 + ["away"] * 6)
    sides = ["home"] * 5 + ["away"] + ["away"] * 5 + ["home"]
    check = detect_team_label_reversal(payload, _raw(sides), DEFAULT_JOIN)
    assert check["agree"] == 10 and check["conflict"] == 2 and check["reversed"] is False


def test_weak_candidates_and_too_few_conflicts_do_not_count():
    payload = _payload(["home", "away", "home"])
    assert detect_team_label_reversal(payload, _raw(["away", "home", "away"], strong=False), DEFAULT_JOIN) is None
    assert detect_team_label_reversal(payload, _raw(["away", "home", "away"]), DEFAULT_JOIN)["reversed"] is False


def test_reverse_swaps_labels_and_probabilities_but_not_refs():
    payload = _payload(["home", "away", "ref"])
    assert reverse_team_labels(payload) == 2
    home, away, ref = payload["tracks"]
    assert home["team"] == "away" and home["clf"]["pred"] == "away" and home["clf"]["probs"][:2] == [0.05, 0.93]
    assert away["team"] == "home" and away["clf"]["pred"] == "home" and away["clf"]["probs"][:2] == [0.93, 0.05]
    assert ref["team"] == "ref" and ref["clf"]["pred"] == "ref"


def test_blind_colour_labels_take_the_team_from_the_name():
    """identity.team_mode "inseparable" (2026020251: both teams in colour, 92% of
    tracks "home"): named tracks take their player's team, unnamed ones become unknown."""
    from deephockeyvision.tracking.game_tracks import label_teams_from_names

    payload = _payload(["home", "home", "home", "ref"])
    payload["tracks"][0]["identity"] = {"player_id": 1, "team_side": "away"}
    payload["tracks"][1]["identity"] = {"player_id": 2, "team_side": "home"}
    assert label_teams_from_names(payload) == 1
    named_away, named_home, unnamed, ref = payload["tracks"]
    assert named_away["team"] == "away" and named_away["clf"]["pred"] == "away"
    assert named_home["team"] == "home"
    assert unnamed["team"] == "unknown" and unnamed["clf"]["pred"] == "unknown"
    assert ref["team"] == "ref" and ref["clf"]["pred"] == "ref"


def test_colour_label_verdict_three_ways(monkeypatch):
    """Under the "join" rule the join reads the colour labels as normal, reversed
    or blind; under "off" only the legacy reversal exists."""
    from deephockeyvision.identity import team_mode
    from deephockeyvision.tracking.game_tracks import team_label_verdict

    balanced = {"home_tracks": 50, "away_tracks": 50}
    one_sided = {"home_tracks": 92, "away_tracks": 8}
    monkeypatch.setattr(team_mode, "TEAM_MODE_RULE", "join")
    assert team_label_verdict({"agree": 40, "conflict": 2, **balanced}) == "normal"
    assert team_label_verdict({"agree": 1, "conflict": 30, **balanced}) == "reversed"
    assert team_label_verdict({"agree": 20, "conflict": 18, **balanced}) == "blind"
    assert team_label_verdict({"agree": 40, "conflict": 2, **one_sided}) == "blind"
    monkeypatch.setattr(team_mode, "TEAM_MODE_RULE", "off")
    assert team_label_verdict({"agree": 20, "conflict": 18, **one_sided}) == "normal"
    assert team_label_verdict({"agree": 1, "conflict": 30, **balanced}) == "reversed"
