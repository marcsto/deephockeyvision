from deephockeyvision.tracking.ambiguity_router import (
    AmbiguityRouterConfig,
    coalesce_routed_windows,
    route_ambiguities,
)


def _track(tid, pid, xs, *, team="away"):
    return {
        "track_id": tid,
        "team": team,
        "identity": None if pid is None else {"player_id": pid, "join_purity": 0.7},
        "frames": [
            {"frame_index": fi, "x_in": x, "y_in": 100.0, "interpolated": False}
            for fi, x in enumerate(xs)
        ],
    }


def _evidence(n, cov, pur, conf, fis, *, team="away"):
    return {"n": n, "cov": cov, "pur": pur, "conf": conf, "fis": fis, "meta": (None, None, None, team)}


def test_routes_persistent_proximity_without_truth_inputs():
    baseline = {
        "tracks": [
            _track(10, 1, [0, 20, 40, 60, 80, 100, 120]),
            _track(11, 2, [200, 180, 160, 140, 120, 100, 80]),
        ]
    }
    rows, diagnostic = route_ambiguities(
        baseline,
        {},
        config=AmbiguityRouterConfig(
            enable_proximity=True, proximity_dist_in=100, proximity_min_frames=3, padding_frames=0
        ),
    )
    assert rows
    assert rows[0]["player_ids"] == ["1", "2"]
    assert "trajectory_proximity" in rows[0]["reasons"]
    assert diagnostic["reason_counts"]["trajectory_proximity"] >= 1


def test_routes_named_identity_conflict_from_raw_join():
    baseline = {"tracks": [_track(46, 30, range(100))]}
    raw = {(46, 17): _evidence(30, 0.3, 0.4, 0.98, list(range(20, 50)))}
    rows, _ = route_ambiguities(baseline, raw, config=AmbiguityRouterConfig(padding_frames=0))
    assert any(row["player_ids"] == ["17", "30"] for row in rows)
    assert any("identity_conflict" in row["reasons"] for row in rows)


def test_does_not_route_identity_conflict_from_tiny_alternate_share():
    baseline = {"tracks": [_track(46, 30, range(160))]}
    raw = {(46, 17): _evidence(18, 0.113, 0.122, 0.99, list(range(20, 38)))}
    rows, _ = route_ambiguities(baseline, raw, config=AmbiguityRouterConfig(padding_frames=0))
    assert not any("identity_conflict" in row["reasons"] for row in rows)


def test_routes_blocked_unnamed_owner_with_owner_alternative():
    baseline = {"tracks": [_track(19, None, range(100)), _track(46, 30, range(100))]}
    raw = {
        (19, 30): _evidence(80, 0.9, 0.99, 0.99, list(range(80))),
        (46, 30): _evidence(60, 0.6, 0.7, 0.99, list(range(40, 100))),
        (46, 17): _evidence(30, 0.3, 0.4, 0.98, list(range(10, 40))),
    }
    rows, _ = route_ambiguities(baseline, raw, config=AmbiguityRouterConfig(padding_frames=0))
    blocked = [row for row in rows if "blocked_identity_owner" in row["reasons"]]
    assert blocked
    assert blocked[0]["player_ids"] == ["17", "30"]
    assert set(blocked[0]["source_track_ids"]) == {19, 46}


def test_routes_single_player_recovery_scope_when_owner_has_no_alternative():
    baseline = {"tracks": [_track(19, None, range(100)), _track(46, 30, range(100))]}
    raw = {
        (19, 30): _evidence(80, 0.9, 0.99, 0.99, list(range(80))),
        (46, 30): _evidence(60, 0.6, 0.7, 0.99, list(range(40, 100))),
    }
    rows, _ = route_ambiguities(baseline, raw, config=AmbiguityRouterConfig(padding_frames=0))
    blocked = [row for row in rows if "blocked_identity_owner" in row["reasons"]]
    assert blocked
    assert blocked[0]["player_ids"] == ["30"]


def test_team_conflicting_raw_claim_is_not_routed():
    baseline = {"tracks": [_track(10, 1, range(50), team="home")]}
    raw = {(10, 2): _evidence(30, 0.7, 0.8, 0.99, list(range(30)), team="away")}
    rows, _ = route_ambiguities(baseline, raw, config=AmbiguityRouterConfig(proximity_min_frames=100))
    assert rows == []


def test_routes_close_endpoint_handoff_between_different_identities():
    left = _track(10, 1, range(10))
    right = _track(11, 2, range(10, 20))
    right["start_frame"] = 10
    right["end_frame"] = 19
    for offset, frame in enumerate(right["frames"], 10):
        frame["frame_index"] = offset
    left["start_frame"], left["end_frame"] = 0, 9
    rows, _ = route_ambiguities(
        {"tracks": [left, right]},
        {},
        config=AmbiguityRouterConfig(proximity_min_frames=100, padding_frames=0),
    )
    assert any("endpoint_handoff" in row["reasons"] for row in rows)


def test_endpoint_handoff_uses_decisive_classifier_team_over_stale_track_team():
    left = _track(10, 1, range(10), team="home")
    right = _track(11, 2, range(10, 20), team="home")
    right["clf"] = {"pred": "away", "probs": [0.0, 1.0, 0.0, 0.0]}
    right["start_frame"], right["end_frame"] = 10, 19
    for offset, frame in enumerate(right["frames"], 10):
        frame["frame_index"] = offset
    left["start_frame"], left["end_frame"] = 0, 9
    rows, _ = route_ambiguities(
        {"tracks": [left, right]},
        {},
        config=AmbiguityRouterConfig(proximity_min_frames=100, padding_frames=0),
    )
    assert not any("endpoint_handoff" in row["reasons"] for row in rows)


def _route_row(lo, hi, players):
    return {
        "frame_start": lo,
        "frame_end": hi,
        "player_ids": players,
        "source_track_ids": [1, 2],
        "reasons": ["endpoint_handoff"],
        "detail": {},
    }


def test_coalescing_never_merges_temporally_overlapping_disjoint_components():
    rows = [
        _route_row(100, 180, ["1", "2"]),
        _route_row(120, 200, ["3", "4"]),
    ]
    out = coalesce_routed_windows(rows, config=AmbiguityRouterConfig())
    assert len(out) == 2
    assert {tuple(row["player_ids"]) for row in out} == {("1", "2"), ("3", "4")}


def test_coalescing_joins_nearby_same_component_then_splits_with_context_overlap():
    rows = [
        _route_row(644, 735, ["1", "2"]),
        _route_row(762, 853, ["1", "2"]),
    ]
    out = coalesce_routed_windows(
        rows,
        config=AmbiguityRouterConfig(max_window_frames=180, window_overlap_frames=45),
    )
    assert [(row["frame_start"], row["frame_end"]) for row in out] == [
        (644, 823),
        (779, 853),
    ]
