"""Motion must distinguish a free pass from a carry without using truth."""

import copy

import pytest

from deephockeyvision.possession.decoder import decode_segment, provenance
from deephockeyvision.possession.heuristic import V0, _rows, _segments, attach_teams, clip_stream
from deephockeyvision.possession.motion_control import MotionSpec, apply_motion_guard, relative_speed


def _frames(offsets, *, skating_speed=0., puck_state="tracked"):
    frames = []
    for k, offset in enumerate(offsets):
        x = 500 + skating_speed * k / 10
        entities = [{"type": "skater", "player_id": "a", "team_abbrev": "home", "x": x, "y": 400},
                    {"type": "skater", "player_id": "b", "team_abbrev": "away", "x": x + 70, "y": 420}]
        if offset is not None:
            puck = {"type": "puck", "x": x + offset, "y": 400}
            if puck_state is not None:
                puck["puck_state"] = puck_state
            entities.append(puck)
        frames.append({"time_sec": k / 10, "entities": entities})
    return frames


def _pred(frames, owners):
    states = [(f["time_sec"], "controlled" if pid else "unknown", pid,
               None if pid else "dead_play") for f, pid in zip(frames, owners)]
    return attach_teams({"frames": [{"t": t, "state": s, "player_id": p, "reason": r}
                                    for t, s, p, r in states],
                         "segments": _segments(states), "events": []}, frames)


def test_fast_pressured_carry_and_stationary_hold_survive():
    for speed in (0., 500.):
        frames = _frames([25 + k % 2 * 5 for k in range(15)], skating_speed=speed)
        baseline = decode_segment(frames, frozenset())
        original = copy.deepcopy(frames)
        pred = decode_segment(frames, frozenset(), motion_control=True)
        assert all(f["player_id"] == "a" for f in pred["frames"])
        assert pred["frames"] == baseline["frames"]
        assert pred["motion_control"]["removed_frames"] == 0
        assert frames == original


def test_free_pass_near_opponent_does_not_create_two_team_changes():
    # A controlled run by b surrounds a proximity-only run by a. The puck
    # sweeps by a at 250 in/s for the middle 0.4 s; no control is established.
    frames = _frames([90] * 5 + [-60, -35, -10, 15] + [90] * 5)
    base = _pred(frames, ["b"] * 5 + ["a"] * 4 + ["b"] * 5)
    original = copy.deepcopy(base)
    assert len(base["events"]) == 2
    pred = apply_motion_guard(frames, base, frozenset())
    assert all(f["player_id"] is None for f in pred["frames"][5:9])
    assert pred["events"] == []
    assert base == original
    assert sum(pred["occupancy_s"].values()) == pytest.approx(1.4)


def test_short_real_control_excludes_incoming_pass_and_outgoing_shot():
    frames = _frames([-900, -500, 20, 22, 18, 20, 600, 1200])
    base = _pred(frames, [None, None, "a", "a", "a", "a", None, None])
    pred = apply_motion_guard(frames, base, frozenset({"a"}))
    assert pred["frames"] == base["frames"]
    assert pred["goalie_controlled_s"] == .4


def test_release_is_trimmed_while_established_prefix_survives():
    frames = _frames([0] * 10 + [30, 60, 90, 120])
    # The fixed filler can extend a proximity run; motion checks the final
    # proposed control, including those extensions.
    pred = apply_motion_guard(frames, _pred(frames, ["a"] * 14), frozenset())
    assert all(f["player_id"] == "a" for f in pred["frames"][:8])
    assert all(f["state"] != "controlled" for f in pred["frames"][-3:])
    assert pred["motion_control"]["removed_frames"] >= 3


def test_remaining_subdwell_prefix_does_not_keep_control():
    frames = _frames([0, 0, 0, 30, 60, 90, 120])
    pred = apply_motion_guard(frames, _pred(frames, ["a"] * 7), frozenset())
    assert all(f["state"] != "controlled" for f in pred["frames"])
    assert pred["motion_control"]["reasons"]["subdwell_after_motion"] == 3


def test_motion_runs_after_filler_and_counts_only_retained_fills(monkeypatch):
    import numpy as np
    from deephockeyvision.possession import gapfill_model as gapfill

    frames = _frames([200 + 30 * k for k in range(8)])
    monkeypatch.setattr(gapfill, "clip_rows", lambda *args: (np.empty((0, 1)), [], [], []))
    monkeypatch.setattr(gapfill, "decide", lambda *args: {i: ("a", "home") for i in range(8)})
    filled = decode_segment(frames, frozenset(), gapfill_model=object())
    guarded = decode_segment(frames, frozenset(), gapfill_model=object(), motion_control=True)
    assert filled["fill_frames"] == 8
    assert guarded["fill_frames"] == 0
    assert all(f["state"] != "controlled" for f in guarded["frames"])


@pytest.mark.parametrize("state", ["coasted", "unknown"])
def test_predicted_motion_cannot_veto_control(state):
    frames = _frames([-60, -35, -10, 15, 40], puck_state=state)
    base = _pred(frames, ["a"] * 5)
    assert apply_motion_guard(frames, base, frozenset())["frames"] == base["frames"]


def test_sparse_or_missing_support_is_not_extrapolated():
    frames = _frames([-60, -35, None, 15, 40])
    base = _pred(frames, ["a"] * 5)
    assert apply_motion_guard(frames, base, frozenset())["frames"] == base["frames"]
    frames = _frames([-60, -35, -10, 15, 40])
    rows = _rows(frames)
    players = [{p: (x, y) for x, y, _, p in r["players"]} for r in rows]
    assert relative_speed(rows, players, 2, "a", start=0, end=5,
                          observed=[True, False, True, False, True]) is None
    assert relative_speed(rows, players, 2, "a", start=0, end=5,
                          observed=[True, True, False, True, True]) == pytest.approx(250)
    rows[2]["t"] += .03
    assert relative_speed(rows, players, 2, "a", start=0, end=5, observed=[True] * 5) is None


def test_absent_tracker_state_is_not_direct_support_in_mixed_input():
    frames = _frames([-60, -35, -10, 15, 40], puck_state=None)
    frames[0]["entities"][-1]["puck_state"] = "tracked"
    base = _pred(frames, ["a"] * 5)
    assert apply_motion_guard(frames, base, frozenset())["frames"] == base["frames"]


def test_guard_rejects_wrong_prediction_grid():
    frames = _frames([20] * 5)
    pred = _pred(frames, ["a"] * 5)
    pred["frames"][0]["t"] = .1
    with pytest.raises(ValueError, match="exact input grid"):
        apply_motion_guard(frames, pred, frozenset())


def test_default_matches_frozen_decoder_and_experimental_provenance_is_explicit():
    frames = _frames([-60, -35, -10, 15], puck_state=None)
    raw = attach_teams(clip_stream(frames), frames)
    assert decode_segment(frames, frozenset()) == {**raw, "fill_frames": 0}
    assert V0.sha() == "1d29b3b552"
    plain, shadow = provenance(None), provenance(None, motion_control=True)
    assert "motion_control" not in plain
    assert shadow["motion_control"]["status"] == "experimental"
    assert shadow["source_sha256"]["motion_control.py"]
    assert shadow["config_sha"] == plain["config_sha"]
    assert MotionSpec(180).sha() == MotionSpec(180.).sha()
    assert decode_segment([], frozenset(), motion_control=True)["frames"] == []
