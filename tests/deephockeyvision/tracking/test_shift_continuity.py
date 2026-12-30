"""Regression cases for a confident off-shift read followed by a short overlapping handoff."""

from copy import deepcopy

import pytest

from deephockeyvision.identity.assign import AssignConfig
from deephockeyvision.identity.shift_charts import Shift, ShiftChart
from deephockeyvision.tracking.continuity import (
    ContinuityConfig,
    _link_shift_prefixes,
    apply_continuity,
)
from deephockeyvision.tracking.game_tracks import (
    _filter_off_ice_identity_segment,
    _segment_elapsed_fn,
)


def _chart():
    return ShiftChart("test", [Shift(91, 1, 1, 666, 705), Shift(64, 1, 1, 616, 679)])


def _segment():
    return {
        "segment": 5,
        "period": 1,
        "video_span_sec": [980, 1000],
        "game_clock_elapsed_span": [644, 664],
    }


def test_cached_and_new_assignment_use_the_same_opt_in(monkeypatch):
    seg = _segment()
    # A 30 fps recording. A later sample within the buffer protects the second claim.
    seg["tracklets"] = [
        {
            "player_id": 91,
            "status": "player",
            "confidence": 0.98,
            "team_side": "away",
            "frames": [[int(t * 30), 0, 0, 4, 4, 0] for t in (988, end)],
        }
        for end in (990, 993)
    ]
    monkeypatch.delenv("HOCKEYVISION_STRICT_SHIFT_EXCLUSION", raising=False)
    assert not AssignConfig().availability_hard_exclude
    assert _filter_off_ice_identity_segment(seg, _chart()) is seg
    monkeypatch.setenv("HOCKEYVISION_STRICT_SHIFT_EXCLUSION", "1")
    assert AssignConfig().availability_hard_exclude
    filtered = _filter_off_ice_identity_segment(seg, _chart())
    assert [t["player_id"] for t in filtered["tracklets"]] == [None, 91]
    assert seg["tracklets"][0]["player_id"] == 91
    assert _filter_off_ice_identity_segment(seg, None) is seg


def _tracks():
    def track(tid, start, stop):
        return {
            "track_id": tid,
            "team": "away",
            "clf": {"pred": "away"},
            "identity": None,
            "frames": [
                {
                    "frame_index": i,
                    "video_time_sec": 988 + i / 15,
                    "interpolated": False,
                    "x_in": 600 - i * 5,
                    "y_in": 300 + i * 6,
                }
                for i in range(start, stop)
            ],
        }

    a, b = track(163, 0, 33), track(164, 26, 71)
    for r in a["frames"][26:-1]:
        r["interpolated"] = True
    b["identity"] = {
        "player_id": 64,
        "join_frames": 30,
        "join_purity": 0.96,
        "assign_confidence": 0.99,
        "name": "Reinbacher",
        "team_side": "away",
    }
    return {
        "tracks": [a, b],
        "n_tracks": 2,
        "frames": [{"frame_index": i, "video_time_sec": 988 + i / 15, "players": []} for i in range(71)],
    }


def test_overlapping_tail_becomes_one_continuous_player(monkeypatch):
    monkeypatch.setenv("HOCKEYVISION_SHIFT_CONTINUITY", "1")
    payload = _tracks()
    stats = apply_continuity(
        payload,
        ContinuityConfig(enabled=True, p1b_enabled=True),
        shifts=_chart(),
        identity_seg=_segment(),
    )
    assert stats["shift_prefixes"] == 1
    assert len(payload["tracks"]) == 1
    merged = payload["tracks"][0]
    assert merged["identity"]["player_id"] == 64
    assert [r["frame_index"] for r in merged["frames"]] == list(range(71))


@pytest.mark.parametrize(
    "case",
    [
        "rival",
        "team",
        "goalie",
        "offshift",
        "named",
        "distant",
        "no_observation",
        "weak",
        "inherited",
        "blocked",
    ],
)
def test_prefix_abstains_on_ambiguous_or_unsupported_links(case):
    payload = _tracks()
    a, b = payload["tracks"]
    if case == "rival":
        payload["tracks"].append(dict(deepcopy(b), track_id=165))
    elif case == "team":
        a["team"] = "home"
    elif case == "goalie":
        b["identity"]["is_goalie"] = True
    elif case == "offshift":
        b["identity"]["player_id"] = 91
    elif case == "named":
        a["identity"] = {"player_id": 14}
    elif case == "distant":
        a["frames"][-1]["x_in"] += 50
    elif case == "no_observation":
        a["frames"][-1]["interpolated"] = True
    elif case == "weak":
        b["identity"]["assign_confidence"] = 0.5
    elif case == "inherited":
        b["identity"]["inherited"] = True
    elif case == "blocked":
        a["identity_blocked"] = {"reason": "exclusivity"}
    original = deepcopy(payload)
    assert not _link_shift_prefixes(payload, _chart(), _segment_elapsed_fn(_segment()))
    assert payload == original


def test_period_conflict_requires_distinct_stoppages_and_a_clear_alternative():
    from deephockeyvision.identity.shift_charts import conflicting_periods

    plays = [
        {"typeDescKey": "stoppage", "periodDescriptor": {"number": p}, "timeInPeriod": f"{minute:02}:{sec}"}
        for p, sec in [(1, "20"), (2, "01")]
        for minute in range(1, 9)
    ]
    segments = [{"period": 1, "game_clock_elapsed_span": [0, 60 * i]} for i in range(1, 9)]
    assert conflicting_periods(segments, {"plays": plays})
    assert not conflicting_periods(segments[:2] * 10, {"plays": plays})
    assert not conflicting_periods([dict(s, period=2) for s in segments], {"plays": plays})
    assert not conflicting_periods(segments, {"plays": []})


def test_conflicting_period_disables_the_new_checks(monkeypatch):
    from deephockeyvision.identity.shift_charts import shot_pass_action

    chart = _chart()
    chart.clock_conflict = True
    seg = _segment()
    seg["tracklets"] = [
        {
            "player_id": 91,
            "status": "player",
            "confidence": 0.99,
            "frames": [[29640, 0, 0, 4, 4, 0], [29700, 0, 0, 4, 4, 0]],
        }
    ]
    monkeypatch.setenv("HOCKEYVISION_STRICT_SHIFT_EXCLUSION", "1")
    monkeypatch.setenv("HOCKEYVISION_SHIFT_CONTINUITY", "1")
    assert _filter_off_ice_identity_segment(seg, chart) is seg
    assert shot_pass_action(chart, 91, 1, 653, 0.1, 2.34) is None
    result = apply_continuity(
        _tracks(), ContinuityConfig(enabled=True, p1b_enabled=True), shifts=chart, identity_seg=seg
    )
    assert not result.get("shift_prefixes")
