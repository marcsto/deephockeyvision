import numpy as np
import pytest

from deephockeyvision.identity.assign import AssignConfig, solve
from deephockeyvision.identity.clock import GameClock
from deephockeyvision.identity.evidence import TrackletEvidence, pool_evidence, sample_frame_indices
from deephockeyvision.identity.game_roster import GameRoster
from deephockeyvision.identity.shift_charts import ShiftChart


# ---------------------------------------------------------------------------
# evidence pooling
# ---------------------------------------------------------------------------


def test_pool_evidence_weights_confident_frames():
    flat = np.full(100, 0.01)
    confident = np.full(100, 0.001)
    confident[24] = 0.901
    number = np.stack([flat, confident])
    team = np.asarray([[0.5, 0.5], [0.9, 0.1]])
    position = np.asarray([[0.1, 0.4, 0.5], [0.05, 0.45, 0.5]])
    emb = np.asarray([[1.0, 0.0], [1.0, 0.0]])
    evidence = pool_evidence(0, number, team, position, emb)
    best, p = evidence.best_number
    assert best == 24
    assert evidence.number_peak == pytest.approx(0.901)
    assert np.isclose(np.linalg.norm(evidence.embedding), 1.0)
    assert np.isclose(np.exp(evidence.number_logp).sum(), 1.0, atol=1e-5)


def test_sample_frame_indices_caps():
    assert sample_frame_indices(9, max_samples=40, stride=3) == [0, 3, 6]
    picks = sample_frame_indices(600, max_samples=40, stride=3)
    assert len(picks) == 40
    assert picks[0] == 0 and picks[-1] == 597


# ---------------------------------------------------------------------------
# assignment
# ---------------------------------------------------------------------------


def _roster() -> GameRoster:
    def row(pid, sweater, pos):
        return {"playerId": pid, "sweaterNumber": sweater, "position": pos, "name": {"default": f"P{pid}"}}

    boxscore = {
        "id": 2024029999,
        "awayTeam": {"id": 5, "abbrev": "PIT"},
        "homeTeam": {"id": 7, "abbrev": "BUF"},
        "playerByGameStats": {
            "awayTeam": {"forwards": [row(101, 24, "C"), row(102, 71, "L")], "defense": [], "goalies": [row(103, 30, "G")]},
            "homeTeam": {"forwards": [row(201, 24, "C")], "defense": [row(202, 4, "D")], "goalies": [row(203, 1, "G")]},
        },
    }
    return GameRoster.from_payloads(boxscore, [])


def _evidence(tid, sweater=None, side=None, goalie=False, strength=6.0):
    number = np.full(100, -np.log(100.0))
    if sweater is not None:
        number = np.full(100, -strength - np.log(100.0))
        number[sweater] = -0.05
    team = np.log([0.5, 0.5])
    if side is not None:
        team = np.log([0.9, 0.1]) if side == "home" else np.log([0.1, 0.9])
    position = np.log([0.8, 0.1, 0.1]) if goalie else np.log([0.02, 0.49, 0.49])
    emb = np.zeros(8)
    emb[tid % 8] = 1.0
    return TrackletEvidence(tid, number, team, position, emb, frames_used=10, number_peak=0.9)


def test_strong_number_and_team_assigns():
    roster = _roster()
    result = solve([_evidence(0, sweater=24, side="away")], [(0.0, 3.0)], roster, None, None)
    assert result[0].player_id == 101
    assert result[0].confidence > 0.5


def test_team_resolves_duplicate_sweaters():
    # #24 exists on both sides; team evidence picks home's.
    roster = _roster()
    result = solve([_evidence(0, sweater=24, side="home")], [(0.0, 3.0)], roster, None, None)
    assert result[0].player_id == 201


def test_overlapping_tracklets_never_share():
    roster = _roster()
    evidences = [_evidence(0, sweater=24, side="away"), _evidence(1, sweater=24, side="away")]
    result = solve(evidences, [(0.0, 5.0), (2.0, 7.0)], roster, None, None)
    ids = [r.player_id for r in result]
    assert 101 in ids
    assert ids.count(101) == 1  # the other gets something else / unknown


def test_relax_exclusions_same_identity_evidence():
    """t650/t649: two overlapping tracklets both confidently #9-away are one
    player (duplicate-spawn handoff) — the rival edge is dropped so both can
    hold him instead of one stranding at margin -5.7."""
    from deephockeyvision.identity.assign import relax_exclusions_by_evidence

    same_a = _evidence(0, sweater=24, side="away")
    same_b = _evidence(1, sweater=24, side="away")
    other_team = _evidence(2, sweater=24, side="home")
    weak = _evidence(3)  # flat number evidence
    exclusions = {0: {1, 2, 3}, 1: {0}, 2: {0}, 3: {0}}
    relaxed = relax_exclusions_by_evidence(exclusions, [same_a, same_b, other_team, weak])
    assert 1 not in relaxed[0] and 0 not in relaxed[1]  # same team+number: relaxed
    assert 2 in relaxed[0] and 0 in relaxed[2]  # same number, other team: rivals
    assert 3 in relaxed[0]  # weak evidence: rivals

    # End-to-end: both now resolve to the SAME player.
    result = solve(
        [same_a, same_b],
        [(0.0, 5.0), (2.0, 7.0)],
        _roster(),
        None,
        None,
        exclusions=relaxed,
    )
    by_id = {r.tracklet_id: r for r in result}
    assert by_id[0].player_id == 101 and by_id[1].player_id == 101


def test_disjoint_fragments_may_share():
    roster = _roster()
    evidences = [_evidence(0, sweater=24, side="away"), _evidence(1, sweater=24, side="away")]
    result = solve(evidences, [(0.0, 3.0), (6.0, 9.0)], roster, None, None)
    assert [r.player_id for r in result] == [101, 101]


def test_flat_evidence_goes_unknown():
    roster = _roster()
    result = solve([_evidence(0)], [(0.0, 3.0)], roster, None, None)
    assert result[0].player_id is None
    assert result[0].source == "unknown"


def test_goalie_position_evidence():
    roster = _roster()
    # Number unreadable, but home + goalie -> home's only goalie (#1).
    result = solve([_evidence(0, side="home", goalie=True)], [(0.0, 3.0)], roster, None, None)
    assert result[0].player_id == 203


def test_spatial_exclusions_duplicate_tracklets_share_player():
    from deephockeyvision.identity.assign import compute_exclusions

    # a and b co-exist at frame 10 with near-identical boxes (duplicate);
    # c co-exists with both but far away (a real rival).
    boxes = {
        0: {8: (100, 100, 150, 200), 10: (110, 100, 160, 200)},
        1: {10: (112, 102, 158, 198), 12: (120, 100, 170, 200)},
        2: {10: (600, 400, 650, 500), 12: (610, 400, 660, 500)},
    }
    exclusions = compute_exclusions(boxes)
    assert 1 not in exclusions[0] and 0 not in exclusions[1]  # duplicates: not rivals
    assert 2 in exclusions[0] and 2 in exclusions[1]  # distinct player: rivals

    # The engine then lets both duplicate tracklets take the same player.
    roster = _roster()
    evidences = [_evidence(0, sweater=24, side="away"), _evidence(1, sweater=24, side="away")]
    result = solve(
        evidences, [(0.0, 5.0), (2.0, 7.0)], roster, None, None,
        exclusions={0: set(), 1: set()},
    )
    assert [r.player_id for r in result] == [101, 101]


def test_swap_repair_frees_stranded_strong_claim():
    """A garbage rival must not hold a candidate against 0.9 evidence."""
    roster = _roster()
    strong = _evidence(0, sweater=71, side="away")  # away #71 = pid 102
    garbage = _evidence(1)  # flat evidence
    # Overlapping (rivals). Force the bad equilibrium the ICM can reach by
    # checking the final result regardless of sweep order: the strong claim
    # must end with the player.
    for seed in range(6):
        result = solve(
            [strong, garbage], [(0.0, 5.0), (2.0, 7.0)], roster, None, None, seed=seed
        )
        by_id = {r.tracklet_id: r for r in result}
        assert by_id[0].player_id == 102, f"seed {seed}: strong claim stranded"
        assert by_id[1].player_id != 102


def test_availability_breaks_number_tie():
    roster = _roster()
    shifts = ShiftChart.from_payload(
        {
            "data": [
                # Away #24 (101) IS on the ice at the clip time; away #71 (102) is not.
                {"playerId": 101, "teamId": 5, "period": 2, "startTime": "05:00", "endTime": "06:00", "typeCode": 517},
                {"playerId": 102, "teamId": 5, "period": 2, "startTime": "10:00", "endTime": "11:00", "typeCode": 517},
            ]
        },
        game_id="2024029999",
    )
    clock = GameClock(
        clip_id="x", valid=True, period=2, period_type="REG", period_length_sec=1200.0, offset_sec=880.0, inliers=9
    )
    # elapsed at t=0 is 1200-880 = 320s = 05:20 -> inside 101's shift.
    evidence = _evidence(0, side="away")  # no number evidence at all
    result = solve([evidence], [(0.0, 3.0)], roster, clock, shifts, AssignConfig(unknown_cost=8.0))
    assert result[0].player_id in (101, 103)  # on-ice away players (goalie has no shifts -> penalized too)
    assert result[0].player_id == 101


def _offshift_fixture():
    """Away #71 (102) has his shift minutes away; away #24 (101) is on the ice."""
    roster = _roster()
    shifts = ShiftChart.from_payload(
        {
            "data": [
                {"playerId": 101, "teamId": 5, "period": 2, "startTime": "05:00", "endTime": "06:00", "typeCode": 517},
                {"playerId": 102, "teamId": 5, "period": 2, "startTime": "10:00", "endTime": "11:00", "typeCode": 517},
            ]
        },
        game_id="2024029999",
    )
    clock = GameClock(
        clip_id="x", valid=True, period=2, period_type="REG", period_length_sec=1200.0, offset_sec=880.0, inliers=9
    )
    # Confident (wrong-body) #71 read: soft availability (w=4) loses to the
    # number evidence, which is exactly the wrong_office failure.
    evidence = _evidence(0, sweater=71, side="away")
    return roster, shifts, clock, evidence


def test_hard_exclude_blocks_confident_offshift_misread():
    roster, shifts, clock, evidence = _offshift_fixture()
    soft = solve([evidence], [(0.0, 3.0)], roster, clock, shifts, AssignConfig())
    assert soft[0].player_id == 102  # documents the hole the flag closes

    cfg = AssignConfig(availability_hard_exclude=True)
    hard = solve([evidence], [(0.0, 3.0)], roster, clock, shifts, cfg)
    assert hard[0].player_id != 102  # off-shift candidate is inadmissible
    # 101 is on the ice through the span and must stay assignable.
    on_ice = solve([_evidence(1, sweater=24, side="away")], [(0.0, 3.0)], roster, clock, shifts, cfg)
    assert on_ice[0].player_id == 101


def test_hard_exclude_inert_without_clock():
    roster, shifts, _clock, evidence = _offshift_fixture()
    cfg = AssignConfig(availability_hard_exclude=True)
    result = solve([evidence], [(0.0, 3.0)], roster, None, None, cfg)
    assert result[0].player_id == 102  # no clock/shift basis -> no exclusion


def test_hard_exclude_does_not_treat_missing_rows_as_evidence():
    roster, shifts, clock, evidence = _offshift_fixture()
    incomplete = ShiftChart("test", [s for s in shifts.shifts if s.player_id != 102])
    cfg = AssignConfig(availability_hard_exclude=True)
    result = solve([evidence], [(0.0, 3.0)], roster, clock, incomplete, cfg)
    assert result[0].player_id == 102
