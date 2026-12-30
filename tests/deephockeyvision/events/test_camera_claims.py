"""events.camera_claims — the continuity contract and the suppression rule.

The load-bearing case is the gate-flicker one from `2024021029_865`: the P1
smoother flips segment_id at the exact crossing frame while the trace stays
temporally adjacent and spatially smooth, so chaining must key on time+step,
never on segment identity (which this module deliberately never reads).
"""

import math

from deephockeyvision.events.camera_claims import (
    MIN_CLAIM_SPACING_S, camera_crossings, contradicted_by_puck,
    suppress_near, target_trace)


def _smooth(points, dt=0.067):
    """A trace stepping linearly through the given x waypoints at y=300."""
    return [(i * dt, x, 300.0) for i, x in enumerate(points)]


def _xs(start, stop, step):
    out, x = [], start
    while (step < 0 and x > stop) or (step > 0 and x < stop):
        out.append(x)
        x += step
    return out


def test_smooth_crossing_is_claimed_and_interpolated():
    # attack=left: inward means x dropping below 900
    xs = _xs(1000.0, 780.0, -20.0)
    out = camera_crossings(_smooth(xs), "left")
    assert len(out) == 1
    # crossing between the samples at x=920 and x=900... x hits exactly 900;
    # the transition pair is (920 -> 900): interpolates to the 900 sample
    i = xs.index(920.0)
    t_lo, t_hi = i * 0.067, (i + 1) * 0.067
    assert t_lo <= out[0] <= t_hi


def test_time_hole_at_the_line_voids_the_crossing():
    tr = _smooth(_xs(1000.0, 780.0, -20.0))
    # open a 0.5 s hole splitting the crossing pair (900 -> 880)
    tr = [(t + (0.5 if x < 900 else 0.0), x, y) for t, x, y in tr]
    assert camera_crossings(tr, "left") == []


def test_target_jump_at_the_line_is_a_cut_not_a_crossing():
    # outside -> teleport deep inside (a scene cut to the corner camera)
    tr = _smooth([1000.0, 990.0, 980.0, 400.0, 390.0, 380.0])
    assert camera_crossings(tr, "left") == []


def test_shallow_hover_never_confirms():
    # dips 40 in inside (< MIN_PENETRATION_IN) then retreats
    tr = _smooth([950.0, 920.0, 880.0, 860.0, 880.0, 920.0, 950.0])
    assert camera_crossings(tr, "left") == []


def test_double_cross_within_spacing_dedupes():
    xs = (_xs(1000.0, 820.0, -20.0)      # in, 80 deep
          + _xs(820.0, 960.0, 20.0)      # back out
          + _xs(960.0, 700.0, -20.0))    # in again, deep
    out = camera_crossings(_smooth(xs), "left")
    total_t = len(xs) * 0.067
    if total_t < MIN_CLAIM_SPACING_S:
        assert len(out) == 1
    else:
        assert 1 <= len(out) <= 2


def test_right_attack_symmetry():
    xs = [1400.0 + 20.0 * i for i in range(12)]   # rises through 1500
    assert len(camera_crossings(_smooth(xs), "right")) == 1
    assert camera_crossings(_smooth(xs), "left") == []


def test_suppression_window():
    assert suppress_near([5.0, 9.0], [4.2], window_s=1.5) == [9.0]
    assert suppress_near([5.0], [], window_s=1.5) == [5.0]


def test_tracked_puck_outside_the_zone_refutes_a_camera_claim():
    """Specimen `2024030157_160`: player waits with the puck between the
    lines while the camera drifts deep — tracked puck evidence wins, but
    only FORWARD in time (a dump's wind-up is tracked far outside just
    before the claim and must never refute it)."""
    # attack=left (zone is x<900): puck STILL at center ice after the claim
    assert contradicted_by_puck(5.0, [(5.6, 1150.0)], "left")
    # dump wind-up: outside BEFORE the claim, blackout after -> keep
    assert not contradicted_by_puck(5.0, [(4.4, 1200.0)], "left")
    # early camera claim on a carry: outside just after, INSIDE by the end
    # of the window -> the latest sample decides -> keep
    assert not contradicted_by_puck(5.0, [(5.3, 950.0), (6.1, 700.0)], "left")
    # line-hugging puck (inside the 60in margin) does not refute
    assert not contradicted_by_puck(5.0, [(5.6, 930.0)], "left")
    # blackout (no tracked samples) never refutes
    assert not contradicted_by_puck(5.0, [], "left")


def test_target_trace_reads_gate_passed_only_and_sorts():
    payload = {"frames": [
        {"video_time_sec": 2.0, "passed_gate": True,
         "camera": {"target_xy_inches": [100.0, 200.0]}},
        {"video_time_sec": 1.0, "passed_gate": True,
         "camera": {"target_xy_inches": [50.0, 60.0]}},
        {"video_time_sec": 1.5, "passed_gate": False,
         "camera": {"target_xy_inches": [999.0, 999.0]}},
        {"video_time_sec": 3.0, "passed_gate": True, "camera": {}},
    ]}
    assert target_trace(payload) == [(1.0, 50.0, 60.0), (2.0, 100.0, 200.0)]


def test_sustained_low_deviation_cold_runs_are_KEPT():
    """A sustained-cold-run veto was measured and REJECTED (2026-08-03):
    it killed the on-glass wrong-camera specimen but cost the dev cohort 28
    correct camera-found rows (−2.0 balanced) — long cold runs on goal clips
    are frequently the RIGHT camera riding out a hard pan. This test pins
    the decision: low-deviation cold frames stay, regardless of run length;
    the residual wrong-camera class is the upstream smoother's job."""
    frames = [{"video_time_sec": 0.05 * i, "passed_gate": True,
               "solve_mode": "chunk->cold",
               "camera": {"target_xy_inches": [10.0 * i, 300.0],
                          "prior_deviation_px": 100.0}} for i in range(25)]
    assert len(target_trace({"frames": frames})) == 25


def test_target_trace_vetoes_cold_wrong_camera_frames():
    """The `2024020520_1094` leak: cold-restart solves with exploded prior
    deviation stay output-trusted but must not feed claims. Cold with LOW
    deviation (a legit rescue) and warm with HIGH deviation (the near-gate
    class P1 rescues) both stay."""
    payload = {"frames": [
        {"video_time_sec": 1.0, "passed_gate": True, "solve_mode": "chunk->cold",
         "camera": {"target_xy_inches": [1.0, 1.0], "prior_deviation_px": 1332.0}},
        {"video_time_sec": 2.0, "passed_gate": True, "solve_mode": "chunk->cold",
         "camera": {"target_xy_inches": [2.0, 2.0], "prior_deviation_px": 50.0}},
        {"video_time_sec": 3.0, "passed_gate": True, "solve_mode": "chunk",
         "camera": {"target_xy_inches": [3.0, 3.0], "prior_deviation_px": 900.0}},
    ]}
    assert target_trace(payload) == [(2.0, 2.0, 2.0), (3.0, 3.0, 3.0)]


def test_gate_flicker_smooth_boundary_still_chains():
    """The 2024021029_865 case: a 1-frame gate failure creates a segment
    split upstream, but the surviving samples are 0.13 s apart with a ~40 in
    step — the chain must hold and the crossing must be claimed."""
    xs = _xs(1000.0, 700.0, -20.0)
    tr = _smooth(xs)
    # drop the sample nearest the line (the flickered frame)
    tr = [p for p in tr if abs(p[1] - 900.0) > 5.0]
    for a, b in zip(tr, tr[1:]):
        assert b[0] - a[0] <= 0.25
        assert math.hypot(b[1] - a[1], b[2] - a[2]) <= 120.0
    assert len(camera_crossings(tr, "left")) == 1
