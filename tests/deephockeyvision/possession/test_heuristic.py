"""v0 possession decoder: the taxonomy-critical behaviors, on synthetic clips."""

from __future__ import annotations

from deephockeyvision.possession import config as p_config
from deephockeyvision.possession.heuristic import (
    V0, Spec, attach_teams, candidate_runs, clip_stream, established, _rows,
)


def frame(t, puck=None, players=()):
    """players: (pid, team, x, y)."""
    entities = []
    if puck is not None:
        entities.append({"type": "puck", "entity_id": "puck",
                         "x": puck[0], "y": puck[1]})
    for pid, team, x, y in players:
        entities.append({"type": "skater", "player_id": pid,
                         "team_abbrev": team, "x": x, "y": y})
    return {"time_sec": t, "entities": entities}


def carry_frames(pid, team, t0, n, x0=500.0, dx=10.0, y=500.0, others=()):
    """n frames of pid within 20 in of a moving puck."""
    out = []
    for k in range(n):
        x = x0 + k * dx
        out.append(frame(round(t0 + 0.1 * k, 1), puck=(x, y),
                         players=[(pid, team, x + 15, y)] + list(others)))
    return out


def decode(frames, spec=V0, goal_time=None):
    stream = clip_stream(frames, spec=spec, goal_time=goal_time)
    return attach_teams(stream, frames)


def states_of(stream):
    return [(f["t"], f["state"], f["player_id"]) for f in stream["frames"]]


# --- control ---------------------------------------------------------------


def test_clean_carry_is_controlled():
    stream = decode(carry_frames("p1", "AAA", 0.0, 10))
    assert all(s == p_config.CONTROLLED and pid == "p1"
               for _, s, pid in states_of(stream))


def test_sub_dwell_contact_is_not_controlled():
    # 3 frames = 0.3 s at the 0.4 s dwell: a touch, never control
    frames = carry_frames("p1", "AAA", 0.0, 3)
    frames += [frame(0.3 + 0.1 * k, puck=(900 + 300 * k, 500),
                     players=[("p1", "AAA", 545, 500)]) for k in range(4)]
    stream = decode(frames)
    assert not any(s == p_config.CONTROLLED for _, s, _ in states_of(stream))


def test_drive_by_pass_never_mints_control():
    # fast free puck crosses p2's reach for one frame
    players = [("p2", "BBB", 1000, 500)]
    frames = [frame(round(0.1 * k, 1), puck=(700 + 60 * k, 500), players=players)
              for k in range(11)]
    stream = decode(frames)
    assert not any(s == p_config.CONTROLLED for _, s, _ in states_of(stream))


def test_one_frame_poke_does_not_split_the_carry():
    frames = []
    for k in range(12):
        t = round(0.1 * k, 1)
        x = 500 + 10 * k
        carrier = ("p1", "AAA", x + 15, 500)
        poker = ("p9", "BBB", x + (5 if k == 6 else 200), 500)
        frames.append(frame(t, puck=(x, 500), players=[carrier, poker]))
    stream = decode(frames)
    ctl = [pid for _, s, pid in states_of(stream) if s == p_config.CONTROLLED]
    assert ctl and set(ctl) == {"p1"}
    assert len(stream["events"]) == 0


def test_short_puck_hole_keeps_control():
    frames = carry_frames("p1", "AAA", 0.0, 4)
    # 0.3 s hole (no puck entity), then the carry resumes
    frames += [frame(round(0.4 + 0.1 * k, 1),
                     players=[("p1", "AAA", 560 + 10 * k, 500)])
               for k in range(3)]
    frames += carry_frames("p1", "AAA", 0.7, 4, x0=580.0)
    stream = decode(frames)
    mid = [s for t, s, _ in states_of(stream) if 0.4 <= t <= 0.6]
    assert all(s == p_config.CONTROLLED for s in mid)


def test_long_dropout_is_no_call():
    frames = carry_frames("p1", "AAA", 0.0, 4)
    frames += [frame(round(0.4 + 0.1 * k, 1),
                     players=[("p1", "AAA", 600, 500)]) for k in range(8)]
    stream = decode(frames)
    tail = [f for f in stream["frames"] if f["t"] >= 0.9]
    assert all(f["state"] == p_config.UNKNOWN and f["reason"] == "puck_dropout"
               for f in tail)


# --- loose / flight / contested -------------------------------------------


def test_free_fast_puck_is_in_flight_and_free_slow_is_loose():
    far = [("p1", "AAA", 100, 100)]
    fast = [frame(round(0.1 * k, 1), puck=(600 + 60 * k, 800), players=far)
            for k in range(6)]
    slow = [frame(round(0.6 + 0.1 * k, 1), puck=(960 + 3 * k, 800), players=far)
            for k in range(6)]
    stream = decode(fast + slow)
    got = {s for t, s, _ in states_of(stream) if t <= 0.4}
    assert p_config.IN_FLIGHT in got
    got_slow = {s for t, s, _ in states_of(stream) if t >= 0.8}
    assert got_slow == {p_config.LOOSE}


def test_board_battle_is_contested():
    # jostling: the nearest player swings hard every frame (20 vs 50 in),
    # so no one strings an owned run — a puck nobody controls
    frames = []
    for k in range(8):
        t = round(0.1 * k, 1)
        px = 1200 + 2 * k
        near, far = (20, 50) if k % 2 == 0 else (50, 20)
        frames.append(frame(t, puck=(px, 60), players=[
            ("pa", "AAA", px + near, 60), ("pb", "BBB", px - far, 60)]))
    stream = decode(frames)
    assert any(s == p_config.CONTESTED for _, s, _ in states_of(stream))


def test_same_team_crowding_is_never_contested():
    frames = []
    for k in range(8):
        t = round(0.1 * k, 1)
        px = 1200 + 2 * k
        near, far = (20, 50) if k % 2 == 0 else (50, 20)
        frames.append(frame(t, puck=(px, 60), players=[
            ("pa", "AAA", px + near, 60), ("pc", "AAA", px - far, 60)]))
    stream = decode(frames)
    assert not any(s == p_config.CONTESTED for _, s, _ in states_of(stream))


# --- input warm-up ramp (specimen 2024021028_1184) -------------------------


def _full_bench(x0):
    """12 players spread far from the action."""
    return [(f"q{k}", "AAA" if k < 6 else "BBB", x0 + 40 * k, 900)
            for k in range(12)]


def test_input_warmup_ramp_is_window_censored():
    # frame 0: one lone player near the puck; frames 1+: all 12 on ice
    frames = [frame(0.0, puck=(500, 500), players=[("p1", "AAA", 515, 500)])]
    for k in range(1, 12):
        t = round(0.1 * k, 1)
        frames.append(frame(t, puck=(500 + 10 * k, 500),
                            players=[("p1", "AAA", 515 + 10 * k, 500)]
                            + _full_bench(100)))
    stream = decode(frames)
    first = stream["frames"][0]
    assert first["state"] == p_config.UNKNOWN
    assert first["reason"] == "window_censored"
    # the rest of the carry is untouched
    assert all(f["state"] == p_config.CONTROLLED
               for f in stream["frames"][1:])


def test_small_synthetic_clips_are_not_censored():
    stream = decode(carry_frames("p1", "AAA", 0.0, 10))
    assert not any(f["reason"] == "window_censored" for f in stream["frames"])


# --- dead play -------------------------------------------------------------


def test_faceoff_lineup_is_dead_play():
    # puck parked on the end-zone dot, both centres over it: pre-drop
    frames = []
    for k in range(15):
        frames.append(frame(round(0.1 * k, 1), puck=(2028, 246), players=[
            ("c1", "AAA", 2010, 246), ("c2", "BBB", 2046, 246),
            ("w1", "AAA", 2028, 100), ("w2", "BBB", 2028, 400)]))
    # the drop: puck leaves the dot, c1 wins it back to the wall
    frames += carry_frames("c1", "AAA", 1.5, 6, x0=1960.0, dx=-15.0, y=300)
    stream = decode(frames)
    head = [f for f in stream["frames"] if f["t"] <= 1.4]
    assert all(f["state"] == p_config.UNKNOWN and f["reason"] == "dead_play"
               for f in head)
    tail = [f for f in stream["frames"] if f["t"] >= 1.6]
    assert any(f["state"] == p_config.CONTROLLED for f in tail)


def test_carrier_pausing_at_dot_is_not_censored():
    # one player stickhandling in place at a dot, no opponent near
    frames = [frame(round(0.1 * k, 1), puck=(1440, 774),
                    players=[("p1", "AAA", 1455, 774),
                             ("p9", "BBB", 1440, 500)])
              for k in range(15)]
    stream = decode(frames)
    assert any(f["state"] == p_config.CONTROLLED for f in stream["frames"])
    assert not any(f["reason"] == "dead_play" for f in stream["frames"])


def test_puck_crossing_a_dot_is_not_censored():
    far = [("p1", "AAA", 100, 100)]
    frames = [frame(round(0.1 * k, 1), puck=(1300 + 40 * k, 774), players=far)
              for k in range(10)]  # passes over the (1440, 774) dot
    stream = decode(frames)
    assert not any(f["reason"] == "dead_play" for f in stream["frames"])


def test_after_goal_is_dead_play():
    stream = decode(carry_frames("p1", "AAA", 0.0, 10), goal_time=0.55)
    for t, s, _ in states_of(stream):
        if t > 0.55:
            assert s == p_config.UNKNOWN


# --- turnovers -------------------------------------------------------------


def test_pass_to_teammate_is_not_a_turnover():
    frames = carry_frames("p1", "AAA", 0.0, 6)
    frames += [frame(round(0.6 + 0.1 * k, 1), puck=(1000 + 80 * k, 500),
                     players=[("p2", "AAA", 1400, 500)]) for k in range(3)]
    frames += carry_frames("p2", "AAA", 0.9, 6, x0=1400.0)
    stream = decode(frames)
    assert stream["events"] == []


def test_direct_steal_turnover():
    frames = carry_frames("p1", "AAA", 0.0, 6,
                          others=[("p9", "BBB", 700, 520)])
    frames += [frame(0.6, puck=(575, 505),
                     players=[("p1", "AAA", 552, 500), ("p9", "BBB", 590, 520)])]
    frames += carry_frames("p9", "BBB", 0.7, 6, x0=600.0, dx=-12.0, y=520)
    stream = decode(frames)
    assert len(stream["events"]) == 1
    ev = stream["events"][0]
    assert ev["from_team"] == "AAA" and ev["to_team"] == "BBB"
    assert ev["path"] == "direct"
    assert abs(ev["t_loss"] - 0.5) < 0.25


def test_lost_loose_puck_turnover_path():
    frames = carry_frames("p1", "AAA", 0.0, 6)
    frames += [frame(round(0.6 + 0.1 * k, 1), puck=(1100 + 4 * k, 700),
                     players=[("p1", "AAA", 560, 500), ("p9", "BBB", 100, 100)])
               for k in range(7)]
    frames += carry_frames("p9", "BBB", 1.3, 6, x0=1130.0, y=700)
    stream = decode(frames)
    assert len(stream["events"]) == 1
    assert stream["events"][0]["path"] == "via_loose"


def test_no_turnover_across_dead_play():
    frames = carry_frames("p1", "AAA", 0.0, 6)
    frames += carry_frames("p9", "BBB", 0.8, 6, x0=900.0)
    stream = decode(frames, goal_time=0.65)
    assert stream["events"] == []


# --- round01 mining fixes (decoder rev 4) ----------------------------------


def test_stickiness_knob_holds_established_carrier_through_flicker():
    # The KNOB (default-off — it minted battles as controlled on round01):
    # p1 carries at ~30 in; the checker crosses momentarily NEARER (25 in)
    spec = Spec(incumbent_ratio=1.25)
    frames = []
    for k in range(12):
        t = round(0.1 * k, 1)
        x = 500 + 12 * k
        checker_d = 25 if k in (5, 6, 7) else 120
        frames.append(frame(t, puck=(x, 500), players=[
            ("p1", "AAA", x + 30, 500), ("p9", "BBB", x - checker_d, 500)]))
    stream = attach_teams(clip_stream(frames, spec=spec), frames)
    ctl = [(f["t"], f["player_id"]) for f in stream["frames"]
           if f["state"] == p_config.CONTROLLED]
    assert ctl and all(pid == "p1" for _, pid in ctl)
    assert any(t in (0.5, 0.6, 0.7) for t, _ in ctl)
    assert stream["events"] == []


def test_stickiness_knob_yields_to_decisively_closer_challenger():
    spec = Spec(incumbent_ratio=1.25)
    frames = []
    for k in range(12):
        t = round(0.1 * k, 1)
        x = 500 + 12 * k
        # p9 gets ON the puck (10 in) from t=0.6 while p1 drifts to 60 in
        if k < 6:
            players = [("p1", "AAA", x + 25, 500), ("p9", "BBB", x - 150, 500)]
        else:
            players = [("p1", "AAA", x + 60, 500), ("p9", "BBB", x - 10, 500)]
        frames.append(frame(t, puck=(x, 500), players=players))
    stream = attach_teams(clip_stream(frames, spec=spec), frames)
    late = [f["player_id"] for f in stream["frames"]
            if f["state"] == p_config.CONTROLLED and f["t"] >= 0.8]
    assert late and set(late) == {"p9"}


def test_core_trim_knob_blocks_touch_then_departure():
    # The trim KNOB (default-off: it measured as a 1:1 trade on round01):
    # p1 touches the puck (15 in), then it slides away while he stays
    # "nearest within reach" at 70-80 in — trimmed core is sub-dwell.
    frames = []
    for k in range(10):
        t = round(0.1 * k, 1)
        if k < 2:
            frames.append(frame(t, puck=(500 + 5 * k, 500),
                                players=[("p1", "AAA", 515, 500)]))
        else:
            frames.append(frame(t, puck=(510 + 28 * k, 500),
                                players=[("p1", "AAA", 515 + 10 * k, 560)]))
    trimmed = clip_stream(frames, spec=Spec(core_max_in=66.0))
    assert not any(f["state"] == p_config.CONTROLLED for f in trimmed["frames"])


# --- runs machinery --------------------------------------------------------


def test_established_needs_min_dwell():
    rows = _rows(carry_frames("p1", "AAA", 0.0, 4))
    runs = established(candidate_runs(rows, V0), V0)
    assert len(runs) == 1  # 4 frames * 0.1 = 0.4 s: exactly at the dwell
    rows3 = _rows(carry_frames("p1", "AAA", 0.0, 3))
    assert established(candidate_runs(rows3, V0), V0) == []


def test_baseline_spec_disables_battle_logic():
    spec = Spec(reach_in=120.0, contested_on=False, flight_on=False)
    frames = []
    for k in range(8):
        near, far = (20, 50) if k % 2 == 0 else (50, 20)
        frames.append(frame(round(0.1 * k, 1), puck=(1200, 60), players=[
            ("pa", "AAA", 1200 + near, 60), ("pb", "BBB", 1200 - far, 60)]))
    stream = clip_stream(frames, spec=spec)
    assert not any(f["state"] == p_config.CONTESTED for f in stream["frames"])
