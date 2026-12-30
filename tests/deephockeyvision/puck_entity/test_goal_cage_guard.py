"""Unit tests for Stage-5 physical goal-cage barrier (behind-net silent 10 Hz
Viterbi detour & cross-mesh ownership veto, Cycle 6 Part 2)."""

from __future__ import annotations

import numpy as np
import pytest

from deephockeyvision.puck_entity.runtime import (
    apply_cross_mesh_owner_veto,
)
from deephockeyvision.puck_entity.unified_xy import (
    DEFAULT_GOAL_CAGE_GUARD,
    GOAL_LINE_LEFT_X,
    GOAL_LINE_RIGHT_X,
    HMMCorridorConfig,
    compute_hmm_corridor_gates,
    goal_cage_guard_enabled,
    guard_10hz_boundary_teleports,
    is_cross_mesh_owner,
    segment_crosses_goal_cage,
)


def test_goal_cage_guard_toggle_and_env_rollback(monkeypatch):
    monkeypatch.delenv("HOCKEYVISION_GOAL_CAGE_GUARD", raising=False)
    assert goal_cage_guard_enabled() is bool(DEFAULT_GOAL_CAGE_GUARD)
    assert goal_cage_guard_enabled(True) is True
    assert goal_cage_guard_enabled(False) is False

    monkeypatch.setenv("HOCKEYVISION_GOAL_CAGE_GUARD", "1")
    assert goal_cage_guard_enabled() is True

    monkeypatch.setenv("HOCKEYVISION_GOAL_CAGE_GUARD", "0")
    assert goal_cage_guard_enabled() is False
    # Explicit override wins over env
    assert goal_cage_guard_enabled(True) is True


def test_segment_crosses_goal_cage_geometry():
    # Behind left back mesh -> front crease: BLOCKED
    assert segment_crosses_goal_cage(75.0, 495.0, 150.0, 505.0) is True
    # Behind right back mesh -> front crease: BLOCKED
    assert segment_crosses_goal_cage(2325.0, 510.0, 2245.0, 510.0) is True
    # Diagonal through side mesh: BLOCKED
    assert segment_crosses_goal_cage(110.0, 460.0, 110.0, 500.0) is True
    assert segment_crosses_goal_cage(2290.0, 560.0, 2290.0, 520.0) is True

    # Shot from slot straight INTO open front mouth: ALLOWED
    assert segment_crosses_goal_cage(280.0, 510.0, 110.0, 510.0) is False
    assert segment_crosses_goal_cage(2120.0, 510.0, 2290.0, 510.0) is False
    # Rebound OUT of front mouth: ALLOWED
    assert segment_crosses_goal_cage(115.0, 515.0, 240.0, 485.0) is False
    # Wraparound outside posts: ALLOWED
    assert segment_crosses_goal_cage(90.0, 450.0, 155.0, 455.0) is False
    assert segment_crosses_goal_cage(90.0, 570.0, 155.0, 565.0) is False
    # Behind-net pass staying behind back mesh: ALLOWED
    assert segment_crosses_goal_cage(50.0, 460.0, 60.0, 560.0) is False


def test_is_cross_mesh_owner_cases():
    # Specimen 1 (2025021105 seg11): puck behind left back mesh, goalie in front crease -> VETO
    assert is_cross_mesh_owner(75.0, 490.0, 145.0, 510.0, is_goalie=True) is True
    # Skater standing in front of crease while puck directly behind net -> VETO
    assert is_cross_mesh_owner(65.0, 515.0, 157.0, 512.0, is_goalie=False) is True
    # Right net cross-mesh goalie -> VETO
    assert is_cross_mesh_owner(2320.0, 505.0, 2245.0, 510.0, is_goalie=True) is True

    # Goalie skating BEHIND goal line into trapezoid to play dump-in -> ALLOWED
    assert is_cross_mesh_owner(70.0, 500.0, 82.0, 510.0, is_goalie=True) is False
    assert is_cross_mesh_owner(2330.0, 500.0, 2318.0, 510.0, is_goalie=True) is False

    # Skater wrapping around the post outside the net mesh -> ALLOWED
    assert is_cross_mesh_owner(115.0, 455.0, 145.0, 455.0, is_goalie=False) is False

    # Airborne puck clearing the 48-inch crossbar (dh >= 42 in) -> ALLOWED;
    # low behind-net bounce below the crossbar (dh = 17.6 in, 2025021105 seg11) -> VETO
    assert is_cross_mesh_owner(75.0, 490.0, 145.0, 510.0, is_goalie=True, puck_dh_in=17.6) is True
    assert is_cross_mesh_owner(75.0, 490.0, 145.0, 510.0, is_goalie=True, puck_dh_in=48.0) is False

    # Save or goal inside front cage interior [88, 132] x [474, 546] -> ALLOWED
    assert is_cross_mesh_owner(115.0, 510.0, 148.0, 510.0, is_goalie=True) is False

    # Past-end-boards airborne projection (x < 0 or x > 2400) -> ALLOWED (not on-ice behind net)
    assert is_cross_mesh_owner(2430.0, 490.0, 2230.0, 515.0, is_goalie=True) is False


def test_viterbi_goal_cage_barrier_prevents_behind_net_tunneling():
    # 34x80 coarse grid (30 in cells): left net back x=88 is between c=2 (x=75) and c=3 (x=105);
    # goal line x=132 is near c=4 (x=135); net y in [474, 546] is r=16 (495), r=17 (525).
    T, H, W = 9, 34, 80
    fg = np.full((T, H, W), 1e-6, dtype=np.float32)
    # Anchors at t=0 and t=8 are strictly behind left net at (75, 495) and (75, 525)
    raw_state = np.array([1, 0, 0, 0, 0, 0, 0, 0, 1], dtype=np.int8)
    raw_xy = np.full((T, 2), np.nan, dtype=np.float32)
    raw_xy[0] = (75.0, 495.0)
    raw_xy[8] = (75.0, 525.0)
    nb = np.zeros((T,), dtype=bool)
    p_free = np.ones((T,), dtype=np.float32)

    # Silent emissions have a spurious peak inside the front crease (c=5 -> x=165, r=16 -> y=495)
    # plus a genuine behind-net secondary peak at (c=2 -> x=75, r=16 -> y=495)
    for t in range(1, 8):
        fg[t, 16, 5] = 0.65  # spurious front-crease lobe
        fg[t, 16, 2] = 0.30  # real behind-net lobe
        fg[t] /= fg[t].sum()

    cfg_off = HMMCorridorConfig(goal_cage_guard=False)
    cfg_on = HMMCorridorConfig(goal_cage_guard=True)

    fg_off, gates_off = compute_hmm_corridor_gates(fg, raw_state, raw_xy, nb, p_free, cfg=cfg_off)
    fg_on, gates_on = compute_hmm_corridor_gates(fg, raw_state, raw_xy, nb, p_free, cfg=cfg_on)

    # With guard ON, mid-run silent peak MUST stay behind the goal line (c <= 3 -> x < 132)
    # and the front-crease gate must be suppressed
    mid_r_on, mid_c_on = np.unravel_index(int(np.argmax(fg_on[4])), (H, W))
    assert mid_c_on <= 2, f"Expected behind-net peak c<=2 with goal_cage_guard=True, got c={mid_c_on}"
    assert float(gates_on[4, 16, 5]) <= 1e-3, "Expected front-crease gate suppressed behind solid net"

    # With guard OFF, unconstrained HMM allows the spurious front-crease peak at c=5
    mid_r_off, mid_c_off = np.unravel_index(int(np.argmax(fg_off[4])), (H, W))
    assert mid_c_off == 5

    # Legitimate shot from slot (225, 510) INTO open front mouth (105, 510) stays unrestricted
    fg_shot = np.full((5, H, W), 1e-6, dtype=np.float32)
    for t in range(1, 4):
        fg_shot[t, 16, 5 - t] = 0.90  # c=4 (135), c=3 (105), c=3 (105)
        fg_shot[t] /= fg_shot[t].sum()
    rs_shot = np.array([1, 0, 0, 0, 1], dtype=np.int8)
    rxy_shot = np.full((5, 2), np.nan, dtype=np.float32)
    rxy_shot[0] = (225.0, 510.0)
    rxy_shot[4] = (105.0, 510.0)
    fg_s_on, _ = compute_hmm_corridor_gates(
        fg_shot, rs_shot, rxy_shot, np.zeros((5,), dtype=bool), np.ones((5,), dtype=np.float32), cfg=cfg_on
    )
    _, c_mid_shot = np.unravel_index(int(np.argmax(fg_s_on[2])), (H, W))
    assert c_mid_shot == 3


def test_apply_cross_mesh_owner_veto_end_to_end():
    # 3 frames:
    # t=0: puck behind left net (75, 495), goalie Sorokin in front crease (145, 510) -> VETOED to free
    # t=1: puck behind left net (70, 490), goalie behind net in trapezoid (85, 505) -> PRESERVED
    # t=2: puck behind left net (75, 495), airborne glove save dh=15.0 in -> PRESERVED
    T, K = 3, 2
    win = {
        "T": T,
        "K_act": K,
        "player_ids": ["8478009", "8478851"],  # slot 0 = Sorokin(G), slot 1 = Carrier(S)
        "non_broadcast": np.zeros((T,), dtype=bool),
        "player_present": np.ones((T, K), dtype=bool),
        "player_xy": np.array(
            [
                [[145.0, 510.0], [60.0, 460.0]],
                [[85.0, 505.0], [60.0, 460.0]],
                [[145.0, 510.0], [60.0, 460.0]],
            ],
            dtype=np.float32,
        ),
        "player_is_goalie": np.array([True, False], dtype=bool),
        "video_times": np.array([10.0, 10.1, 10.2], dtype=np.float32),
    }
    puck_xy = np.array([[75.0, 495.0], [70.0, 490.0], [75.0, 495.0]], dtype=np.float32)
    puck_dh = np.array([17.6, 1.0, 48.0], dtype=np.float32)
    op = np.array([[0.05, 0.90, 0.05], [0.05, 0.90, 0.05], [0.05, 0.90, 0.05]], dtype=np.float32)
    cp = np.array([[0.04, 0.92, 0.04], [0.04, 0.92, 0.04], [0.04, 0.92, 0.04]], dtype=np.float32)
    owners = ["8478009", "8478009", "8478009"]
    oprobs = np.array([0.90, 0.90, 0.90], dtype=np.float32)
    cowners = ["8478009", "8478009", "8478009"]
    cprobs = np.array([0.92, 0.92, 0.92], dtype=np.float32)

    changed = apply_cross_mesh_owner_veto(
        win,
        puck_xy,
        op,
        owners,
        oprobs,
        ctrl_probs_win=cp,
        ctrl_owners_out=cowners,
        ctrl_owner_probs_out=cprobs,
        puck_dh_win=puck_dh,
    )
    assert changed == 1
    assert owners == [None, "8478009", "8478009"]
    assert cowners == [None, "8478009", "8478009"]
    assert pytest.approx(float(oprobs[0]), abs=1e-4) == 0.95
    assert pytest.approx(float(cprobs[0]), abs=1e-4) == 0.96


def test_guard_10hz_repairs_behind_net_silent_tunnel_and_preserves_front_shot():
    # Exact 2025021271 seg29 pattern: both anchors behind left net, silent frames drift
    # in front of goal line and tunnel back through the back mesh at t=6->7.
    xy = np.array(
        [
            [74.7, 482.3],  # tracked anchor behind left net
            [102.4, 464.8],
            [125.1, 465.7],
            [145.0, 473.3],
            [146.3, 463.7],
            [137.9, 476.2],
            [131.2, 485.0],  # tunnels through back mesh into t=7
            [81.8, 511.0],   # coasted anchor behind left net
        ],
        dtype=np.float32,
    )
    conf = np.array([0.8, 0.8, 0.8, 0.6, 0.6, 0.6, 0.4, 0.8], dtype=np.float32)
    nb = np.zeros((8,), dtype=bool)
    pst = np.array([1, 0, 0, 0, 0, 0, 0, 2], dtype=np.int8)

    xy_off, _, rep_off = guard_10hz_boundary_teleports(xy, conf, nb, pst, cfg=HMMCorridorConfig(goal_cage_guard=False))
    assert rep_off == 0
    assert np.allclose(xy_off, xy)

    xy_on, _, rep_on = guard_10hz_boundary_teleports(xy, conf, nb, pst, cfg=HMMCorridorConfig(goal_cage_guard=True))
    assert rep_on == 6
    # All silent frames stay strictly behind the back mesh and zero steps cross the cage
    assert np.all(xy_on[1:7, 0] < 88.0)
    for j in range(1, len(xy_on)):
        assert not segment_crosses_goal_cage(
            float(xy_on[j - 1, 0]), float(xy_on[j - 1, 1]), float(xy_on[j, 0]), float(xy_on[j, 1])
        )

    # Legitimate front-mouth shot from slot into net interior is untouched
    xy_shot = np.array([[250.0, 510.0], [180.0, 510.0], [110.0, 510.0]], dtype=np.float32)
    xy_s_on, _, rep_s = guard_10hz_boundary_teleports(
        xy_shot,
        np.array([0.9, 0.7, 0.9], dtype=np.float32),
        np.zeros((3,), dtype=bool),
        np.array([1, 0, 1], dtype=np.int8),
        cfg=HMMCorridorConfig(goal_cage_guard=True),
    )
    assert rep_s == 0
    assert np.allclose(xy_s_on, xy_shot)
