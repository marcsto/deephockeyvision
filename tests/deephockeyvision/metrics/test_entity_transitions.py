"""Unit tests for EntityPuck-powered zone entries and exits (metrics.entity_transitions)."""

from __future__ import annotations

from deephockeyvision.metrics.entity_transitions import (
    DEFAULT_PASS_AWARE_TRANSITIONS,
    DEFAULT_TRANSITION_ATTRIBUTION_V2,
    DEFAULT_TRANSITION_TYPING_V3,
    EntityPossessionIndex,
    classify_entry_ownership,
    classify_exit_ownership,
    entity_entry_claims,
    entity_exit_claims,
    ep_crossings_10hz,
    load_entity_puck_segment,
    max_exit_depth_6s,
    use_pass_aware_transitions,
    use_transition_attribution_v2,
    use_transition_typing_v3,
)


def _poss_index(states: list[list]) -> EntityPossessionIndex:
    return EntityPossessionIndex({
        "contract": "game_possession_v011",
        "entity_puck": {"used": True, "version": "entity_puck_p7_v001", "visual": True, "traj3d": True},
        "players": [
            {"entity_id": "10", "player_id": 10, "name": "Nick Suzuki", "sweater": 14, "team": "MTL", "team_side": "home"},
            {"entity_id": "11", "player_id": 11, "name": "Cole Caufield", "sweater": 13, "team": "MTL", "team_side": "home"},
            {"entity_id": "20", "player_id": 20, "name": "Auston Matthews", "sweater": 34, "team": "TOR", "team_side": "away"},
        ],
        "segments": [{"segment": 0, "t0": 0.0, "t1": 10.0, "states": states}],
    })


def _linear_ep_frames(xs: list[float], *, dt: float = 0.1, owners: list[str | None] | None = None) -> list[dict]:
    out = []
    for i, x in enumerate(xs):
        oid = owners[i] if owners is not None else None
        out.append({
            "t": round(i * dt, 3),
            "x": float(x),
            "y": 510.0,
            "prob": 0.9,
            "non_broadcast": False,
            "ctrl_owner_id": oid,
            "ctrl_owner_prob": 0.85 if oid else 0.90,
        })
    return out


def test_ep_crossings_10hz_entry_and_exit_with_hysteresis():
    # Right blue line is at 1500 in; x moves 1430 -> 1570 (entry) then 1570 -> 1430 (exit)
    xs = [1430 + 20 * i for i in range(8)] + [1570] * 30 + [1570 - 20 * i for i in range(8)]
    ep = _linear_ep_frames(xs)
    en = ep_crossings_10hz(ep, "right", direction="entry")
    ex = ep_crossings_10hz(ep, "right", direction="exit")
    assert len(en) == 1 and 0.3 <= en[0]["t"] <= 0.45
    assert len(ex) == 1 and 4.0 <= ex[0]["t"] <= 4.3

    # Shallow jitter crossing (< 36 in post-depth) is rejected
    xs_jitter = [1460, 1480, 1515, 1520, 1510, 1480, 1460]
    assert ep_crossings_10hz(_linear_ep_frames(xs_jitter), "right", direction="entry") == []


def test_entry_carry_vs_preline_hold_dump_vs_passin_vs_self_entry():
    # 1. Strict carry across t=1.0 by home player 10
    xs_slow = [1580 + 10 * i for i in range(25)]  # 100 in/s
    ep_carry = _linear_ep_frames(xs_slow, owners=["10"] * 25)
    idx_carry = _poss_index([[0.0, 2.4, "controlled", "10"]])
    r_carry = classify_entry_ownership(idx_carry, 0, ep_carry, 1.0, "home")
    assert r_carry["type"] == "C"
    assert r_carry["entering_team"] == "attacking"
    assert r_carry["actor"]["sweater"] == 14
    assert r_carry["unambiguous_self_entry"] is False

    # 2. Pre-line hold then dump at t=1.0 (player 10 releases at t=0.95 -> puck crosses loose!)
    owners_dump = ["10"] * 10 + [None] * 15
    ep_dump = _linear_ep_frames([1560 + 40 * i for i in range(25)], owners=owners_dump)
    idx_dump = _poss_index([[0.0, 0.95, "controlled", "10"], [0.95, 2.4, "loose", None]])
    r_dump = classify_entry_ownership(idx_dump, 0, ep_dump, 1.0, "home")
    assert r_dump["type"] == "D"
    assert r_dump["entering_team"] == "attacking"
    assert r_dump["actor"]["sweater"] == 14

    # 3. Clean pass-in: player 10 passes before line, teammate 11 receives at t=1.4 inside zone
    idx_pass = _poss_index([[0.0, 0.9, "controlled", "10"], [1.4, 2.4, "controlled", "11"]])
    r_pass = classify_entry_ownership(idx_pass, 0, ep_dump, 1.0, "home")
    assert r_pass["type"] == "C"
    assert r_pass["actor"]["sweater"] == 14  # v3 credits passer (#14)
    r_pass_v2 = classify_entry_ownership(idx_pass, 0, ep_dump, 1.0, "home", transition_v3=False)
    assert r_pass_v2["type"] == "C" and r_pass_v2["actor"]["sweater"] == 13  # v2 rollback credits receiver

    # 4. Unambiguous defensive self-entry (away player 20 carries back into own zone across t=1.0)
    idx_self = _poss_index([[0.0, 2.4, "controlled", "20"]])
    ep_self = _linear_ep_frames(xs_slow, owners=["20"] * 25)
    r_self = classify_entry_ownership(idx_self, 0, ep_self, 1.0, "home")
    assert r_self["entering_team"] == "defending"
    assert r_self["unambiguous_self_entry"] is True


def test_exit_carry_pass_clear_and_contradicted_gapfill():
    # 1. Carry exit by home defender 10
    xs_out = [1700 - 15 * i for i in range(25)]
    ep_c = _linear_ep_frames(xs_out, owners=["10"] * 25)
    r_c = classify_exit_ownership(_poss_index([[0.0, 2.4, "controlled", "10"]]), 0, ep_c, 0.5, "home")
    assert r_c["type"] == "carry" and r_c["exiting_team_anchor"] == "defending" and r_c["actor"]["sweater"] == 14

    # 2. Pass exit (fwd_kept): home 10 passes before line, home 11 receives after line
    ep_p = _linear_ep_frames(xs_out, owners=["10"] * 5 + [None] * 5 + ["11"] * 15)
    r_p = classify_exit_ownership(_poss_index([[0.0, 0.45, "controlled", "10"], [1.0, 2.4, "controlled", "11"]]), 0, ep_p, 0.5, "home")
    assert r_p["type"] == "fwd_kept" and r_p["actor"]["sweater"] == 14

    # 3. Clear lost (fwd_lost): home 10 clears, away 20 recovers after line
    ep_l = _linear_ep_frames(xs_out, owners=["10"] * 5 + [None] * 5 + ["20"] * 15)
    r_l = classify_exit_ownership(_poss_index([[0.0, 0.45, "controlled", "10"], [1.2, 2.4, "controlled", "20"]]), 0, ep_l, 0.5, "home")
    assert r_l["type"] == "fwd_lost" and r_l["exiting_team_anchor"] == "defending"

    # 4. Outward contradiction gate: tracked puck stays deep inside right zone -> 10 Hz exit vetoed
    retrack_deep = {"frames": [{"t": 0.8, "x": 1620.0, "y": 510.0, "state": "tracked", "sigma": 8.0}]}
    ep_fake_exit = _linear_ep_frames([1570, 1550, 1530, 1490, 1450, 1430, 1420])
    assert entity_exit_claims(retrack_deep, ep_fake_exit) == []

    # 5. Entry claims suppress duplicate 10 Hz crossing near retracked crossing
    retrack_in = {"frames": [
        {"t": round(i * 0.05, 3), "x": 1440.0 + 10.0 * i, "y": 510.0, "state": "tracked", "sigma": 6.0}
        for i in range(15)
    ]}
    ep_in = _linear_ep_frames([1440 + 20 * i for i in range(8)])
    en = entity_entry_claims(retrack_in, ep_in)
    assert len(en) == 1 and en[0]["source"] == "puck_retracked"

    # 6. max_exit_depth_6s reads both retracked and 10 Hz frames
    assert max_exit_depth_6s(None, _linear_ep_frames([1500, 1200, 100]), 0.0, "right") > 1300.0


def test_pass_aware_cross_line_breakout_pass_and_legacy_fallback():
    # Home player 10 (D-man, #14) passes across right blue line (x=1500, t_v=1.0)
    # to teammate 11 (winger, #13) who catches right past the line at t=1.08 and holds 1.2s.
    xs_out = [1750 - 25 * i for i in range(25)]  # 250 in/s (< CARRY_MAX_SPEED_IN_S)
    owners = ["10"] * 7 + [None] * 4 + ["11"] * 14  # 10 ends at 0.6, 11 starts at 1.1
    ep = _linear_ep_frames(xs_out, owners=owners)
    poss = _poss_index([[0.0, 0.6, "controlled", "10"], [0.6, 1.08, "loose", None], [1.08, 2.4, "controlled", "11"]])
    passes = [{
        "team": "home",
        "passer_id": "10",
        "receiver_id": "11",
        "t_release": 0.6,
        "t_receive": 1.08,
        "origin_player_xy": [1720.0, 500.0],
        "dest_player_xy": [1460.0, 500.0],
        "pass_prob": 0.92,
    }]

    # Legacy mode (pass_aware=False) exhibits the old bug (spans_across_exp fires on t0=1.08 <= 1.15)
    r_leg = classify_exit_ownership(poss, 0, ep, 1.0, "home", ep_passes=passes, zone_side="right", pass_aware=False)
    assert r_leg["type"] == "carry" and r_leg["actor"]["sweater"] == 13

    # Pass-aware mode with neural passes: fwd_kept, passer (#14) credited!
    r_pa = classify_exit_ownership(poss, 0, ep, 1.0, "home", ep_passes=passes, zone_side="right", pass_aware=True)
    assert r_pa["type"] == "fwd_kept"
    assert r_pa["actor"]["sweater"] == 14
    assert r_pa["exiting_team_anchor"] == "defending"

    # Pass-aware mode WITHOUT neural passes (legacy segment fallback): still fwd_kept + passer (#14)!
    r_fb = classify_exit_ownership(poss, 0, ep, 1.0, "home", ep_passes=None, zone_side="right", pass_aware=True)
    assert r_fb["type"] == "fwd_kept"
    assert r_fb["actor"]["sweater"] == 14
    assert r_fb["exiting_team_anchor"] == "defending"


def test_pass_aware_near_bl_breakout_vs_solo_carry_vs_postline_pass():
    # 1. Near-blue-line breakout pass received 0.3s (80 in) inside right blue line -> fwd_kept by passer #14
    xs_out = [1700 - 20 * i for i in range(25)]  # crosses x=1500 at t=1.0
    ep = _linear_ep_frames(xs_out, owners=["10"] * 4 + [None] * 3 + ["11"] * 18)
    poss = _poss_index([[0.0, 0.3, "controlled", "10"], [0.3, 0.7, "loose", None], [0.7, 2.4, "controlled", "11"]])
    near_pass = [{
        "team": "home",
        "passer_id": "10",
        "receiver_id": "11",
        "t_release": 0.3,
        "t_receive": 0.7,
        "origin_player_xy": [1850.0, 400.0],
        "dest_player_xy": [1580.0, 450.0],  # 80 in inside right BL (<= 120 in)
        "pass_prob": 0.90,
    }]
    r_near = classify_exit_ownership(poss, 0, ep, 1.0, "home", ep_passes=near_pass, zone_side="right", pass_aware=True)
    assert r_near["type"] == "fwd_kept" and r_near["actor"]["sweater"] == 14

    # 2. Deep-DZ pass (240 in inside BL under v1, 380 in under v2) followed by carry -> stays carry by receiver #13
    deep_pass = [{**near_pass[0], "dest_player_xy": [1740.0, 450.0]}]
    r_deep = classify_exit_ownership(
        poss, 0, ep, 1.0, "home", ep_passes=deep_pass, zone_side="right", pass_aware=True, transition_v2=False,
    )
    assert r_deep["type"] == "carry" and r_deep["actor"]["sweater"] == 13
    very_deep_pass = [{**near_pass[0], "origin_player_xy": [2050.0, 400.0], "dest_player_xy": [1880.0, 450.0]}]
    r_vdeep = classify_exit_ownership(
        poss, 0, ep, 1.0, "home", ep_passes=very_deep_pass, zone_side="right", pass_aware=True, transition_v2=True,
    )
    assert r_vdeep["type"] == "carry" and r_vdeep["actor"]["sweater"] == 13

    # 3. Solo carry across t=1.0, then pass AFTER crossing at t=1.12 -> stays carry by carrier #14
    ep_c = _linear_ep_frames(xs_out, owners=["10"] * 12 + [None] * 3 + ["11"] * 10)
    poss_c = _poss_index([[0.0, 1.2, "controlled", "10"], [1.2, 1.5, "loose", None], [1.5, 2.4, "controlled", "11"]])
    post_pass = [{
        "team": "home",
        "passer_id": "10",
        "receiver_id": "11",
        "t_release": 1.12,
        "t_receive": 1.5,
        "origin_player_xy": [1470.0, 500.0],
        "dest_player_xy": [1320.0, 500.0],
        "pass_prob": 0.95,
    }]
    r_carry = classify_exit_ownership(poss_c, 0, ep_c, 1.0, "home", ep_passes=post_pass, zone_side="right", pass_aware=True)
    assert r_carry["type"] == "carry" and r_carry["actor"]["sweater"] == 14


def test_pass_aware_loose_clear_vs_entry_pass_in_and_rollback(monkeypatch, tmp_path):
    # 1. Loose clear: #14 clears at t=0.2, puck crosses t=1.0 loose, teammate #13 recovers late at t=2.2 (dt=1.2s) -> fwd_lost
    xs_out = [1700 - 20 * i for i in range(30)]
    ep = _linear_ep_frames(xs_out, owners=["10"] * 3 + [None] * 19 + ["11"] * 8)
    poss = _poss_index([[0.0, 0.2, "controlled", "10"], [0.2, 2.2, "loose", None], [2.2, 2.9, "controlled", "11"]])
    r_clr = classify_exit_ownership(poss, 0, ep, 1.0, "home", ep_passes=[], zone_side="right", pass_aware=True)
    assert r_clr["type"] == "fwd_lost" and r_clr["actor"]["sweater"] == 14

    # 2. Cross-line attacking pass-in (one-timer / brief reception missed by stints) -> C credited to receiver #13
    xs_in = [1400 + 25 * i for i in range(25)]
    ep_in = _linear_ep_frames(xs_in, owners=["10"] * 8 + [None] * 17)
    poss_in = _poss_index([[0.0, 0.7, "controlled", "10"], [0.7, 2.4, "loose", None]])
    pass_in = [{
        "team": "home",
        "passer_id": "10",
        "receiver_id": "11",
        "t_release": 0.7,
        "t_receive": 1.3,
        "origin_player_xy": [1420.0, 500.0],
        "dest_player_xy": [1620.0, 500.0],
        "pass_prob": 0.88,
    }]
    r_en = classify_entry_ownership(poss_in, 0, ep_in, 1.0, "home", ep_passes=pass_in, zone_side="right", pass_aware=True)
    assert r_en["type"] == "C" and r_en["actor"]["sweater"] == 14  # v3 credits passer (#14)
    r_en_v2 = classify_entry_ownership(
        poss_in, 0, ep_in, 1.0, "home", ep_passes=pass_in, zone_side="right", pass_aware=True, transition_v3=False
    )
    assert r_en_v2["type"] == "C" and r_en_v2["actor"]["sweater"] == 13  # v2 rollback credits receiver

    # 3. Post-line opponent touch does NOT hijack last_pre_pid on a dump-in
    poss_dump = _poss_index([[0.0, 0.9, "controlled", "10"], [1.02, 1.8, "controlled", "20"]])
    r_dump = classify_entry_ownership(poss_dump, 0, ep_in, 1.0, "home", ep_passes=[], zone_side="right", pass_aware=True)
    assert r_dump["type"] == "D" and r_dump["actor"]["sweater"] == 14

    # 4. Rollback flag & env resolution + load_entity_puck_segment
    assert DEFAULT_PASS_AWARE_TRANSITIONS is True
    monkeypatch.delenv("HOCKEYVISION_PASS_AWARE_TRANSITIONS", raising=False)
    assert use_pass_aware_transitions(None) is True
    monkeypatch.setenv("HOCKEYVISION_PASS_AWARE_TRANSITIONS", "1")
    assert use_pass_aware_transitions(None) is True
    assert use_pass_aware_transitions(False) is False
    monkeypatch.setenv("HOCKEYVISION_PASS_AWARE_TRANSITIONS", "0")
    assert use_pass_aware_transitions(None) is False
    assert use_pass_aware_transitions(True) is True

    import json
    ep_dir = tmp_path / "entity_puck"
    ep_dir.mkdir()
    (ep_dir / "g_seg0000.json").write_text(json.dumps({"frames": [{"t": 0.0}], "passes": [{"t_release": 0.1}]}))
    fr, pa = load_entity_puck_segment(tmp_path, "g_seg0000")
    assert len(fr) == 1 and len(pa) == 1
    (ep_dir / "g_seg0001.json").write_text(json.dumps({"frames": [{"t": 0.0}]}))
    fr2, pa2 = load_entity_puck_segment(tmp_path, "g_seg0001")
    assert len(fr2) == 1 and pa2 == []


def test_v2_exit_claims_fixes_camera_none_bug_and_tier3_fallback():
    # Slow camera sweep (< 500 in/s) crosses right BL (1500) outward at t=2.0,
    # while ep_frames shows actual crossing at t=1.0 and puck_retracked is silent.
    retrack_empty = {"frames": []}
    cam_slow = {"frames": [
        {"video_time_sec": round(1.5 + 0.1 * i, 2), "passed_gate": True,
         "camera": {"target_xy_inches": [1580.0 - 20.0 * i, 500.0]}}
        for i in range(10)  # 200 in/s outward (< 500 gate)
    ]}
    ep_exit = _linear_ep_frames([1600.0 - 15.0 * i for i in range(25)])  # crosses 1500 at t~0.67

    # Legacy (v2=False) exhibits the cam_mode="none" bug: ungated camera fires and suppresses 10 Hz exit.
    cl_v1 = entity_exit_claims(retrack_empty, ep_exit, camera_payload=cam_slow, transition_v2=False)
    assert [c["source"] for c in cl_v1] == ["camera"]

    # v2=True fixes the bug: emits accurate entity_puck_10hz crossing and ignores slow camera pan.
    cl_v2 = entity_exit_claims(retrack_empty, ep_exit, camera_payload=cam_slow, transition_v2=True)
    assert [c["source"] for c in cl_v2] == ["entity_puck_10hz"]
    assert abs(cl_v2[0]["video_time_sec"] - 0.67) < 0.15

    # Tier-3 fallback: fast (>= 500 in/s) camera exit fires ONLY when both puck_retracked & 10 Hz are silent.
    ep_cutaway = [{"t": round(0.1 * i, 2), "x": None, "y": None, "prob": 0.0, "non_broadcast": True} for i in range(30)]
    cam_fast = {"frames": [
        {"video_time_sec": round(1.5 + 0.05 * i, 2), "passed_gate": True,
         "camera": {"target_xy_inches": [1650.0 - 40.0 * i, 500.0]}}
        for i in range(10)  # 800 in/s outward (>= 500 gate)
    ]}
    cl_t3 = entity_exit_claims(retrack_empty, ep_cutaway, camera_payload=cam_fast, transition_v2=True)
    assert [c["source"] for c in cl_t3] == ["camera"]


def test_v2_exit_outward_breakout_pass_vs_sideways_and_contested_clear_recovery():
    # 1. Half-wall / top-of-circle outward breakout pass (origin 298 -> dest 655, 245 in inside left BL=900,
    #    outward progress 357 in >= 60, prob=0.83, rec at t_v-0.6s) -> fwd_kept by passer #14 under v2.
    xs_left_out = [600.0 + 30.0 * i for i in range(25)]  # crosses BL=900 at t=1.0
    ep = _linear_ep_frames(xs_left_out, owners=["10"] * 3 + [None] * 1 + ["11"] * 21)
    poss = _poss_index([[0.0, 0.25, "controlled", "10"], [0.40, 2.4, "controlled", "11"]])
    breakout_pass = [{
        "team": "home",
        "passer_id": "10",
        "receiver_id": "11",
        "t_release": 0.25,
        "t_receive": 0.40,
        "origin_player_xy": [298.0, 450.0],
        "dest_player_xy": [655.0, 450.0],  # 245 in inside BL=900
        "pass_prob": 0.83,
    }]
    r_v2 = classify_exit_ownership(poss, 0, ep, 1.0, "home", ep_passes=breakout_pass, zone_side="left", transition_v2=True)
    assert r_v2["type"] == "fwd_kept" and r_v2["actor"]["sweater"] == 14

    # Sideways D-to-D pass at same depth (outward progress 10 in < 60) stays carry by receiver #13.
    sideways_pass = [{**breakout_pass[0], "origin_player_xy": [645.0, 200.0], "dest_player_xy": [655.0, 700.0]}]
    r_side = classify_exit_ownership(poss, 0, ep, 1.0, "home", ep_passes=sideways_pass, zone_side="left", transition_v2=True)
    assert r_side["type"] == "carry" and r_side["actor"]["sweater"] == 13

    # 2. Contested clear defending actor recovery: home #14 clears, opp #34 briefly deflects pre-line,
    #    then puck exits loose -> v2 recovers home #14; true opp pullback stays actor=None.
    poss_defl = _poss_index([
        [0.0, 0.5, "controlled", "10"],
        [0.7, 0.85, "controlled", "20"],
        [1.4, 2.4, "controlled", "20"],
    ])
    ep_defl = _linear_ep_frames(xs_left_out, owners=["10"] * 5 + [None] * 2 + ["20"] * 2 + [None] * 5 + ["20"] * 11)
    r_rec = classify_exit_ownership(poss_defl, 0, ep_defl, 1.0, "home", ep_passes=[], zone_side="left", transition_v2=True)
    assert r_rec["type"] == "fwd_lost" and r_rec["actor"]["sweater"] == 14 and r_rec["exiting_team_anchor"] == "defending"

    poss_pull = _poss_index([[0.2, 2.0, "controlled", "20"]])
    ep_pull = _linear_ep_frames(xs_left_out, owners=["20"] * 25)
    r_pull = classify_exit_ownership(poss_pull, 0, ep_pull, 1.0, "home", ep_passes=[], zone_side="left", transition_v2=True)
    assert r_pull["unambiguous_pullback"] is True and r_pull["actor"] is None


def test_v2_entry_fixes_opp_actor_pass_tip_dz_release_tref_and_phantom():
    # 1. Never attribute attacking entry to opposing-team player.
    xs_in = [1100.0 - 20.0 * i for i in range(25)]  # crosses left BL=900 at t=1.0
    ep_loose = _linear_ep_frames(xs_in, owners=["20"] * 5 + [None] * 20)
    poss_opp = _poss_index([[0.0, 0.5, "controlled", "20"], [0.5, 2.4, "loose", None]])
    r_opp_v1 = classify_entry_ownership(poss_opp, 0, ep_loose, 1.0, "home", ep_passes=[], zone_side="left", transition_v2=False)
    r_opp_v2 = classify_entry_ownership(poss_opp, 0, ep_loose, 1.0, "home", ep_passes=[], zone_side="left", transition_v2=True)
    assert r_opp_v1["actor"]["team"] == "TOR"  # legacy bug
    assert r_opp_v2["actor"] is None  # v2 fix

    # 2. Pre-line pass-then-tip/dump attributes forward receiver (#13), NOT defenseman passer (#14).
    xs_dz_pass = [1700.0 - 80.0 * i for i in range(25)]  # crosses left BL=900 at t=1.0
    ep_tip = _linear_ep_frames(xs_dz_pass, owners=["10"] * 2 + [None] * 23)
    poss_tip = _poss_index([[0.0, 0.15, "controlled", "10"], [0.15, 2.4, "loose", None]])
    tip_pass = [{
        "team": "home",
        "passer_id": "10",
        "receiver_id": "11",
        "t_release": 0.10,
        "t_receive": 0.80,
        "origin_player_xy": [1690.0, 500.0],
        "dest_player_xy": [1050.0, 500.0],  # 150 in outside left BL=900
        "pass_prob": 0.61,
    }]
    r_tip = classify_entry_ownership(poss_tip, 0, ep_tip, 1.0, "home", ep_passes=tip_pass, zone_side="left", transition_v2=True)
    assert r_tip["type"] == "D" and r_tip["actor"]["sweater"] == 13

    # 3. Own-D-zone release (>600 in behind own BL) with no pass/NZ touch clears bogus dump actor;
    #    neutral-zone red-line dump (<=600 in) retains dumper.
    r_dz = classify_entry_ownership(poss_tip, 0, ep_tip, 1.0, "home", ep_passes=[], zone_side="left", transition_v2=True)
    assert r_dz["type"] == "D" and r_dz["actor"] is None

    xs_nz_dump = [1300.0 - 40.0 * i for i in range(25)]  # release at x~1260 (360 in <= 600 in outside left BL=900)
    ep_nz = _linear_ep_frames(xs_nz_dump, owners=["10"] * 2 + [None] * 23)
    r_nz = classify_entry_ownership(poss_tip, 0, ep_nz, 1.0, "home", ep_passes=[], zone_side="left", transition_v2=True)
    assert r_nz["type"] == "D" and r_nz["actor"]["sweater"] == 14

    # 4. Recent 10 Hz attacking touch supersedes stale (>0.35s) upstream stint.
    ep_touch = _linear_ep_frames(xs_nz_dump, owners=["10"] * 2 + [None] * 4 + ["11", "11"] + [None] * 17)
    r_touch = classify_entry_ownership(poss_tip, 0, ep_touch, 1.0, "home", ep_passes=[], zone_side="left", transition_v2=True)
    assert r_touch["type"] == "D" and r_touch["actor"]["sweater"] == 13

    # 5. Early retrack timestamp t_v=0.65 when actual 10 Hz crossing is t=1.0 and player dumps at t=0.95 -> D under v2.
    ep_early = _linear_ep_frames([1300.0 + 20.0 * i for i in range(25)], owners=["10"] * 10 + [None] * 15)  # right BL=1500 at t=1.0
    poss_early = _poss_index([[0.0, 0.95, "controlled", "10"], [0.95, 2.4, "loose", None]])
    r_ev1 = classify_entry_ownership(poss_early, 0, ep_early, 0.65, "home", ep_passes=[], zone_side="right", transition_v2=False)
    r_ev2 = classify_entry_ownership(poss_early, 0, ep_early, 0.65, "home", ep_passes=[], zone_side="right", transition_v2=True)
    assert r_ev1["type"] == "C"  # legacy early-t_v phantom carry
    assert r_ev2["type"] == "D" and r_ev2["actor"]["sweater"] == 14

    # 6. Phantom never-left-OZ retrack jitter suppressed under v2.
    retrack_jit = {"frames": [
        {"t": 0.90, "x": 1495.0, "y": 500.0, "state": "tracked", "sigma": 6.0},
        {"t": 0.95, "x": 1498.0, "y": 500.0, "state": "tracked", "sigma": 6.0},
        {"t": 1.05, "x": 1520.0, "y": 500.0, "state": "tracked", "sigma": 6.0},
        {"t": 1.15, "x": 1560.0, "y": 500.0, "state": "tracked", "sigma": 6.0},
    ]}
    ep_stay_in = _linear_ep_frames([1550.0] * 15)  # strictly >= 50 in inside right BL=1500
    assert len(entity_entry_claims(retrack_jit, ep_stay_in, transition_v2=False)) == 1
    assert entity_entry_claims(retrack_jit, ep_stay_in, transition_v2=True) == []


def test_v2_switch_env_and_default_rollback(monkeypatch):
    assert DEFAULT_TRANSITION_ATTRIBUTION_V2 is True
    monkeypatch.delenv("HOCKEYVISION_TRANSITION_ATTRIBUTION_V2", raising=False)
    assert use_transition_attribution_v2(None) is True
    monkeypatch.setenv("HOCKEYVISION_TRANSITION_ATTRIBUTION_V2", "1")
    assert use_transition_attribution_v2(None) is True
    assert use_transition_attribution_v2(False) is False
    monkeypatch.setenv("HOCKEYVISION_TRANSITION_ATTRIBUTION_V2", "0")
    assert use_transition_attribution_v2(None) is False
    assert use_transition_attribution_v2(True) is True


def test_v3_entry_stretch_pass_in_self_chip_and_brief_dump_retention():
    xs_in = [1300.0 + 20.0 * i for i in range(30)]  # crosses right BL=1500 at t=1.0
    ep_in = _linear_ep_frames(xs_in, owners=["10"] * 9 + [None] * 21)

    # 1. Stretch pass-in received at t=1.95 (dt=0.95s > legacy 0.75s, <= v3 1.10s) -> C credited to passer #14
    poss_stretch = _poss_index([[0.0, 0.85, "controlled", "10"], [1.95, 2.9, "controlled", "11"]])
    r_v2 = classify_entry_ownership(poss_stretch, 0, ep_in, 1.0, "home", ep_passes=[], zone_side="right", transition_v3=False)
    r_v3 = classify_entry_ownership(poss_stretch, 0, ep_in, 1.0, "home", ep_passes=[], zone_side="right", transition_v3=True)
    assert r_v2["type"] == "D" and r_v2["actor"]["sweater"] == 14
    assert r_v3["type"] == "C" and r_v3["actor"]["sweater"] == 14

    # 2. Late-starting receiver span (t0=1.05 > t_ref-0.05) does NOT hijack cross-line pass-in from passer #14
    poss_late = _poss_index([[0.0, 0.85, "controlled", "10"], [1.05, 2.5, "controlled", "11"]])
    r_late_v2 = classify_entry_ownership(poss_late, 0, ep_in, 1.0, "home", ep_passes=[], zone_side="right", transition_v3=False)
    r_late_v3 = classify_entry_ownership(poss_late, 0, ep_in, 1.0, "home", ep_passes=[], zone_side="right", transition_v3=True)
    assert r_late_v2["type"] == "C" and r_late_v2["actor"]["sweater"] == 13
    assert r_late_v3["type"] == "C" and r_late_v3["actor"]["sweater"] == 14

    # 3. Self-chip-and-retrieve across blue line (same player #14 reacquires at t=1.80, no opponent touch) -> C under v3;
    #    with opponent touch in between -> stays D!
    poss_chip = _poss_index([[0.0, 0.85, "controlled", "10"], [1.80, 2.8, "controlled", "10"]])
    r_chip_v2 = classify_entry_ownership(poss_chip, 0, ep_in, 1.0, "home", ep_passes=[], zone_side="right", transition_v3=False)
    r_chip_v3 = classify_entry_ownership(poss_chip, 0, ep_in, 1.0, "home", ep_passes=[], zone_side="right", transition_v3=True)
    assert r_chip_v2["type"] == "D"
    assert r_chip_v3["type"] == "C" and r_chip_v3["actor"]["sweater"] == 14

    poss_chip_opp = _poss_index([[0.0, 0.85, "controlled", "10"], [1.10, 1.40, "controlled", "20"], [1.80, 2.8, "controlled", "10"]])
    r_chip_opp = classify_entry_ownership(poss_chip_opp, 0, ep_in, 1.0, "home", ep_passes=[], zone_side="right", transition_v3=True)
    assert r_chip_opp["type"] == "D"

    # 4. Brief Viterbi overhang (< 0.50s post-line attacking control) on a dump-in -> D under v3
    ep_ov = _linear_ep_frames(xs_in, owners=["10"] * 13 + [None] * 17)
    poss_ov = _poss_index([[0.0, 1.35, "controlled", "10"], [1.35, 2.9, "loose", None]])
    r_ov_v2 = classify_entry_ownership(poss_ov, 0, ep_ov, 1.0, "home", ep_passes=[], zone_side="right", transition_v3=False)
    r_ov_v3 = classify_entry_ownership(poss_ov, 0, ep_ov, 1.0, "home", ep_passes=[], zone_side="right", transition_v3=True)
    assert r_ov_v2["type"] == "C"
    assert r_ov_v3["type"] == "D" and r_ov_v3["actor"]["sweater"] == 14


def test_v3_exit_gap_bridge_latest_contradiction_handoff_retain_and_clear_actor():
    # 1. Short non-broadcast/camera-gate gap (3.0s) from deep inside right DZ (1700) to outside (1350) -> bridged under v3
    ep_gap = [
        {"t": 0.0, "x": 1720.0, "y": 500.0, "prob": 0.9, "non_broadcast": False},
        {"t": 0.1, "x": 1700.0, "y": 500.0, "prob": 0.9, "non_broadcast": False},
        {"t": 3.1, "x": 1350.0, "y": 500.0, "prob": 0.9, "non_broadcast": False},
        {"t": 3.2, "x": 1320.0, "y": 500.0, "prob": 0.9, "non_broadcast": False},
    ]
    assert entity_exit_claims({"frames": []}, ep_gap, transition_v3=False) == []
    cl_v3 = entity_exit_claims({"frames": []}, ep_gap, transition_v3=True)
    assert len(cl_v3) == 1 and cl_v3[0]["source"] == "entity_puck_10hz" and cl_v3[0]["exited_side"] == "right"

    # 2. Latest-sample tracked-puck contradiction: early glint deep inside at t+0.25 (dep=90 >= 60)
    #    overridden by later tracked sample near the blue line at t+0.80 (dep=20 < 60, no retrack crossing)
    ep_out = _linear_ep_frames([1600.0 - 20.0 * i for i in range(20)])  # crosses right BL=1500 at t=0.5
    ret_glint = {"frames": [
        {"t": 0.75, "x": 1590.0, "y": 500.0, "state": "tracked", "sigma": 8.0},
        {"t": 1.30, "x": 1520.0, "y": 500.0, "state": "tracked", "sigma": 6.0},
    ]}
    assert entity_exit_claims(ret_glint, ep_out, transition_v3=False) == []
    cl_glint = entity_exit_claims(ret_glint, ep_out, transition_v3=True)
    assert len(cl_glint) == 1 and cl_glint[0]["source"] == "entity_puck_10hz"

    # 3. Stint-handoff fallback works even when ep_passes has unrelated passes elsewhere in segment
    xs_left_out = [650.0 + 25.0 * i for i in range(25)]  # crosses left BL=900 at t=1.0
    ep_ho = _linear_ep_frames(xs_left_out, owners=["10"] * 3 + [None] * 3 + ["11"] * 19)
    poss_ho = _poss_index([[0.0, 0.25, "controlled", "10"], [0.60, 2.4, "controlled", "11"]])
    unrelated_pass = [{"team": "home", "passer_id": "10", "receiver_id": "11", "t_release": 50.0, "t_receive": 50.5, "pass_prob": 0.9}]
    r_ho_v2 = classify_exit_ownership(poss_ho, 0, ep_ho, 1.0, "home", ep_passes=unrelated_pass, zone_side="left", transition_v3=False)
    r_ho_v3 = classify_exit_ownership(poss_ho, 0, ep_ho, 1.0, "home", ep_passes=unrelated_pass, zone_side="left", transition_v3=True)
    assert r_ho_v2["type"] == "carry" and r_ho_v2["actor"]["sweater"] == 13
    assert r_ho_v3["type"] == "fwd_kept" and r_ho_v3["actor"]["sweater"] == 14

    # 4. Retained-possession gate: immediate neutral-zone turnover (<0.40s def control, opp takes over) -> fwd_lost
    poss_turn = _poss_index([[0.0, 1.30, "controlled", "10"], [1.45, 2.4, "controlled", "20"]])
    ep_turn = _linear_ep_frames(xs_left_out, owners=["10"] * 13 + [None] * 2 + ["20"] * 10)
    r_t_v2 = classify_exit_ownership(poss_turn, 0, ep_turn, 1.0, "home", ep_passes=[], zone_side="left", transition_v3=False)
    r_t_v3 = classify_exit_ownership(poss_turn, 0, ep_turn, 1.0, "home", ep_passes=[], zone_side="left", transition_v3=True)
    assert r_t_v2["type"] == "carry"
    assert r_t_v3["type"] == "fwd_lost" and r_t_v3["actor"]["sweater"] == 14

    # 5. Contested clear actor recovery when opponent intercepts right at blue line after defender held pre-line
    poss_ic = _poss_index([[0.0, 0.55, "controlled", "10"], [0.75, 2.4, "controlled", "20"]])
    ep_ic = _linear_ep_frames(xs_left_out, owners=["10"] * 6 + [None] * 2 + ["20"] * 17)
    r_ic_v2 = classify_exit_ownership(poss_ic, 0, ep_ic, 1.0, "home", ep_passes=[], zone_side="left", transition_v3=False)
    r_ic_v3 = classify_exit_ownership(poss_ic, 0, ep_ic, 1.0, "home", ep_passes=[], zone_side="left", transition_v3=True)
    assert r_ic_v2["actor"] is None and r_ic_v2["unambiguous_pullback"] is True
    assert r_ic_v3["type"] == "fwd_lost" and r_ic_v3["actor"]["sweater"] == 14 and r_ic_v3["unambiguous_pullback"] is False


def test_v3_switch_env_and_default_rollback(monkeypatch):
    assert DEFAULT_TRANSITION_TYPING_V3 is True
    monkeypatch.delenv("HOCKEYVISION_TRANSITION_TYPING_V3", raising=False)
    assert use_transition_typing_v3(None) is True
    monkeypatch.setenv("HOCKEYVISION_TRANSITION_TYPING_V3", "1")
    assert use_transition_typing_v3(None) is True
    assert use_transition_typing_v3(False) is False
    monkeypatch.setenv("HOCKEYVISION_TRANSITION_TYPING_V3", "0")
    assert use_transition_typing_v3(None) is False
    assert use_transition_typing_v3(True) is True


def test_v3_gap_bridged_exit_typing_anchors_to_post_gap_and_honest_dk():
    # 3.0 s blackout gap (t=0.1 -> t=3.1) crossing right BL=1500 outward (1700 -> 1350);
    # interpolated crossing t_c ~ 1.81 lies strictly inside empty blackout frames.
    ep_gap = [
        {"t": 0.0, "x": 1720.0, "y": 500.0, "prob": 0.9, "non_broadcast": False, "ctrl_owner_id": "10", "ctrl_owner_prob": 0.9},
        {"t": 0.1, "x": 1700.0, "y": 500.0, "prob": 0.9, "non_broadcast": False, "ctrl_owner_id": "10", "ctrl_owner_prob": 0.9},
        {"t": 3.1, "x": 1350.0, "y": 500.0, "prob": 0.9, "non_broadcast": False, "ctrl_owner_id": "11", "ctrl_owner_prob": 0.9},
        {"t": 3.2, "x": 1320.0, "y": 500.0, "prob": 0.9, "non_broadcast": False, "ctrl_owner_id": "11", "ctrl_owner_prob": 0.9},
    ]
    cl = entity_exit_claims({"frames": []}, ep_gap, transition_v3=True)
    assert len(cl) == 1
    t_c = cl[0]["video_time_sec"]
    assert 0.5 < t_c < 2.8

    # 1. Defending teammate #13 retains control upon camera return at t=3.2 (post_dt=0.1s <= 0.75s, def_2s=1.8s)
    #    after #14 initiated pre-gap -> fwd_kept credited to #14 (NOT misclassified as fwd_lost!).
    poss_pass = _poss_index([[0.0, 0.1, "controlled", "10"], [3.2, 5.0, "controlled", "11"]])
    r_pass = classify_exit_ownership(poss_pass, 0, ep_gap, t_c, "home", ep_passes=[], zone_side="right", transition_v3=True)
    assert r_pass["type"] == "fwd_kept" and r_pass["actor"]["sweater"] == 14
    assert r_pass["exiting_team_anchor"] == "defending"
    assert not r_pass.get("skip_kinematic_fallback")

    # 2. Same defending player #14 retains control upon camera return -> carry credited to #14.
    poss_carry = _poss_index([[0.0, 0.1, "controlled", "10"], [3.1, 5.0, "controlled", "10"]])
    r_carry = classify_exit_ownership(poss_carry, 0, ep_gap, t_c, "home", ep_passes=[], zone_side="right", transition_v3=True)
    assert r_carry["type"] == "carry" and r_carry["actor"]["sweater"] == 14

    # 3. Short gap (3.0s <= 3.5s) returning in neutral zone (x=1350 -> 150 in outside right BL <= 600 in)
    #    with opponent immediately in control -> fwd_lost credited to pre-gap clearer #14.
    poss_lost = _poss_index([[0.0, 0.1, "controlled", "10"], [3.1, 4.8, "controlled", "20"]])
    r_lost = classify_exit_ownership(poss_lost, 0, ep_gap, t_c, "home", ep_passes=[], zone_side="right", transition_v3=True)
    assert r_lost["type"] == "fwd_lost" and r_lost["actor"]["sweater"] == 14

    # 4. Long blackout (5.0s > 3.5s) returning deep in far end without defending possession ->
    #    honest DK with skip_kinematic_fallback=True (never blindly turned into fwd_lost), preserving pre-gap actor #14.
    ep_long_gap = [
        {"t": 0.0, "x": 1720.0, "y": 500.0, "prob": 0.9, "non_broadcast": False},
        {"t": 0.1, "x": 1700.0, "y": 500.0, "prob": 0.9, "non_broadcast": False},
        {"t": 5.1, "x": 200.0, "y": 500.0, "prob": 0.9, "non_broadcast": False},
        {"t": 5.2, "x": 180.0, "y": 500.0, "prob": 0.9, "non_broadcast": False},
    ]
    poss_long = _poss_index([[0.0, 0.1, "controlled", "10"], [5.2, 6.5, "controlled", "20"]])
    r_dk = classify_exit_ownership(poss_long, 0, ep_long_gap, 1.5, "home", ep_passes=[], zone_side="right", transition_v3=True)
    assert r_dk["type"] == "DK" and r_dk.get("skip_kinematic_fallback") is True
    assert r_dk["actor"]["sweater"] == 14
