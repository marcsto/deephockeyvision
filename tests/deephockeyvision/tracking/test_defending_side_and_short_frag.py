"""Unit tests for Cycle 5 Stage-3 guards:
- Empirical per-period ``home_defending_side`` verification & crease-prior protection
  (``bkl-20261214-004653-983f``).
- Occluded/fallen short unnamed head/tail fragment absorption
  (``bkl-20261213-221838-3ee3``).
"""

from __future__ import annotations

import copy

import pytest

from deephockeyvision.tracking.continuity import (
    DEFAULT_SHORT_FRAG_RELINK,
    ContinuityConfig,
    absorb_short_adjacent_fragments,
    apply_continuity,
    short_frag_relink_enabled,
)
from deephockeyvision.tracking.game_tracks import (
    DEFAULT_VERIFY_DEFENDING_SIDE,
    apply_defending_crease_team_prior,
    attach_identities,
    verify_defending_side_enabled,
    verify_period_defending_sides,
)


class _StubGamePeriods:
    def __init__(self, mapping: dict[int, str]):
        self._mapping = dict(mapping)

    def home_defending_side(self, period: int) -> str | None:
        return self._mapping.get(int(period))


def _crease_track(
    tid: int,
    *,
    phys_side: str,
    clf_probs: list[float],
    n_frames: int = 12,
    start_fi: int = 100,
    step: int = 4,
) -> tuple[dict, list[dict]]:
    x = 165.0 if phys_side == "left" else 2235.0
    y = 510.0
    pred = "home" if clf_probs[0] >= clf_probs[1] else "away"
    frames = []
    det_rows = []
    for k in range(n_frames):
        fi = start_fi + k * step
        frames.append(
            {
                "frame_index": fi,
                "video_time_sec": round(fi / 60.0, 4),
                "x_in": x + (k % 2) * 1.0,
                "y_in": y + (k % 3) * 1.0,
                "speed_in_s": 5.0,
                "interpolated": False,
            }
        )
        det_rows.append(
            {
                "frame_index": fi,
                "players": [
                    {
                        "track_id": tid,
                        "bbox": [100.0, 200.0, 150.0, 300.0] if phys_side == "left" else [1100.0, 200.0, 1150.0, 300.0],
                        "x_in": x,
                        "y_in": y,
                        "team": pred,
                        "clf": pred,
                        "team_conf": max(clf_probs[0], clf_probs[1]),
                    }
                ],
            }
        )
    tr = {
        "track_id": tid,
        "start_frame": frames[0]["frame_index"],
        "end_frame": frames[-1]["frame_index"],
        "team": pred,
        "clf": {"pred": pred, "probs": clf_probs},
        "frames": frames,
        "identity": None,
    }
    return tr, det_rows


def _make_crease_segment(
    seg_id: str,
    period: int,
    specs: list[tuple[int, str, list[float]]],
    *,
    goalie_tracklets: list[dict] | None = None,
) -> tuple[str, dict, dict]:
    tracks = []
    frames_by_fi: dict[int, list[dict]] = {}
    for tid, phys_side, probs in specs:
        tr, det_rows = _crease_track(tid, phys_side=phys_side, clf_probs=probs)
        tracks.append(tr)
        for row in det_rows:
            frames_by_fi.setdefault(row["frame_index"], []).extend(row["players"])
    payload = {
        "frame_size": [1280, 720],
        "source_fps": 60.0,
        "tracks": tracks,
        "n_tracks": len(tracks),
        "frames": [{"frame_index": fi, "players": ps} for fi, ps in sorted(frames_by_fi.items())],
    }
    id_seg = {
        "period": period,
        "identity_frame_width": 1280.0,
        "tracklets": goalie_tracklets or [],
    }
    return seg_id, payload, id_seg


def test_verify_period_defending_sides_overrides_inverted_period_and_protects_goalies():
    # PBP says P2 home defends 'right', but 5 segments across P2 decisively show
    # home in 'left' crease (10 tracks) and away in 'right' crease (5 tracks) -> 15 contra vs 0 agree.
    gp = _StubGamePeriods({2: "right"})
    items = [
        _make_crease_segment(
            f"seg_{i:04d}",
            2,
            [
                (1, "left", [0.95, 0.03, 0.01, 0.01]),
                (2, "left", [0.92, 0.05, 0.01, 0.02]),
                (3, "right", [0.04, 0.94, 0.01, 0.01]),
            ],
        )
        for i in range(5)
    ]
    eff, audit = verify_period_defending_sides(items, gp, team_labels="normal")
    assert eff[2] == "left"
    assert audit[2]["status"] == "overridden"
    assert audit[2]["pbp_side"] == "right"
    assert audit[2]["contra_votes"] == 15
    assert audit[2]["agree_votes"] == 0

    # Verify attach_identities + apply_defending_crease_team_prior with corrected side
    # keeps home goalie in left crease instead of wiping it out & flipping it to away.
    _seg_id, pl, id_seg = items[0]
    id_seg["tracklets"] = [
        {
            "tracklet_id": 99,
            "status": "player",
            "player_id": 8474596,
            "sweater": 34,
            "name": "Allen",
            "team_side": "home",
            "confidence": 0.998,
            "frames": [[100 + k * 4, 100.0, 200.0, 150.0, 300.0, False] for k in range(12)],
        }
    ]
    out = attach_identities(
        copy.deepcopy(pl),
        id_seg,
        identity_width=1280.0,
        team_labels="normal",
        goalie_ids=frozenset({"8474596"}),
        home_defending_side=eff[2],
    )
    t1 = next(t for t in out["tracks"] if t["track_id"] == 1)
    assert t1["identity"] is not None
    assert t1["identity"]["name"] == "Allen"
    assert t1["team"] == "home"


def test_verify_period_defending_sides_respects_normal_reversed_and_blind_controls():
    gp = _StubGamePeriods({1: "right"})

    # 1) Normal agreeing period -> keeps PBP, zero flip
    normal_items = [
        _make_crease_segment(
            f"n_{i}",
            1,
            [(1, "right", [0.95, 0.03, 0.01, 0.01]), (2, "left", [0.03, 0.95, 0.01, 0.01])],
        )
        for i in range(5)
    ]
    eff_n, aud_n = verify_period_defending_sides(normal_items, gp, team_labels="normal")
    assert eff_n[1] == "right"
    assert aud_n[1]["status"] == "verified_pbp"

    # 2) Reversed (white-at-home) agreeing period: raw npclf probs are inverted
    #    (home in white looks like away=[0.04, 0.94] on right; away in dark looks like home=[0.94, 0.04] on left).
    #    Must flip raw appearance polarity and NOT falsely override PBP!
    rev_items = [
        _make_crease_segment(
            f"r_{i}",
            1,
            [(1, "right", [0.04, 0.94, 0.01, 0.01]), (2, "left", [0.94, 0.04, 0.01, 0.01])],
        )
        for i in range(5)
    ]
    eff_r, aud_r = verify_period_defending_sides(rev_items, gp, team_labels="reversed")
    assert eff_r[1] == "right"
    assert aud_r[1]["status"] == "verified_pbp"
    assert aud_r[1]["agree_votes"] == 10
    assert aud_r[1]["contra_votes"] == 0

    # 3) Blind (color-vs-color): raw npclf calls EVERY track 'home' (even on left crease!).
    #    Must ignore raw npclf completely and never falsely invert PBP; with goalie identity votes
    #    matching PBP, stays verified_pbp.
    blind_items = [
        _make_crease_segment(
            f"b_{i}",
            1,
            [(1, "left", [0.95, 0.03, 0.01, 0.01]), (2, "left", [0.94, 0.04, 0.01, 0.01])],
            goalie_tracklets=[
                {
                    "tracklet_id": 10 + i,
                    "status": "player",
                    "player_id": 99001,
                    "team_side": "away",
                    "confidence": 0.99,
                    "frames": [[100 + k * 4, 100.0, 200.0, 150.0, 300.0, False] for k in range(10)],
                }
            ],
        )
        for i in range(5)
    ]
    eff_b, aud_b = verify_period_defending_sides(
        blind_items, gp, team_labels="blind", goalie_ids=frozenset({"99001"})
    )
    assert eff_b[1] == "right"
    assert aud_b[1]["status"] == "verified_pbp"
    assert aud_b[1]["clf_votes"] == 0
    assert aud_b[1]["goalie_id_votes"] == 5

    # 4) Unverified crease prior guard: when defending_side_verified=False, never overwrite!
    _sid, pl_u, _seg = normal_items[0]
    t_left = next(t for t in pl_u["tracks"] if t["track_id"] == 2)
    t_left["team"] = "away"
    fixed_blocked = apply_defending_crease_team_prior(
        pl_u, "left", defending_side_verified=False
    )
    assert fixed_blocked == 0
    assert t_left["team"] == "away"


def test_verify_period_defending_sides_infers_when_pbp_missing_and_env_rollback(monkeypatch):
    items = [
        _make_crease_segment(
            f"m_{i}",
            4,
            [(1, "left", [0.95, 0.03, 0.01, 0.01]), (2, "right", [0.03, 0.95, 0.01, 0.01])],
        )
        for i in range(5)
    ]
    eff, aud = verify_period_defending_sides(items, None, team_labels="normal")
    assert eff[4] == "left"
    assert aud[4]["status"] == "inferred_no_pbp"

    # Env resolution & explicit override (promoted default-ON)
    assert DEFAULT_VERIFY_DEFENDING_SIDE is True
    monkeypatch.delenv("HOCKEYVISION_VERIFY_DEFENDING_SIDE", raising=False)
    assert verify_defending_side_enabled() is True
    monkeypatch.setenv("HOCKEYVISION_VERIFY_DEFENDING_SIDE", "1")
    assert verify_defending_side_enabled() is True
    monkeypatch.setenv("HOCKEYVISION_VERIFY_DEFENDING_SIDE", "0")
    assert verify_defending_side_enabled() is False
    assert verify_defending_side_enabled(True) is True
    assert verify_defending_side_enabled(False) is False


def _make_short_frag_payload(
    *,
    short_team: str = "away",
    short_tcs: list[float] | None = None,
    short_box: list[float] | None = None,
    host_box: list[float] | None = None,
    add_overlapping_opp: bool = False,
    add_rival_adjacent: bool = False,
    add_exclusivity_conflict: bool = False,
    id_seg_tracklets: list[dict] | None = None,
) -> tuple[dict, dict]:
    """Synthetic fallen/occluded short head fragment (tid=194) -> host (tid=218)."""
    short_box = short_box or [787.0, 550.0, 872.0, 609.0]  # horizontal fallen (w=85 > h=59)
    host_box = host_box or [784.0, 550.0, 871.0, 610.0]  # IoU ~0.94 with short_box
    short_tcs = short_tcs or [0.92, 0.91, 0.50, 0.73, 0.50, 0.52]
    n_short = len(short_tcs)
    n_host = 25

    short_frames = []
    host_frames = []
    det_by_fi: dict[int, list[dict]] = {}

    for k in range(n_short):
        fi = 100 + k * 4
        short_frames.append(
            {
                "frame_index": fi,
                "video_time_sec": round(fi / 60.0, 4),
                "x_in": 1410.0 - k * 0.4,
                "y_in": 647.0,
                "interpolated": False,
            }
        )
        det_by_fi.setdefault(fi, []).append(
            {
                "track_id": 194,
                "bbox": list(short_box),
                "x_in": 1410.0 - k * 0.4,
                "y_in": 647.0,
                "team": short_team,
                "clf": short_team,
                "team_conf": short_tcs[k],
            }
        )
        if add_overlapping_opp:
            det_by_fi[fi].append(
                {
                    "track_id": 196,
                    "bbox": [750.0, 460.0, 830.0, 575.0],
                    "x_in": 1390.0,
                    "y_in": 600.0,
                    "team": "away",
                    "clf": "away",
                    "team_conf": 0.95,
                }
            )

    host_start_fi = 100 + n_short * 4
    for k in range(n_host):
        fi = host_start_fi + k * 4
        host_frames.append(
            {
                "frame_index": fi,
                "video_time_sec": round(fi / 60.0, 4),
                "x_in": 1407.0 - k * 0.5,
                "y_in": 648.0,
                "interpolated": False,
            }
        )
        det_by_fi.setdefault(fi, []).append(
            {
                "track_id": 218,
                "bbox": list(host_box),
                "x_in": 1407.0 - k * 0.5,
                "y_in": 648.0,
                "team": "home",
                "clf": "home",
                "team_conf": 0.95,
            }
        )

    tracks = [
        {
            "track_id": 194,
            "start_frame": short_frames[0]["frame_index"],
            "end_frame": short_frames[-1]["frame_index"],
            "team": short_team,
            "clf": {"pred": short_team, "probs": [0.0, 1.0, 0.0, 0.0] if short_team == "away" else [1.0, 0.0, 0.0, 0.0]},
            "frames": short_frames,
            "identity": None,
        },
        {
            "track_id": 218,
            "start_frame": host_frames[0]["frame_index"],
            "end_frame": host_frames[-1]["frame_index"],
            "team": "home",
            "clf": {"pred": "home", "probs": [0.98, 0.02, 0.0, 0.0]},
            "frames": host_frames,
            "identity": {
                "player_id": 8483457,
                "sweater": 48,
                "name": "Hutson",
                "team_side": "home",
                "assign_confidence": 0.998,
                "join_frames": 25,
                "join_coverage": 1.0,
                "join_purity": 1.0,
                "is_goalie": False,
            },
        },
    ]

    if add_rival_adjacent:
        rival_frames = [
            {
                "frame_index": host_start_fi + k * 4,
                "video_time_sec": round((host_start_fi + k * 4) / 60.0, 4),
                "x_in": 1412.0,
                "y_in": 649.0,
                "interpolated": False,
            }
            for k in range(10)
        ]
        for f in rival_frames:
            det_by_fi.setdefault(f["frame_index"], []).append(
                {
                    "track_id": 300,
                    "bbox": [790.0, 545.0, 865.0, 608.0],
                    "x_in": 1412.0,
                    "y_in": 649.0,
                    "team": "away",
                    "clf": "away",
                    "team_conf": 0.90,
                }
            )
        tracks.append(
            {
                "track_id": 300,
                "start_frame": rival_frames[0]["frame_index"],
                "end_frame": rival_frames[-1]["frame_index"],
                "team": "away",
                "clf": {"pred": "away", "probs": [0.05, 0.95, 0.0, 0.0]},
                "frames": rival_frames,
                "identity": None,
            }
        )

    if add_exclusivity_conflict:
        tracks.append(
            {
                "track_id": 400,
                "start_frame": short_frames[0]["frame_index"],
                "end_frame": short_frames[-1]["frame_index"],
                "team": "home",
                "clf": {"pred": "home", "probs": [0.95, 0.05, 0.0, 0.0]},
                "frames": [
                    {
                        "frame_index": short_frames[k]["frame_index"],
                        "video_time_sec": short_frames[k]["video_time_sec"],
                        "x_in": 600.0,
                        "y_in": 500.0,
                        "interpolated": False,
                    }
                    for k in range(len(short_frames))
                ],
                "identity": {
                    "player_id": 8483457,
                    "sweater": 48,
                    "name": "Hutson",
                    "team_side": "home",
                    "assign_confidence": 0.95,
                    "join_frames": 6,
                    "join_coverage": 1.0,
                    "join_purity": 1.0,
                },
            }
        )

    payload = {
        "frame_size": [1280, 720],
        "source_fps": 60.0,
        "tracks": tracks,
        "n_tracks": len(tracks),
        "frames": [
            {"frame_index": fi, "video_time_sec": round(fi / 60.0, 4), "players": ps}
            for fi, ps in sorted(det_by_fi.items())
        ],
    }
    id_seg = {
        "period": 2,
        "identity_frame_width": 1280.0,
        "tracklets": id_seg_tracklets or [],
    }
    return payload, id_seg


def test_short_frag_absorbs_fallen_occluded_hutson_tier1_and_syncs_fk():
    # Exact analog of 2025021014 seg0042 tid=194 -> tid=218 (Hutson #48)
    id_tls = [
        {
            "tracklet_id": 1684,
            "status": "player",
            "player_id": 8483457,
            "sweater": 48,
            "name": "Hutson",
            "team_side": "home",
            "confidence": 0.998,
            "frames": [[100 + k * 4, 787.0, 550.0, 872.0, 609.0, False] for k in range(6)],
        }
    ]
    pl, id_seg = _make_short_frag_payload(add_overlapping_opp=True, id_seg_tracklets=id_tls)
    cfg = ContinuityConfig(enabled=True, p1b_enabled=True, stitch_enabled=False, absorb_short_fragments=True)
    stats = apply_continuity(pl, cfg, identity_seg=id_seg, identity_width=1280.0)
    assert stats["short_frag"]["absorbed"] == 1
    assert stats["short_frag"]["tier1_id_confirmed"] == 1
    assert [t["track_id"] for t in pl["tracks"]] == [218]
    t218 = pl["tracks"][0]
    assert t218["start_frame"] == 100
    assert t218["team"] == "home"
    assert t218["identity"]["name"] == "Hutson"
    # Every absorbed detection row now points to track_id=218 with team='home'
    for fr in pl["frames"]:
        for p in fr["players"]:
            if p.get("source_track_id") == 194:
                assert p["track_id"] == 218
                assert p["team"] == "home"


def test_short_frag_rejects_conflicting_id_high_conf_opp_ambiguous_and_exclusivity():
    cfg = ContinuityConfig(enabled=True, p1b_enabled=True, stitch_enabled=False, absorb_short_fragments=True)

    # 1) Conflicting identity engine vote -> HARD REJECT
    conflict_tls = [
        {
            "tracklet_id": 500,
            "status": "player",
            "player_id": 8482720,
            "sweater": 23,
            "name": "Knies",
            "team_side": "away",
            "confidence": 0.95,
            "frames": [[100 + k * 4, 787.0, 550.0, 872.0, 609.0, False] for k in range(4)],
        }
    ]
    pl_c, seg_c = _make_short_frag_payload(add_overlapping_opp=True, id_seg_tracklets=conflict_tls)
    st_c = absorb_short_adjacent_fragments(pl_c, cfg, identity_seg=seg_c, identity_width=1280.0)
    assert st_c["absorbed"] == 0
    assert st_c["rejected_id_conflict"] == 1

    # 2) Identity-dark high-confidence opposing skater (standing, high tc) -> REJECT
    pl_h, seg_h = _make_short_frag_payload(
        short_tcs=[0.95, 0.94, 0.93, 0.92, 0.91, 0.90],
        short_box=[787.0, 480.0, 840.0, 609.0],
        host_box=[786.0, 480.0, 839.0, 609.0],
        add_overlapping_opp=False,
        id_seg_tracklets=[],
    )
    st_h = absorb_short_adjacent_fragments(pl_h, cfg, identity_seg=seg_h, identity_width=1280.0)
    assert st_h["absorbed"] == 0

    # 3) Identity-dark low-conf occluded fallen fragment -> ABSORBED via Tier 2
    pl_d, seg_d = _make_short_frag_payload(
        short_tcs=[0.55, 0.58, 0.52, 0.54, 0.51, 0.53],
        add_overlapping_opp=True,
        id_seg_tracklets=[],
    )
    st_d = absorb_short_adjacent_fragments(pl_d, cfg, identity_seg=seg_d, identity_width=1280.0)
    assert st_d["absorbed"] == 1
    assert st_d["tier2_dark_visual"] == 1

    # 4) Ambiguous merged-box split (two adjacent tracks at boundary) -> REJECT
    pl_a, seg_a = _make_short_frag_payload(add_rival_adjacent=True, id_seg_tracklets=[])
    st_a = absorb_short_adjacent_fragments(pl_a, cfg, identity_seg=seg_a, identity_width=1280.0)
    assert st_a["absorbed"] == 0
    assert st_a["rejected_ambiguous"] == 1

    # 5) Player exclusivity conflict (another Hutson track overlaps short span) -> REJECT
    pl_e, seg_e = _make_short_frag_payload(add_exclusivity_conflict=True, id_seg_tracklets=[])
    st_e = absorb_short_adjacent_fragments(pl_e, cfg, identity_seg=seg_e, identity_width=1280.0)
    assert st_e["absorbed"] == 0
    assert st_e["rejected_exclusivity"] == 1


def test_short_frag_disabled_is_byte_exact_and_env_rollback(monkeypatch):
    id_tls = [
        {
            "tracklet_id": 1684,
            "status": "player",
            "player_id": 8483457,
            "sweater": 48,
            "name": "Hutson",
            "team_side": "home",
            "confidence": 0.998,
            "frames": [[100 + k * 4, 787.0, 550.0, 872.0, 609.0, False] for k in range(6)],
        }
    ]
    pl_off, seg = _make_short_frag_payload(add_overlapping_opp=True, id_seg_tracklets=id_tls)
    pl_before = copy.deepcopy(pl_off)
    assert DEFAULT_SHORT_FRAG_RELINK is True
    monkeypatch.delenv("HOCKEYVISION_SHORT_FRAG_RELINK", raising=False)
    assert short_frag_relink_enabled() is True
    monkeypatch.setenv("HOCKEYVISION_SHORT_FRAG_RELINK", "0")
    assert short_frag_relink_enabled() is False
    st = absorb_short_adjacent_fragments(
        pl_off,
        ContinuityConfig(enabled=True, p1b_enabled=True, stitch_enabled=False),
        identity_seg=seg,
        identity_width=1280.0,
    )
    assert st["enabled"] is False
    assert st["absorbed"] == 0
    assert "continuity_short_frag" not in pl_off
    assert pl_off == pl_before

    monkeypatch.setenv("HOCKEYVISION_SHORT_FRAG_RELINK", "1")
    assert short_frag_relink_enabled() is True
    assert short_frag_relink_enabled(False) is False
