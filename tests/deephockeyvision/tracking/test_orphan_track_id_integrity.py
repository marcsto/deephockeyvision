"""Unit tests for orphan track_id FK integrity across continuity, splits, and camera validity."""

from __future__ import annotations

from deephockeyvision.tracking.camera_validity import filter_nonbroadcast_track_frames
from deephockeyvision.tracking.continuity import ContinuityConfig, apply_continuity
from deephockeyvision.tracking.game_tracks import (
    IdentityJoinConfig,
    _apply_track_cuts,
    attach_identities,
    split_nonplayer_chimeras,
)
from deephockeyvision.tracking.identity_graph_apply import synchronize_detection_track_ids


def _orphan_track_ids(payload: dict) -> list[tuple[int, int]]:
    valid = {int(tr["track_id"]) for tr in payload.get("tracks") or ()}
    orphans = []
    for fr in payload.get("frames") or ():
        fi = int(fr["frame_index"])
        for p in fr.get("players") or ():
            tid = p.get("track_id")
            if tid is not None and int(tid) not in valid:
                orphans.append((fi, int(tid)))
    return orphans


def test_synchronize_detection_track_ids_clears_dangling_fk_and_preserves_lineage() -> None:
    payload = {
        "tracks": [
            {
                "track_id": 0,
                "source_track_id": 0,
                "source_track_ids": [0, 30],
                "frames": [
                    {"frame_index": 10, "source_track_id": 0, "x_in": 2120.0, "y_in": 536.0},
                    {"frame_index": 14, "source_track_id": 30, "x_in": 2115.0, "y_in": 540.0},
                ],
            }
        ],
        "frames": [
            {
                "frame_index": 10,
                "players": [
                    {"track_id": 0, "bbox": [715.0, 234.0, 802.0, 331.0], "x_in": 2120.0, "y_in": 536.0},
                    # Absorbed concurrent sibling row dropped from host track at fi=10
                    {"track_id": 30, "source_track_id": None, "bbox": [715.0, 258.0, 817.0, 353.0], "x_in": 2101.0, "y_in": 572.0},
                ],
            },
            {
                "frame_index": 14,
                "players": [
                    {"track_id": 30, "bbox": [720.0, 240.0, 805.0, 335.0], "x_in": 2115.0, "y_in": 540.0},
                ],
            },
        ],
    }

    # Legacy default (clear_unmatched=False) leaves dangling track_id=30 at fi=10
    import copy
    legacy = copy.deepcopy(payload)
    diag_legacy = synchronize_detection_track_ids(legacy, clear_unmatched=False)
    assert diag_legacy["linked_detections"] == 2
    assert diag_legacy["unmatched_detections"] == 1
    assert diag_legacy["cleared_detections"] == 0
    assert legacy["frames"][0]["players"][1]["track_id"] == 30
    assert _orphan_track_ids(legacy) == [(10, 30)]

    # Candidate (clear_unmatched=True) clears dangling track_id=None while preserving source_track_id=30
    diag = synchronize_detection_track_ids(payload, clear_unmatched=True)
    assert diag["linked_detections"] == 2
    assert diag["unmatched_detections"] == 1
    assert diag["cleared_detections"] == 1
    assert payload["frames"][0]["players"][0]["track_id"] == 0
    assert payload["frames"][0]["players"][1]["track_id"] is None
    assert payload["frames"][0]["players"][1]["source_track_id"] == 30
    assert payload["frames"][1]["players"][0]["track_id"] == 0
    assert payload["frames"][1]["players"][0]["source_track_id"] == 30
    assert _orphan_track_ids(payload) == []


def test_apply_continuity_p1b_merge_clears_orphans_and_prunes_overlapping_ghost_box() -> None:
    """Reproduces 2026020223 Tile 4 (seg27 f339049): P1b merges tid=30 into tid=0,
    clearing dangling track_id=30 and pruning the overlapping duplicate box (IoU>=0.50),
    while neutralizing any distant non-overlapping untracked detection on a blind game."""
    fis = [100 + 4 * k for k in range(10)]
    host_frames = [
        {"frame_index": fi, "video_time_sec": fi / 60.0, "x_in": 2120.0, "y_in": 536.0, "pos_std_in": 6.0, "interpolated": False}
        for fi in fis
    ]
    sib_frames = [
        {"frame_index": fi, "video_time_sec": fi / 60.0, "x_in": 2102.0, "y_in": 570.0, "pos_std_in": 6.0, "interpolated": False}
        for fi in fis[:6]
    ]
    payload = {
        "source_fps": 60.0,
        "team_label_check": {"verdict": "blind"},
        "tracks": [
            {
                "track_id": 0,
                "team": "home",
                "clf": {"pred": "home", "probs": [1.0, 0.0, 0.0, 0.0]},
                "start_frame": fis[0],
                "end_frame": fis[-1],
                "frames": host_frames,
                "identity": {
                    "player_id": 8482964,
                    "sweater": "72",
                    "name": "Xhekaj",
                    "team_side": "home",
                    "join_frames": 30,
                    "assign_confidence": 0.98,
                },
            },
            {
                "track_id": 30,
                "team": "home",
                "clf": {"pred": "home", "probs": [1.0, 0.0, 0.0, 0.0]},
                "start_frame": fis[0],
                "end_frame": fis[5],
                "frames": sib_frames,
                "identity": {
                    "player_id": 8482964,
                    "sweater": "72",
                    "name": "Xhekaj",
                    "team_side": "home",
                    "join_frames": 10,
                    "assign_confidence": 0.95,
                },
            },
        ],
        "n_tracks": 2,
        "frames": [
            {
                "frame_index": fi,
                "video_time_sec": fi / 60.0,
                "players": (
                    [
                        {
                            "track_id": 0,
                            "team": "home",
                            "clf": "home",
                            "bbox": [715.7, 234.1, 801.9, 331.3],
                            "x_in": 2120.6,
                            "y_in": 536.5,
                        },
                        # Frame 0: overlapping ghost duplicate (IoU ~0.535 -> pruned!)
                        # Frame 1..5: distant non-overlapping box (kept as track_id=None, blind -> team='unknown')
                        {
                            "track_id": 30,
                            "team": "home",
                            "clf": "home",
                            "bbox": [715.7, 258.7, 817.0, 353.3] if idx == 0 else [600.0, 260.0, 660.0, 340.0],
                            "x_in": 2101.6 if idx == 0 else 2050.0,
                            "y_in": 572.6 if idx == 0 else 590.0,
                        },
                    ]
                    if idx < 6
                    else [
                        {
                            "track_id": 0,
                            "team": "home",
                            "clf": "home",
                            "bbox": [715.7, 234.1, 801.9, 331.3],
                            "x_in": 2120.6,
                            "y_in": 536.5,
                        }
                    ]
                ),
            }
            for idx, fi in enumerate(fis)
        ],
    }

    cfg = ContinuityConfig(enabled=True, p1b_enabled=True, clear_orphan_track_ids=True)
    stats = apply_continuity(payload, cfg)
    assert stats["p1b"]["merge_sets"] == 1
    assert _orphan_track_ids(payload) == []
    # Frame 0 ghost duplicate box (tid=30, IoU=0.535) must be completely pruned!
    assert len(payload["frames"][0]["players"]) == 1
    assert payload["frames"][0]["players"][0]["track_id"] == 0
    # Frame 1 distant non-overlapping absorbed detection has track_id=None and neutralized blind team
    assert len(payload["frames"][1]["players"]) == 2
    untracked = [p for p in payload["frames"][1]["players"] if p["track_id"] is None]
    assert len(untracked) == 1
    assert untracked[0]["source_track_id"] == 30
    assert untracked[0]["team"] == "unknown"


def test_apply_continuity_p1a_emptied_track_clears_orphan() -> None:
    fis = [0, 4, 8, 12]
    payload = {
        "source_fps": 60.0,
        "tracks": [
            {
                "track_id": 1,
                "team": "home",
                "frames": [
                    {"frame_index": fi, "video_time_sec": fi / 60.0, "x_in": 500.0, "y_in": 500.0, "interpolated": False}
                    for fi in fis
                ],
                "identity": {"player_id": 10, "team_side": "home", "join_frames": 40, "assign_confidence": 0.95},
            },
            {
                "track_id": 2,
                "team": "home",
                "frames": [
                    {"frame_index": fi, "video_time_sec": fi / 60.0, "x_in": 510.0, "y_in": 500.0, "interpolated": True}
                    for fi in fis[1:3]
                ],
                "identity": {"player_id": 10, "team_side": "home", "join_frames": 2, "assign_confidence": 0.50},
            },
        ],
        "n_tracks": 2,
        "frames": [
            {
                "frame_index": fi,
                "video_time_sec": fi / 60.0,
                "players": [
                    {"track_id": 1, "bbox": [100, 100, 160, 200], "x_in": 500.0, "y_in": 500.0},
                    *([{"track_id": 2, "bbox": [102, 102, 162, 202], "x_in": 510.0, "y_in": 500.0}] if fi in (4, 8) else []),
                ],
            }
            for fi in fis
        ],
    }

    stats = apply_continuity(payload, ContinuityConfig(enabled=True, p1b_enabled=False, clear_orphan_track_ids=True))
    assert stats["p1a"]["tracks_emptied"] == 1
    assert _orphan_track_ids(payload) == []
    # High-IoU orphan boxes from emptied track 2 are pruned
    assert all(len(fr["players"]) == 1 for fr in payload["frames"])


def test_apply_track_cuts_sync_drops_all_interpolated_piece_without_orphans() -> None:
    tr = {
        "track_id": 5,
        "source_track_id": 5,
        "team": "home",
        "start_frame": 0,
        "end_frame": 20,
        "frames": [
            {"frame_index": 0, "x_in": 100.0, "y_in": 200.0, "interpolated": False, "source_track_id": 5},
            {"frame_index": 4, "x_in": 110.0, "y_in": 200.0, "interpolated": False, "source_track_id": 5},
            {"frame_index": 8, "x_in": 120.0, "y_in": 200.0, "interpolated": True, "source_track_id": 5},
            {"frame_index": 12, "x_in": 130.0, "y_in": 200.0, "interpolated": True, "source_track_id": 5},
            {"frame_index": 16, "x_in": 400.0, "y_in": 200.0, "interpolated": False, "source_track_id": 5},
            {"frame_index": 20, "x_in": 410.0, "y_in": 200.0, "interpolated": False, "source_track_id": 5},
        ],
    }
    payload = {
        "tracks": [tr],
        "n_tracks": 1,
        "frames": [
            {"frame_index": 0, "players": [{"track_id": 5, "source_track_id": 5, "clf": "home", "bbox": [10, 10, 50, 90]}]},
            {"frame_index": 4, "players": [{"track_id": 5, "source_track_id": 5, "clf": "home", "bbox": [10, 10, 50, 90]}]},
            # Detection in middle slice (8..12) whose track piece is all-interpolated -> dropped!
            {"frame_index": 8, "players": [{"track_id": 5, "source_track_id": 5, "clf": "away", "bbox": [20, 10, 60, 90]}]},
            {"frame_index": 16, "players": [{"track_id": 5, "source_track_id": 5, "clf": "away", "bbox": [100, 10, 140, 90]}]},
            {"frame_index": 20, "players": [{"track_id": 5, "source_track_id": 5, "clf": "away", "bbox": [100, 10, 140, 90]}]},
        ],
    }
    pieces, _ = _apply_track_cuts(
        payload,
        tr,
        [8, 16],
        100,
        [(0, "home"), (4, "home"), (8, "away"), (16, "away"), (20, "away")],
        sync_splits=True,
    )
    payload["tracks"] = pieces
    payload["n_tracks"] = len(pieces)
    assert [p["track_id"] for p in pieces] == [5, 101]
    assert _orphan_track_ids(payload) == []
    assert payload["frames"][0]["players"][0]["track_id"] == 5
    assert payload["frames"][2]["players"][0]["track_id"] is None
    assert payload["frames"][3]["players"][0]["track_id"] == 101
    assert payload["frames"][3]["players"][0]["source_track_id"] == 101
    assert all(fr["source_track_id"] == 101 for fr in pieces[1]["frames"])
    # Downstream synchronize_detection_track_ids must link every surviving piece with 0 collisions/orphans
    diag = synchronize_detection_track_ids(payload, clear_unmatched=True)
    assert diag["source_frame_collisions"] == 0
    assert _orphan_track_ids(payload) == []


def test_attach_identities_split_replacements_remaps_detections_zero_orphans() -> None:
    """Partial-overlap exclusivity split inside attach_identities must remap
    frames[].players[].track_id cleanly to the split pieces with 0 orphan track_ids."""
    # Track 1 owns pid=100 over frames 0..296 (75 frames, stronger).
    # Track 2 overlaps track 1 on frames 140..296 (157 frames > 2.0s, far apart >90 in -> unmergeable)
    # and runs solo 300..396 (25 frames) for pid=100.
    fis_1 = [k * 4 for k in range(75)]
    fis_2 = [140 + k * 4 for k in range(65)]
    all_fis = sorted(set(fis_1) | set(fis_2))
    payload = {
        "source_fps": 60.0,
        "frame_size": [1920, 1080],
        "tracks": [
            {
                "track_id": 1,
                "team": "home",
                "clf": {"pred": "home", "probs": [1.0, 0.0, 0.0, 0.0]},
                "start_frame": fis_1[0],
                "end_frame": fis_1[-1],
                "frames": [
                    {"frame_index": fi, "video_time_sec": fi / 60.0, "x_in": 400.0, "y_in": 300.0, "interpolated": False}
                    for fi in fis_1
                ],
            },
            {
                "track_id": 2,
                "team": "home",
                "clf": {"pred": "home", "probs": [1.0, 0.0, 0.0, 0.0]},
                "start_frame": fis_2[0],
                "end_frame": fis_2[-1],
                "frames": [
                    {"frame_index": fi, "video_time_sec": fi / 60.0, "x_in": 700.0, "y_in": 700.0, "interpolated": False}
                    for fi in fis_2
                ],
            },
        ],
        "n_tracks": 2,
        "frames": [
            {
                "frame_index": fi,
                "video_time_sec": fi / 60.0,
                "players": [
                    *(
                        [{"track_id": 1, "team": "home", "clf": "home", "bbox": [100.0, 100.0, 160.0, 220.0], "x_in": 400.0, "y_in": 300.0}]
                        if fi in fis_1
                        else []
                    ),
                    *(
                        [{"track_id": 2, "team": "home", "clf": "home", "bbox": [500.0, 400.0, 560.0, 520.0], "x_in": 700.0, "y_in": 700.0}]
                        if fi in fis_2
                        else []
                    ),
                ],
            }
            for fi in all_fis
        ],
    }
    id_seg = {
        "stride": 4,
        "identity_frame_width": 1920,
        "tracklets": [
            {
                "track_id": 10,
                "status": "player",
                "player_id": 100,
                "sweater": "17",
                "name": "Strome",
                "team_side": "home",
                "confidence": 0.99,
                "frames": [[fi, 100.0, 100.0, 160.0, 220.0] for fi in fis_1],
            },
            {
                "track_id": 20,
                "status": "player",
                "player_id": 100,
                "sweater": "17",
                "name": "Strome",
                "team_side": "home",
                "confidence": 0.95,
                "frames": [[fi, 500.0, 400.0, 560.0, 520.0] for fi in fis_2],
            },
        ],
    }

    cfg = IdentityJoinConfig(recover_partial_overlap_exclusivity=True, sync_split_track_ids=True)
    attach_identities(payload, id_seg, config=cfg, identity_width=1920.0, team_labels="normal")
    assert _orphan_track_ids(payload) == []
    # Track 2 should have been split into overlap piece (tid=2) + solo recovered piece (tid=3)
    tids = sorted(int(tr["track_id"]) for tr in payload["tracks"])
    assert len(tids) == 3
    solo_tid = max(tids)
    # Solo-window detections at fi >= 300 must point to the new solo piece track_id!
    late_tids = {
        p["track_id"]
        for fr in payload["frames"]
        if fr["frame_index"] >= 300
        for p in fr["players"]
    }
    assert late_tids == {solo_tid}


def test_filter_nonbroadcast_track_frames_clears_orphans() -> None:
    payload = {
        "stride": 4,
        "source_fps": 60.0,
        "tracks": [
            {
                "track_id": 9,
                "start_frame": 0,
                "end_frame": 4,
                "frames": [
                    {"frame_index": 0, "video_time_sec": 0.0, "x_in": 500.0, "y_in": 500.0},
                    {"frame_index": 4, "video_time_sec": 4 / 60.0, "x_in": 510.0, "y_in": 500.0},
                ],
            }
        ],
        "n_tracks": 1,
        "frames": [
            {"frame_index": 0, "video_time_sec": 0.0, "camera_trust": "non_broadcast", "players": [{"track_id": 9, "bbox": [0, 0, 50, 100]}]},
            {"frame_index": 4, "video_time_sec": 4 / 60.0, "camera_trust": "non_broadcast", "players": [{"track_id": 9, "bbox": [0, 0, 50, 100]}]},
        ],
    }
    removed = filter_nonbroadcast_track_frames(payload, clear_orphan_track_ids=True)
    assert removed == 2
    assert payload["tracks"] == []
    assert _orphan_track_ids(payload) == []
    assert all(p["track_id"] is None for fr in payload["frames"] for p in fr["players"])


def test_orphan_integrity_production_defaults_enabled() -> None:
    from deephockeyvision.tracking.camera_validity import DEFAULT_CLEAR_NONBROADCAST_TRACK_IDS
    from deephockeyvision.tracking.identity_graph_apply import DEFAULT_CLEAR_ORPHAN_TRACK_IDS

    assert DEFAULT_CLEAR_ORPHAN_TRACK_IDS is True
    assert ContinuityConfig().clear_orphan_track_ids is True
    assert IdentityJoinConfig().sync_split_track_ids is True
    assert DEFAULT_CLEAR_NONBROADCAST_TRACK_IDS is True
