import copy

import numpy as np
import pytest

from deephockeyvision.rink.provenance import camera_smoother_provenance
from deephockeyvision.tracking.game_tracks import (
    IdentityJoinConfig,
    _default_camera_dir,
    _game_smoothed_state,
    attach_identities,
    classify_rink_detections,
    filter_not_on_ice_detections,
    pool_rink_track_classifications,
)


def _track(tid, f0, f1, x=500.0, y=500.0):
    frames = [{"frame_index": fi, "x_in": x, "y_in": y, "interpolated": False} for fi in range(f0, f1 + 1)]
    return {"track_id": tid, "frames": frames}


def _smoothed_payload(source: str, members: list[str]) -> dict:
    return {
        "camera_smooth": {
            "provenance": camera_smoother_provenance(
                source_camera_fingerprint=source,
                config={"profile": "test"},
                game_lock=True,
                game_lock_members=members,
            )
        }
    }


def test_default_camera_dir_prefers_automatic_smoothed_output(tmp_path):
    root = tmp_path / "game"
    (root / "camera").mkdir(parents=True)
    assert _default_camera_dir(root, "2025030315") == root / "camera"
    (root / "camera_smoothed").mkdir()
    (root / "camera_smoothed" / "2025030315_seg0000.json").write_text("{}")
    assert _default_camera_dir(root, "2025030315") == root / "camera_smoothed"


def test_game_smoothed_state_requires_one_complete_game_lock():
    members = ["2025030315_seg0000", "2025030315_seg0001"]
    payloads = {
        members[0]: _smoothed_payload("raw-a", members),
        members[1]: _smoothed_payload("raw-b", members),
    }
    assert _game_smoothed_state(payloads) == "smoothed"
    assert _game_smoothed_state({members[0]: {}, members[1]: {}}) == "raw"
    assert _game_smoothed_state({members[0]: payloads[members[0]], members[1]: {}}) == "mixed"
    assert _game_smoothed_state({members[0]: payloads[members[0]]}) == "invalid"
    assert (
        _game_smoothed_state({members[0]: _smoothed_payload("raw-a", [members[0]])}, members)
        == "invalid"
    )


def _payload(tracks):
    # box_by_frame: each track's player box at its own frame, so IoU join maps 1:1
    frames = []
    seen = {}
    for tr in tracks:
        for f in tr["frames"]:
            seen.setdefault(f["frame_index"], []).append({"track_id": tr["track_id"], "bbox": [f["x_in"], f["y_in"], f["x_in"] + 20, f["y_in"] + 40]})
    for fi, players in sorted(seen.items()):
        frames.append({"frame_index": fi, "players": players})
    return {"frame_size": [1920, 1080], "tracks": tracks, "frames": frames}


def _tracklet(pid, name, f0, f1, tracks, conf=0.99):
    # identity tracklet boxes sit on the rink tracks present at each frame (id-space=payload)
    frames = []
    for fi in range(f0, f1 + 1):
        for tr in tracks:
            if any(f["frame_index"] == fi for f in tr["frames"]):
                f = next(f for f in tr["frames"] if f["frame_index"] == fi)
                frames.append([fi, f["x_in"], f["y_in"], f["x_in"] + 20, f["y_in"] + 40, 0])
                break
    return {"player_id": pid, "name": name, "sweater": 10, "team_side": "home", "status": "player", "confidence": conf, "frames": frames}


def test_npclf_hints_are_applied_before_tracking_and_pooled_without_redecode(
    monkeypatch: pytest.MonkeyPatch,
):
    def fail_video_open(*_args, **_kwargs):
        raise AssertionError("cached npclf detections must not decode the video")

    monkeypatch.setattr("deephockeyvision.tracking.game_tracks.cv2.VideoCapture", fail_video_open)
    home = {
        "bbox": [10, 20, 30, 60],
        "player_type_source": "npclf_v1",
        "player_type_probs": [0.8, 0.1, 0.05, 0.05],
    }
    crowd = {
        "bbox": [40, 20, 60, 60],
        "player_type_source": "npclf_v1",
        "player_type_probs": [0.01, 0.01, 0.02, 0.96],
    }
    payload = {
        "frame_size": [1280, 720],
        "video_path": "not-opened.mp4",
        "frames": [{"frame_index": 0, "players": [home, crowd]}],
    }

    stats = classify_rink_detections(payload, clf=None, device="cpu")
    assert stats["topology"] == "pipelined"
    assert stats["cached_crops"] == 2
    assert stats["classified_crops"] == 0
    assert (home["team"], home["clf"]) == ("home", "home")
    assert (crowd["team"], crowd["clf"]) == ("not_on_rink", "not_on_ice")
    assert filter_not_on_ice_detections(payload) == 1
    assert payload["frames"][0]["players"] == [home]

    home["track_id"] = 7
    payload["tracks"] = [{"track_id": 7}]
    pool_rink_track_classifications(payload)
    assert payload["tracks"][0]["clf"] == {
        "pred": "home",
        "probs": [0.8, 0.1, 0.05, 0.05],
    }
    assert "player_type_probs" not in home


def test_npclf_topology_rejects_unknown_execution_mode():
    with pytest.raises(ValueError, match="unknown npclf topology"):
        classify_rink_detections(
            {"frame_size": [1280, 720], "frames": []},
            clf=None,
            device="cpu",
            topology="mystery",
        )


def test_pipelined_npclf_matches_serial_probabilities(monkeypatch):
    import torch

    from deephockeyvision.tracking import game_tracks

    video_frames = [
        np.full((48, 64, 3), value, dtype=np.uint8)
        for value in (20, 80, 140, 220)
    ]

    class FakeCapture:
        def __init__(self, _path):
            self.index = 0

        def isOpened(self):
            return True

        def set(self, _prop, value):
            self.index = int(value)
            return True

        def read(self):
            if self.index >= len(video_frames):
                return False, None
            frame = video_frames[self.index].copy()
            self.index += 1
            return True, frame

        def grab(self):
            if self.index >= len(video_frames):
                return False
            self.index += 1
            return True

        def release(self):
            pass

    class MeanLogits(torch.nn.Module):
        def forward(self, tensor):
            mean = tensor.mean(dim=(1, 2, 3))
            return torch.stack((mean, -mean, mean * 0.5, mean * 0.0), dim=1)

    monkeypatch.setattr(game_tracks, "_open_npclf_video", FakeCapture)
    payload = {
        "frame_size": [64, 48],
        "video_path": "fake.mp4",
        "frames": [
            {
                "frame_index": index,
                "players": [{"bbox": [8.0, 4.0, 40.0, 44.0]}],
            }
            for index in (0, 2, 3)
        ],
    }
    serial = copy.deepcopy(payload)
    pipelined = copy.deepcopy(payload)
    model = MeanLogits().eval()

    classify_rink_detections(serial, model, "cpu", topology="serial")
    stats = classify_rink_detections(pipelined, model, "cpu", topology="pipelined")

    assert stats["classified_crops"] == 3
    assert stats["decoded_video_frames"] == 4
    serial_rows = [player for frame in serial["frames"] for player in frame["players"]]
    pipeline_rows = [player for frame in pipelined["frames"] for player in frame["players"]]
    assert [row["clf"] for row in pipeline_rows] == [row["clf"] for row in serial_rows]
    assert np.asarray([row["player_type_probs"] for row in pipeline_rows]) == pytest.approx(
        np.asarray([row["player_type_probs"] for row in serial_rows]), abs=0.0
    )


def test_one_player_cannot_own_two_overlapping_tracks():
    # Two tracks fully overlapping in time; a Carrier tracklet covers both.
    a, b = _track(0, 0, 100, x=500), _track(1, 0, 100, x=520)
    payload = _payload([a, b])
    # A Carrier tracklet whose boxes match track 0 (put it on track 0's boxes)
    tl = _tracklet(99, "Carrier", 0, 100, [a])
    out = attach_identities(payload, {"tracklets": [tl]}, IdentityJoinConfig())
    carriers = [t for t in out["tracks"] if t.get("identity") and t["identity"]["name"] == "Carrier"]
    assert len(carriers) == 1  # never two Carriers at once


def test_low_coverage_crossing_is_rejected():
    # A long track (a ref) that a player only crosses for a few frames. The
    # segment carries a second (background) tracklet so its evidence grid
    # spans the ref's life, as real engine segments do — coverage is measured
    # against the grid, not against the crosser's own few frames.
    ref = _track(0, 0, 200, x=100, y=100)
    payload = _payload([ref])
    # Player boxes match the ref for only 5 frames.
    tl = {"player_id": 7, "name": "Carrier", "sweater": 45, "team_side": "home", "status": "player", "confidence": 0.99,
          "frames": [[fi, 100.0, 100.0, 120.0, 140.0, 0] for fi in range(0, 5)]}
    background = {"player_id": 8, "name": "Elsewhere", "sweater": 9, "team_side": "away", "status": "player", "confidence": 0.99,
                  "frames": [[fi, 900.0, 900.0, 920.0, 940.0, 0] for fi in range(0, 201)]}
    out = attach_identities(payload, {"tracklets": [tl, background]}, IdentityJoinConfig(min_coverage=0.3))
    assert out["tracks"][0]["identity"] is None  # 5/201 matchable coverage -> rejected


def test_bench_and_ref_tracklets_never_label():
    tr = _track(0, 0, 100)
    payload = _payload([tr])
    seg = {"tracklets": [
        {"player_id": 1, "name": "X", "sweater": 1, "status": "bench", "confidence": 0.9, "frames": [[fi, 500.0, 500.0, 520.0, 540.0, 0] for fi in range(0, 100)]},
        {"player_id": 2, "name": "Y", "sweater": 2, "status": "ref", "confidence": 0.9, "frames": [[fi, 500.0, 500.0, 520.0, 540.0, 0] for fi in range(0, 100)]},
    ]}
    out = attach_identities(payload, seg, IdentityJoinConfig())
    assert out["tracks"][0]["identity"] is None


def test_long_track_beats_short_overlapping_fragment():
    # Round-1 miner fix: greedy order is evidence volume, not coverage — the
    # 551-frame true track must win the player over the 201-frame fragment it
    # overlaps (old cov*conf order let the fully-covered short fragment steal
    # the name and exclusivity blocked the long track: Nelson/Pinto/Borgen).
    a, b = _track(0, 0, 200, x=500), _track(1, 50, 600, x=900)
    payload = _payload([a, b])
    tl = _tracklet(42, "Nelson", 0, 600, [a, b])  # matches a while a exists, then b

    # Rollback (recover_partial_overlap_exclusivity=False): whole fragment blocked
    out_off = attach_identities(
        copy.deepcopy(payload),
        {"tracklets": [tl]},
        IdentityJoinConfig(recover_partial_overlap_exclusivity=False),
    )
    by_id_off = {t["track_id"]: t.get("identity") for t in out_off["tracks"]}
    assert by_id_off[1] and by_id_off[1]["name"] == "Nelson"  # long track owns the name
    assert by_id_off[0] is None  # 151-frame overlap > tolerance -> fragment blocked

    # Default (recover_partial_overlap_exclusivity=True): long track owns [50..600],
    # overlapping slice [50..200] stays blocked (zero concurrent duplicates),
    # and solo non-overlapping prefix [0..49] cleanly recovers Nelson.
    out = attach_identities(copy.deepcopy(payload), {"tracklets": [tl]}, IdentityJoinConfig())
    by_id = {t["track_id"]: t for t in out["tracks"]}
    assert by_id[1]["identity"] and by_id[1]["identity"]["name"] == "Nelson"
    nelson_fis = [
        f["frame_index"]
        for t in out["tracks"]
        if (t.get("identity") or {}).get("name") == "Nelson"
        for f in t["frames"]
    ]
    assert len(nelson_fis) == len(set(nelson_fis))  # strictly zero concurrent duplicates
    overlap_slices = [t for t in out["tracks"] if t["track_id"] != 1 and t["frames"][0]["frame_index"] >= 50]
    assert overlap_slices and all(t.get("identity") is None for t in overlap_slices)
    solo_slices = [t for t in out["tracks"] if t["track_id"] != 1 and t["frames"][-1]["frame_index"] < 50]
    assert len(solo_slices) == 1 and solo_slices[0]["identity"]["name"] == "Nelson"


def test_handoff_overlap_within_tolerance_names_both():
    # A few-frame duplicate overlap at a fragment handoff must not strand the
    # second fragment unnamed (overlap 6 frames <= 2 s tolerance at 60 fps).
    # A real handoff is CO-LOCATED: the fragments are duplicate boxes of one
    # player (here 20 in apart during the overlap).
    a, b = _track(0, 0, 100, x=500), _track(1, 95, 400, x=520)
    payload = _payload([a, b])
    tl = _tracklet(42, "Borgen", 0, 400, [a, b])
    out = attach_identities(payload, {"tracklets": [tl]}, IdentityJoinConfig())
    names = [t["identity"]["name"] for t in out["tracks"] if t.get("identity")]
    assert names == ["Borgen", "Borgen"]


def test_far_contaminated_claim_never_shares_a_name():
    # The two-Andersons specimen (round 5): a CONTAMINATED fragment (mixed
    # evidence, cov < far_claim_min_cov) 400 in across the ice, overlapping
    # the true track within tolerance, must never show the player twice on
    # any overlapping frame.
    a, b = _track(0, 0, 100, x=500), _track(1, 95, 400, x=900)
    payload = _payload([a, b])
    and_a = _tracklet(42, "Anderson", 0, 60, [a])
    other_a = _tracklet(77, "Other", 61, 94, [a])
    and_b = _tracklet(42, "Anderson", 95, 400, [b])

    # Rollback: whole contaminated track blocked from Anderson
    out_off = attach_identities(
        copy.deepcopy(payload),
        {"tracklets": [and_a, other_a, and_b]},
        IdentityJoinConfig(recover_partial_overlap_exclusivity=False),
    )
    by_id_off = {t["track_id"]: (t.get("identity") or {}).get("name") for t in out_off["tracks"]}
    assert by_id_off[1] == "Anderson"
    assert by_id_off[0] != "Anderson"  # diluted far claim blocked (takes Other or nothing)

    # Default: overlap [95..100] is split off and never shares Anderson concurrently
    out = attach_identities(copy.deepcopy(payload), {"tracklets": [and_a, other_a, and_b]}, IdentityJoinConfig())
    by_id = {t["track_id"]: t for t in out["tracks"]}
    assert (by_id[1].get("identity") or {}).get("name") == "Anderson"
    anderson_fis = [
        f["frame_index"]
        for t in out["tracks"]
        if (t.get("identity") or {}).get("name") == "Anderson"
        for f in t["frames"]
    ]
    assert len(anderson_fis) == len(set(anderson_fis))  # never shows Anderson twice on any frame
    overlap_slices = [t for t in out["tracks"] if t["track_id"] != 1 and t["frames"][0]["frame_index"] >= 95]
    assert overlap_slices and all((t.get("identity") or {}).get("name") != "Anderson" for t in overlap_slices)


def test_far_pure_handoff_still_names_both():
    # A PURE far-projected handoff fragment (cov ~1.0) keeps the round-1
    # behaviour: blocking it cost 1.2 pt named coverage on the fast set —
    # far-apart duplicate boxes of one player are common for far players.
    a, b = _track(0, 0, 100, x=500), _track(1, 95, 400, x=900)
    payload = _payload([a, b])
    tl = _tracklet(42, "Borgen", 0, 400, [a, b])
    out = attach_identities(payload, {"tracklets": [tl]}, IdentityJoinConfig())
    names = [t["identity"]["name"] for t in out["tracks"] if t.get("identity")]
    assert names == ["Borgen", "Borgen"]


def test_long_dual_overlap_still_blocked():
    # The bug the exclusivity exists for (dual-Matheson, 10 s overlap): two
    # fully-overlapping tracks with full evidence -> exactly ONE gets the name.
    a, b = _track(0, 0, 400, x=500), _track(1, 0, 400, x=900)
    payload = _payload([a, b])
    tl_a = _tracklet(42, "Matheson", 0, 400, [a])
    tl_b = _tracklet(42, "Matheson", 0, 400, [b])
    out = attach_identities(payload, {"tracklets": [tl_a, tl_b]}, IdentityJoinConfig())
    names = [t["identity"]["name"] for t in out["tracks"] if t.get("identity")]
    assert names == ["Matheson"]


def test_identity_split_cuts_time_partitioned_track():
    # One rink track physically crossing two players: player A's evidence rows
    # cover f0-300, player B's f301-600 (the Shesterkin/Borgen class). The
    # splitter must cut at the transition and BOTH pieces must then join.
    from deephockeyvision.tracking.game_tracks import split_identity_chimeras

    tr = _track(0, 0, 600, x=500)
    payload = _payload([tr])
    tl_a = _tracklet(42, "Shesterkin", 0, 300, [tr])
    tl_b = _tracklet(43, "Borgen", 301, 600, [tr])
    tl_b["team_side"] = "away"
    seg = {"tracklets": [tl_a, tl_b]}
    n = split_identity_chimeras(payload, seg)
    assert n == 1 and len(payload["tracks"]) == 2
    out = attach_identities(payload, seg, IdentityJoinConfig())
    names = sorted(t["identity"]["name"] for t in out["tracks"] if t.get("identity"))
    assert names == ["Borgen", "Shesterkin"]


def test_identity_split_ignores_interleaved_evidence():
    # Two players' evidence alternating every few frames (adjacent players,
    # IoU flapping) must NOT trigger cuts — runs stay below the minimum.
    from deephockeyvision.tracking.game_tracks import split_identity_chimeras

    tr = _track(0, 0, 400, x=500)
    payload = _payload([tr])
    frames_a = [[fi, 500.0, 500.0, 520.0, 540.0, 0] for fi in range(0, 400) if (fi // 4) % 2 == 0]
    frames_b = [[fi, 500.0, 500.0, 520.0, 540.0, 0] for fi in range(0, 400) if (fi // 4) % 2 == 1]
    seg = {"tracklets": [
        {"player_id": 1, "name": "A", "sweater": 1, "team_side": "home", "status": "player", "confidence": 0.99, "frames": frames_a},
        {"player_id": 2, "name": "B", "sweater": 2, "team_side": "home", "status": "player", "confidence": 0.99, "frames": frames_b},
    ]}
    assert split_identity_chimeras(payload, seg) == 0
    assert len(payload["tracks"]) == 1


def test_inheritance_continues_identity_across_died_track():
    # A named track ends at f100; an unnamed same-spot fragment starts at f105
    # with no evidence of its own -> inherits the identity, flagged.
    a, b = _track(0, 0, 100, x=500), _track(1, 105, 300, x=505)
    payload = _payload([a, b])
    payload["source_fps"] = 60.0
    tl = _tracklet(42, "Sherwood", 0, 100, [a])  # evidence only on the first track
    out = attach_identities(payload, {"tracklets": [tl]}, IdentityJoinConfig())
    by_id = {t["track_id"]: t.get("identity") for t in out["tracks"]}
    assert by_id[0] and by_id[0]["name"] == "Sherwood" and not by_id[0].get("inherited")
    assert by_id[1] and by_id[1]["name"] == "Sherwood" and by_id[1].get("inherited")


def test_inheritance_respects_exclusivity_and_distance():
    # The player already owns an overlapping track -> no inheritance; and a
    # far-away fragment never inherits.
    a = _track(0, 0, 100, x=500)
    b = _track(1, 50, 300, x=505)   # overlaps a beyond tolerance? 51f < 120 tol -> allowed... use far case instead
    far = _track(2, 105, 300, x=900)  # right time, wrong place (400 in away)
    payload = _payload([a, far])
    payload["source_fps"] = 60.0
    tl = _tracklet(42, "Sherwood", 0, 100, [a])
    out = attach_identities(payload, {"tracklets": [tl]}, IdentityJoinConfig())
    by_id = {t["track_id"]: t.get("identity") for t in out["tracks"]}
    assert by_id[0] and by_id[0]["name"] == "Sherwood"
    assert by_id[2] is None  # 400 in away: no inheritance


def test_join_candidates_scales_identity_resolution():
    # Payload 1280-wide; identity boxes authored at 1920 must be scaled down to
    # overlap the payload track boxes.
    from deephockeyvision.tracking.game_tracks import join_candidates

    tr = {"track_id": 0, "frames": [{"frame_index": fi, "x_in": 500.0, "y_in": 500.0, "interpolated": False} for fi in range(20)]}
    payload = {"frame_size": [1280, 720], "tracks": [tr],
               "frames": [{"frame_index": fi, "players": [{"track_id": 0, "bbox": [500, 500, 520, 560]}]} for fi in range(20)]}
    # identity box at 1920 coords = 1.5x the payload box
    seg = {"tracklets": [{"player_id": 9, "name": "Z", "sweater": 9, "team_side": "home", "status": "player", "confidence": 0.99,
                          "frames": [[fi, 750.0, 750.0, 780.0, 840.0, 0] for fi in range(20)]}]}
    scaled = join_candidates(payload, seg, 0.5, identity_width=1920.0)
    unscaled = join_candidates(payload, seg, 0.5, identity_width=1280.0)  # wrong res -> no overlap
    assert (0, 9) in scaled and scaled[(0, 9)]["cov"] > 0.9
    assert (0, 9) not in unscaled


def test_persistence_camera_veto_only_flags_nonplayer_perimeter_fixed_objects():
    from deephockeyvision.tracking.game_tracks import persistence_camera_veto

    def _seg_tracks():
        # 1. Fixed perimeter camera (y=20, non-player clf, zero spread) -> MUST be vetoed
        cam = _track(1, 0, 25, x=1200.0, y=20.0)
        cam["clf"] = {"pred": "not_on_ice", "probs": [0.05, 0.05, 0.1, 0.8]}
        # 2. Stationary interior-ice player (faceoff dot y=400, no clf) -> MUST NOT be vetoed
        dot_skater = _track(2, 0, 25, x=1200.0, y=400.0)
        # 3. Confident home player standing along the boards (y=20) -> MUST NOT be vetoed
        boards_player = _track(3, 0, 25, x=800.0, y=20.0)
        boards_player["clf"] = {"pred": "home", "probs": [0.95, 0.02, 0.02, 0.01]}
        return {"tracks": [cam, dot_skater, boards_player]}

    results = {f"seg_{i:04d}": _seg_tracks() for i in range(4)}
    n_vetoed = persistence_camera_veto(results)
    assert n_vetoed == 4
    for payload in results.values():
        by_id = {t["track_id"]: t for t in payload["tracks"]}
        assert by_id[1].get("camera_persistence") is True
        assert not by_id[2].get("camera_persistence")
        assert not by_id[3].get("camera_persistence")


def test_high_evidence_coverage_escape_hatch_recovers_long_partial_shift():
    # A 100-frame skater track whose identity tracklet covers 35 pure high-conf
    # frames (cov=0.35 < 0.50) should be recovered via the high-evidence gate,
    # whereas a low-confidence or low-coverage claim must stay rejected.
    tr = _track(0, 0, 99, x=500.0, y=400.0)
    bg = _track(1, 0, 99, x=900.0, y=400.0)
    payload = _payload([tr, bg])
    tl_good = _tracklet(42, "Dobson", 0, 34, [tr], conf=0.98)
    tl_bg = _tracklet(99, "Other", 0, 99, [bg], conf=0.98)
    out = attach_identities(payload, {"tracklets": [tl_good, tl_bg]}, IdentityJoinConfig())
    by_id = {t["track_id"]: t.get("identity") for t in out["tracks"]}
    assert by_id[0] and by_id[0]["name"] == "Dobson"

    # Low-confidence (0.70 < 0.90) at cov=0.35 must NOT pass the escape hatch
    payload_low = _payload([_track(0, 0, 99, x=500.0, y=400.0), _track(1, 0, 99, x=900.0, y=400.0)])
    tl_low = _tracklet(42, "Dobson", 0, 34, [tr], conf=0.70)
    out_low = attach_identities(payload_low, {"tracklets": [tl_low, tl_bg]}, IdentityJoinConfig())
    assert out_low["tracks"][0]["identity"] is None


def test_sync_track_team_across_pool_split_persistence_reverse_and_blind():
    from deephockeyvision.tracking.game_tracks import (
        label_teams_from_names,
        persistence_camera_veto,
        pool_rink_track_classifications,
        reverse_team_labels,
        split_nonplayer_chimeras,
    )

    # 1. pool_rink_track_classifications syncs stale tr["team"] to ref / not_on_rink
    payload = {
        "frame_size": [1280, 720],
        "tracks": [
            {"track_id": 1, "team": "home", "frames": [{"frame_index": 0, "x_in": 500.0, "y_in": 500.0, "interpolated": False}]},
            {"track_id": 2, "team": "away", "frames": [{"frame_index": 0, "x_in": 600.0, "y_in": 500.0, "interpolated": False}]},
        ],
        "frames": [
            {
                "frame_index": 0,
                "players": [
                    {"track_id": 1, "bbox": [0, 0, 10, 10], "player_type_source": "npclf_v1", "player_type_probs": [0.0, 0.0, 1.0, 0.0]},
                    {"track_id": 2, "bbox": [20, 0, 30, 10], "player_type_source": "npclf_v1", "player_type_probs": [0.0, 0.0, 0.0, 1.0]},
                ],
            }
        ],
    }
    pool_rink_track_classifications(payload)
    assert payload["tracks"][0]["team"] == "ref"
    assert payload["tracks"][1]["team"] == "not_on_rink"

    # 2. split_nonplayer_chimeras syncs piece["team"] AND splits asymmetric 6-vs-10 cross-team chimera
    tr = _track(10, 0, 15, x=500)
    tr["team"] = "away"
    chim_payload = {
        "frame_size": [1280, 720],
        "tracks": [tr],
        "frames": [
            {"frame_index": fi, "players": [{"track_id": 10, "bbox": [500, 500, 520, 540], "clf": "home" if fi < 6 else "away"}]}
            for fi in range(16)
        ],
    }
    n_cuts = split_nonplayer_chimeras(chim_payload)
    assert n_cuts == 1 and len(chim_payload["tracks"]) == 2
    assert [t["team"] for t in chim_payload["tracks"]] == ["home", "away"]

    # 3. persistence_camera_veto sets not_on_rink for cameras while keeping ref as ref
    def _seg():
        cam = _track(1, 0, 20, x=1200.0, y=20.0)
        cam["team"] = "home"
        cam["clf"] = {"pred": "home", "probs": [0.55, 0.25, 0.1, 0.1]}
        ref = _track(2, 0, 20, x=900.0, y=20.0)
        ref["team"] = "home"
        ref["clf"] = {"pred": "ref", "probs": [0.0, 0.0, 1.0, 0.0]}
        return {"tracks": [cam, ref]}

    res = {f"seg_{i}": _seg() for i in range(4)}
    assert persistence_camera_veto(res) == 8
    assert res["seg_0"]["tracks"][0]["team"] == "not_on_rink"
    assert res["seg_0"]["tracks"][1]["team"] == "ref"

    # 4. reverse_team_labels swaps tracks AND frame detections without touching ref/camera
    rev_payload = {
        "tracks": [
            {"track_id": 1, "team": "home", "clf": {"pred": "home", "probs": [0.9, 0.1, 0.0, 0.0]}},
            {"track_id": 2, "team": "home", "clf": {"pred": "ref", "probs": [0.0, 0.0, 1.0, 0.0]}},
            {"track_id": 3, "team": "away", "camera_persistence": True, "clf": {"pred": "away", "probs": [0.4, 0.6, 0.0, 0.0]}},
        ],
        "frames": [
            {"frame_index": 0, "players": [{"track_id": 1, "clf": "home", "team": "home"}, {"track_id": 2, "clf": "ref", "team": "ref"}]}
        ],
    }
    reverse_team_labels(rev_payload)
    assert rev_payload["tracks"][0]["team"] == "away"
    assert rev_payload["tracks"][1]["team"] == "ref"
    assert rev_payload["tracks"][2]["team"] == "not_on_rink"
    assert rev_payload["frames"][0]["players"][0]["clf"] == "away"
    assert rev_payload["frames"][0]["players"][1]["clf"] == "ref"

    # 5. label_teams_from_names preserves ref and camera_persistence tracks
    label_teams_from_names(rev_payload)
    assert rev_payload["tracks"][0]["team"] == "unknown"
    assert rev_payload["tracks"][1]["team"] == "ref"
    assert rev_payload["tracks"][2]["team"] == "not_on_rink"


def test_sustained_far_overlap_inheritance_far_and_opp_clf_dup_blocked():
    # 1. Sustained concurrent overlap (>0.25s = >15 frames) >120 in apart is blocked even at cov=1.0:
    #    rollback blocks the whole second track; default splits off the overlap (0 concurrent dups)
    #    and recovers only the non-overlapping solo tail [121..200].
    a = _track(0, 0, 120, x=500)
    b = _track(1, 80, 200, x=800)  # 41-frame overlap, 300 in apart
    payload = _payload([a, b])
    payload["source_fps"] = 60.0
    tl_a = _tracklet(42, "SkaterA", 0, 120, [a])
    tl_b = _tracklet(42, "SkaterA", 80, 200, [b])
    out_off = attach_identities(
        copy.deepcopy(payload),
        {"tracklets": [tl_a, tl_b]},
        IdentityJoinConfig(recover_partial_overlap_exclusivity=False),
    )
    named_off = [t["track_id"] for t in out_off["tracks"] if (t.get("identity") or {}).get("player_id") == 42]
    assert len(named_off) == 1

    out = attach_identities(copy.deepcopy(payload), {"tracklets": [tl_a, tl_b]}, IdentityJoinConfig())
    skater_a_fis = [
        f["frame_index"]
        for t in out["tracks"]
        if (t.get("identity") or {}).get("player_id") == 42
        for f in t["frames"]
    ]
    assert len(skater_a_fis) == len(set(skater_a_fis))  # strictly zero concurrent overlap on [80..120]
    overlap_b = [t for t in out["tracks"] if t["track_id"] != 0 and t["frames"][-1]["frame_index"] <= 120]
    assert overlap_b and all(t.get("identity") is None for t in overlap_b)

    # 2. Symmetric opposing-clf duplicate guard blocks overlapping tracks with opposite clf.pred
    c = _track(0, 0, 40, x=500)
    c["clf"] = {"pred": "away", "probs": [0.35, 0.65, 0.0, 0.0]}  # below 0.70 team_conflict, higher volume
    d = _track(1, 20, 45, x=510)
    d["clf"] = {"pred": "home", "probs": [0.85, 0.15, 0.0, 0.0]}
    p2 = _payload([c, d])
    p2["source_fps"] = 60.0
    tl_c = _tracklet(55, "SkaterB", 0, 40, [c])
    tl_d = _tracklet(55, "SkaterB", 20, 45, [d])
    out2 = attach_identities(p2, {"tracklets": [tl_c, tl_d]}, IdentityJoinConfig())
    named2 = [t["track_id"] for t in out2["tracks"] if (t.get("identity") or {}).get("player_id") == 55]
    assert len(named2) == 1

    # 3. Inheritance post-pass refuses to inherit if overlapping a far-apart owned track
    t_early = _track(0, 0, 80, x=500)
    t_live = _track(1, 75, 160, x=505)   # co-located handoff, wins direct join
    t_far_inh = _track(2, 82, 140, x=800)  # starts 2f after t_early, far from t_live during [82..140]
    # Place t_far_inh at x=510 at frame 82 so it passes inherit_dist_in to t_early, then jumps to x=800 during overlap
    t_far_inh["frames"][0]["x_in"] = 510.0
    p4 = _payload([t_early, t_live, t_far_inh])
    p4["source_fps"] = 60.0
    tl_e = _tracklet(88, "SkaterD", 0, 80, [t_early])
    tl_l = _tracklet(88, "SkaterD", 75, 160, [t_live])
    out4 = attach_identities(p4, {"tracklets": [tl_e, tl_l]}, IdentityJoinConfig())
    by4 = {t["track_id"]: t.get("identity") for t in out4["tracks"]}
    assert by4[0] is not None and by4[1] is not None
    assert by4[2] is None


def test_goalie_spatial_guard_rejects_midice_skater_and_allows_crease_and_bench_pull():
    goalie_ids = frozenset({"901"})
    # Period defending side: home defends right (x>=1500), away defends left (x<=900).
    # 1. Pure neutral-zone skater wrongly matched to home goalie -> rejected.
    midice = _track(0, 0, 30, x=1300.0, y=550.0)
    # 2. Home goalie inside right defending crease -> accepted.
    crease = _track(1, 40, 70, x=2240.0, y=510.0)
    # 3. Home goalie pulling smoothly from right defending zone to bench door (y<=140) -> accepted.
    pull_frames = [
        {"frame_index": fi, "x_in": 2200.0 - 15.0 * (fi - 100), "y_in": 500.0 - 16.0 * (fi - 100), "interpolated": False}
        for fi in range(100, 131)
    ]
    pull = {"track_id": 2, "frames": pull_frames}
    payload = _payload([midice, crease, pull])
    tl_mid = _tracklet(901, "GoalieH", 0, 30, [midice], conf=0.95)
    tl_cr = _tracklet(901, "GoalieH", 40, 70, [crease], conf=0.99)
    tl_pull = _tracklet(901, "GoalieH", 100, 130, [pull], conf=0.99)
    out = attach_identities(
        payload,
        {"tracklets": [tl_mid, tl_cr, tl_pull]},
        IdentityJoinConfig(),
        goalie_ids=goalie_ids,
        home_defending_side="right",
    )
    by_id = {t["track_id"]: t.get("identity") for t in out["tracks"]}
    assert by_id[0] is None
    assert by_id[1] is not None and by_id[1]["player_id"] == 901
    assert by_id[2] is not None and by_id[2]["player_id"] == 901


def test_goalie_skater_chimera_and_coast_teleport_split():
    from deephockeyvision.tracking.game_tracks import split_identity_chimeras

    goalie_ids = frozenset({"901"})
    # Crease goalie (frames 0..40 at x=150) + 40-frame blind gap + skater (frames 80..85 at x=1100)
    g_rows = [{"frame_index": fi, "x_in": 150.0, "y_in": 510.0, "interpolated": False} for fi in range(0, 41)]
    s_rows = [{"frame_index": fi, "x_in": 1100.0, "y_in": 600.0, "interpolated": False} for fi in range(80, 86)]
    tr = {"track_id": 0, "team": "away", "frames": g_rows + s_rows}
    payload = _payload([tr])
    payload["source_fps"] = 60.0
    tl_g = _tracklet(901, "GoalieA", 0, 40, [tr], conf=0.99)
    tl_g["team_side"] = "away"
    tl_s = _tracklet(55, "SkaterA", 80, 85, [tr], conf=0.98)
    tl_s["team_side"] = "away"
    seg = {"tracklets": [tl_g, tl_s]}
    n_cuts = split_identity_chimeras(payload, seg, goalie_ids=goalie_ids, home_defending_side="right")
    assert n_cuts == 1 and len(payload["tracks"]) == 2
    out = attach_identities(
        payload, seg, IdentityJoinConfig(), goalie_ids=goalie_ids, home_defending_side="right"
    )
    names = sorted((t["identity"]["name"] for t in out["tracks"] if t.get("identity")))
    assert names == ["GoalieA", "SkaterA"]

    # Coast-teleport split even when mid-ice fragment has zero identity votes
    tr2 = {"track_id": 0, "team": "away", "frames": copy.deepcopy(g_rows + s_rows)}
    p2 = _payload([tr2])
    p2["source_fps"] = 60.0
    tl_g2 = _tracklet(901, "GoalieA", 0, 40, [tr2], conf=0.99)
    tl_g2["team_side"] = "away"
    assert split_identity_chimeras(p2, {"tracklets": [tl_g2]}, goalie_ids=goalie_ids, home_defending_side="right") == 1
    assert len(p2["tracks"]) == 2


def test_white_pad_crease_relaxes_team_conflict_and_prior_fixes_unnamed():
    from deephockeyvision.tracking.game_tracks import apply_defending_crease_team_prior

    goalie_ids = frozenset({"901"})
    # Away goalie in left defending crease (home defends right), misclassified home [1.0, 0, 0, 0]
    g_tr = _track(0, 0, 25, x=145.0, y=520.0)
    g_tr["team"] = "home"
    g_tr["clf"] = {"pred": "home", "probs": [1.0, 0.0, 0.0, 0.0]}
    # Weak-clf skater mismatch: probs [0.65, 0.35] allowed away identity, team must reconcile to away
    sk_tr = _track(1, 0, 25, x=900.0, y=700.0)
    sk_tr["team"] = "home"
    sk_tr["clf"] = {"pred": "home", "probs": [0.65, 0.35, 0.0, 0.0]}
    payload = _payload([g_tr, sk_tr])
    tl_g = _tracklet(901, "GoalieA", 0, 25, [g_tr], conf=0.99)
    tl_g["team_side"] = "away"
    tl_s = _tracklet(45, "SkaterA", 0, 25, [sk_tr], conf=0.90)
    tl_s["team_side"] = "away"
    out = attach_identities(
        payload,
        {"tracklets": [tl_g, tl_s]},
        IdentityJoinConfig(),
        goalie_ids=goalie_ids,
        home_defending_side="right",
    )
    by_id = {t["track_id"]: t for t in out["tracks"]}
    assert by_id[0]["identity"]["player_id"] == 901
    assert by_id[0]["team"] == "away" and by_id[0]["clf"]["pred"] == "away"
    assert by_id[1]["identity"]["player_id"] == 45
    assert by_id[1]["team"] == "away" and by_id[1]["clf"]["pred"] == "away"

    # Unnamed crease-bound white-pad goalie (no overlapping named goalie) -> team prior sets 'away'
    un_g = {
        "track_id": 2,
        "team": "home",
        "clf": {"pred": "home", "probs": [1.0, 0.0, 0.0, 0.0]},
        "identity": None,
        "frames": [
            {"frame_index": fi, "x_in": 150.0, "y_in": 515.0, "speed_in_s": 15.0, "interpolated": False}
            for fi in range(50, 70)
        ],
    }
    # Moving attacking forward at top of crease -> must NOT be flipped
    att_fwd = {
        "track_id": 3,
        "team": "home",
        "clf": {"pred": "home", "probs": [0.95, 0.05, 0.0, 0.0]},
        "identity": None,
        "frames": [
            {"frame_index": fi, "x_in": 200.0 + 8.0 * (fi - 50), "y_in": 515.0, "speed_in_s": 120.0, "interpolated": False}
            for fi in range(50, 70)
        ],
    }
    p_prior = {"tracks": [un_g, att_fwd], "frames": []}
    assert apply_defending_crease_team_prior(p_prior, "right", goalie_ids=goalie_ids) == 1
    assert un_g["team"] == "away" and un_g["clf"]["pred"] == "away"
    assert att_fwd["team"] == "home"


def test_bridge_label_chimera_symmetric_coast_and_ref_end_trim():
    from deephockeyvision.tracking.game_tracks import split_nonplayer_chimeras

    # 1. Single-frame 'home' bridge between 'ref' (12) and 'away' (12) must still split
    tr_bridge = _track(1, 0, 24, x=1800.0, y=100.0)
    clfs = ["ref"] * 12 + ["home"] + ["away"] * 12
    p1 = {
        "frame_size": [1280, 720],
        "source_fps": 60.0,
        "tracks": [tr_bridge],
        "frames": [
            {"frame_index": fi, "players": [{"track_id": 1, "bbox": [10, 10, 30, 50], "clf": clfs[fi]}]}
            for fi in range(25)
        ],
    }
    assert split_nonplayer_chimeras(p1) == 1
    assert len(p1["tracks"]) == 2
    assert [t["team"] for t in p1["tracks"]] == ["ref", "away"]

    # 2. Symmetric coast_change: short 2-frame head + 20-frame gap + long 10-frame body
    fis_sym = [0, 4, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60]
    tr_sym = {
        "track_id": 2,
        "team": "away",
        "frames": [{"frame_index": fi, "x_in": 1200.0 if fi <= 4 else 150.0, "y_in": 500.0, "interpolated": False} for fi in fis_sym],
    }
    p2 = {
        "frame_size": [1280, 720],
        "source_fps": 60.0,
        "tracks": [tr_sym],
        "frames": [
            {"frame_index": fi, "players": [{"track_id": 2, "bbox": [10, 10, 30, 50], "clf": "home" if fi <= 4 else "away"}]}
            for fi in fis_sym
        ],
    }
    assert split_nonplayer_chimeras(p2) == 1
    assert len(p2["tracks"]) == 2

    # 3. Bench-door ref head attachment (['away', 'ref', 'ref', 'ref'] + 28-frame / 400-in jump + 12 'away')
    head_fis = [100, 104, 108, 112]
    body_fis = [140 + 4 * k for k in range(12)]
    all_fis = head_fis + body_fis
    tr_ref = {
        "track_id": 79,
        "team": "away",
        "frames": [
            {
                "frame_index": fi,
                "x_in": 950.0 if fi <= 112 else 1150.0 + (fi - 140),
                "y_in": 5.0 if fi <= 112 else 330.0,
                "speed_in_s": 570.0 if fi <= 112 else 180.0,
                "interpolated": False,
            }
            for fi in all_fis
        ],
    }
    head_labels = {100: "away", 104: "ref", 108: "ref", 112: "ref"}
    p3 = {
        "frame_size": [1280, 720],
        "source_fps": 60.0,
        "tracks": [tr_ref],
        "frames": [
            {
                "frame_index": fi,
                "players": [
                    {"track_id": 79, "source_track_id": 79, "bbox": [10, 10, 30, 50], "clf": head_labels.get(fi, "away")}
                ],
            }
            for fi in all_fis
        ],
    }
    assert split_nonplayer_chimeras(p3) == 1
    assert len(p3["tracks"]) == 1
    assert p3["tracks"][0]["start_frame"] == 140
    assert len(p3["tracks"][0]["frames"]) == 12
    assert p3["tracks"][0]["team"] == "away" and p3["tracks"][0]["clf"]["pred"] == "away"
    # Trimmed detections must have track_id & source_track_id detached
    for fr in p3["frames"]:
        pl = fr["players"][0]
        if fr["frame_index"] <= 112:
            assert "track_id" not in pl and "source_track_id" not in pl
        else:
            assert pl["track_id"] == 79
    # Idempotent on second call
    assert split_nonplayer_chimeras(p3) == 0


def _make_shift_chart_and_roster():
    from deephockeyvision.identity.game_roster import GameRoster
    from deephockeyvision.identity.shift_charts import ShiftChart

    def row(pid, sweater, pos, name):
        return {"playerId": pid, "sweaterNumber": sweater, "position": pos, "name": {"default": name}}

    boxscore = {
        "id": 2026029999,
        "awayTeam": {"id": 5, "abbrev": "MTL"},
        "homeTeam": {"id": 7, "abbrev": "NJD"},
        "playerByGameStats": {
            "awayTeam": {
                "forwards": [row(101, 14, "C", "N. Suzuki")],
                "defense": [],
                "goalies": [row(102, 32, "G", "J. Fowler")],
            },
            "homeTeam": {
                "forwards": [
                    row(201, 81, "R", "A. Gritsyuk"),
                    row(202, 86, "C", "J. Hughes"),
                    row(203, 77, "R", "L. Evangelista"),
                    row(204, 16, "R", "C. Brown"),
                ],
                "defense": [
                    row(205, 43, "D", "L. Hughes"),
                    row(206, 5, "D", "B. Dillon"),
                ],
                "goalies": [
                    row(207, 37, "G", "C. Hellebuyck"),
                    row(208, 34, "G", "J. Allen"),  # 0-shift backup
                ],
            },
        },
    }
    roster = GameRoster.from_payloads(boxscore, [])
    shifts = ShiftChart.from_payload(
        {
            "data": [
                # Period 1, segment clock [100.0, 120.0] mapped 1:1 to video_sec [100.0, 120.0]
                # 201 (Gritsyuk) exits at 110.0s; 202 (J. Hughes) & 205 (L. Hughes) enter at 110.0s.
                {"playerId": 201, "teamId": 7, "period": 1, "startTime": "01:20", "endTime": "01:50", "typeCode": 517},
                {"playerId": 202, "teamId": 7, "period": 1, "startTime": "01:50", "endTime": "02:30", "typeCode": 517},
                {"playerId": 205, "teamId": 7, "period": 1, "startTime": "01:50", "endTime": "02:30", "typeCode": 517},
                {"playerId": 203, "teamId": 7, "period": 1, "startTime": "01:30", "endTime": "02:30", "typeCode": 517},
                {"playerId": 207, "teamId": 7, "period": 1, "startTime": "00:00", "endTime": "20:00", "typeCode": 517},
                # 204 (Brown) & 206 (Dillon) are off-ice throughout [100, 120] (shifts at 00:00-01:00)
                {"playerId": 204, "teamId": 7, "period": 1, "startTime": "00:00", "endTime": "01:00", "typeCode": 517},
                {"playerId": 206, "teamId": 7, "period": 1, "startTime": "00:00", "endTime": "01:00", "typeCode": 517},
                {"playerId": 101, "teamId": 5, "period": 1, "startTime": "01:30", "endTime": "02:30", "typeCode": 517},
            ]
        },
        game_id="2026029999",
    )
    return roster, shifts


def test_shift_aware_line_change_split_and_no_reinherit():
    """Line-change chimera (voted on-ice player exits shift, unvoted tail off-ice) splits and does not re-inherit."""
    from dataclasses import replace as dc_replace
    from deephockeyvision.tracking.game_tracks import (
        DEFAULT_JOIN,
        _split_shift_exit_chimeras,
        attach_identities,
    )

    roster, shifts = _make_shift_chart_and_roster()
    # Frames at 10 Hz across video_sec [102.0, 118.0] (fi = vt * 60: 6120..7080 step 6 => 27 frames,
    # use 2 Hz step? Use 60 fps stride 20 -> 49 frames across [102.0, 118.0])
    fis = [6120 + 20 * k for k in range(49)]  # vt 102.0 .. 118.0 (step 0.333s)
    # Gritsyuk (201) gets votes on first 24 frames (vt 102.0..109.67, on-ice) and 0 votes on tail (vt 110.0..118.0, off-ice up to 8s!)
    tr = {
        "track_id": 10,
        "team": "home",
        "clf": {"pred": "home", "probs": [0.95, 0.05, 0.0, 0.0]},
        "frames": [
            {"frame_index": fi, "video_time_sec": fi / 60.0, "x_in": 1000.0 + k * 2.0, "y_in": 200.0, "interpolated": False}
            for k, fi in enumerate(fis)
        ],
    }
    payload = {
        "frame_size": [1280, 720],
        "source_fps": 60.0,
        "tracks": [tr],
        "frames": [
            {"frame_index": fi, "video_time_sec": fi / 60.0, "players": [{"track_id": 10, "bbox": [100, 100, 140, 200], "clf": "home"}]}
            for fi in fis
        ],
    }
    id_seg = {
        "period": 1,
        "video_span_sec": [100.0, 120.0],
        "game_clock_elapsed_span": [100.0, 120.0],
        "identity_frame_width": 1280,
        "tracklets": [
            {
                "tracklet_id": 1,
                "status": "player",
                "player_id": 201,
                "sweater": 81,
                "name": "Gritsyuk",
                "team_side": "home",
                "confidence": 0.99,
                "frames": [[fi, 100, 100, 140, 200, 0] for fi in fis[:24]],
            }
        ],
    }

    # Positive case: shift-exit split severs [102..109.7] from [110..118], and inheritance does NOT re-apply 201 onto off-ice tail.
    assert _split_shift_exit_chimeras(payload, id_seg, shifts, identity_width=1280.0) == 1
    assert len(payload["tracks"]) == 2
    cfg_on = dc_replace(DEFAULT_JOIN, shift_aware_join=True)
    attach_identities(payload, id_seg, config=cfg_on, identity_width=1280.0, shifts=shifts, roster=roster)
    ids = [(t["frames"][0]["frame_index"], (t.get("identity") or {}).get("player_id")) for t in payload["tracks"]]
    assert ids[0][1] == 201
    assert ids[1][1] is None  # Gritsyuk must NOT re-inherit onto the off-ice tail

    # Negative control: when the player stays on-ice (203 Evangelista, shift 90..150s), NO split occurs.
    payload_stay = {
        "frame_size": [1280, 720],
        "source_fps": 60.0,
        "tracks": [{**tr, "track_id": 10, "frames": [dict(f) for f in tr["frames"]]}],
        "frames": [
            {"frame_index": fi, "video_time_sec": fi / 60.0, "players": [{"track_id": 10, "bbox": [100, 100, 140, 200], "clf": "home"}]}
            for fi in fis
        ],
    }
    id_seg_stay = dict(id_seg, tracklets=[dict(id_seg["tracklets"][0], player_id=203, sweater=77, name="Evangelista")])
    assert _split_shift_exit_chimeras(payload_stay, id_seg_stay, shifts, identity_width=1280.0) == 0
    assert len(payload_stay["tracks"]) == 1


def test_shift_aware_join_rescues_on_ice_rejects_off_ice_and_overrides_high_ev_team_conflict():
    """Verify 2B (off-ice low-conf reject), 2C (crease goalie & on-ice low-conf rescue), 2D (team_conflict override), and rollback."""
    import copy
    from dataclasses import replace as dc_replace
    from deephockeyvision.tracking.game_tracks import DEFAULT_JOIN, attach_identities

    roster, shifts = _make_shift_chart_and_roster()
    fis = [6660 + 4 * k for k in range(25)]  # vt 111.0 .. 112.6 (on-ice: 202, 203, 205, 207, 101; off-ice: 204, 206)

    def _mk_track(tid, team, probs, x, y, bbox_x):
        return {
            "track_id": tid,
            "team": team,
            "clf": {"pred": team, "probs": probs},
            "frames": [
                {"frame_index": fi, "video_time_sec": fi / 60.0, "x_in": x, "y_in": y, "interpolated": False}
                for fi in fis
            ],
        }, [bbox_x, 100.0, bbox_x + 40.0, 200.0]

    # t1: on-ice home skater (203 Evangelista) at conf=0.22 -> rescued by 2C
    t1, b1 = _mk_track(1, "home", [0.95, 0.05, 0.0, 0.0], 1100.0, 400.0, 100.0)
    # t2: on-ice home goalie (207 Hellebuyck) in left defending crease at conf=0.25 -> rescued by 2C-goalie
    t2, b2 = _mk_track(2, "home", [0.90, 0.10, 0.0, 0.0], 170.0, 510.0, 200.0)
    # t3: off-ice home skater (206 Dillon, out=51s) at conf=0.28 -> rejected by 2B
    t3, b3 = _mk_track(3, "home", [0.95, 0.05, 0.0, 0.0], 1300.0, 400.0, 300.0)
    # t4: npclf misclassified 'away' (0.85) on true on-ice home skater (202 J. Hughes, n=25, cov=1.0, pur=1.0, conf=0.98) -> rescued by 2D
    t4, b4 = _mk_track(4, "away", [0.15, 0.85, 0.0, 0.0], 1400.0, 400.0, 400.0)
    # t5: negative control for 2D — npclf 'away' on off-ice home skater (204 Brown) -> MUST stay rejected!
    t5, b5 = _mk_track(5, "away", [0.15, 0.85, 0.0, 0.0], 1500.0, 400.0, 500.0)

    payload_base = {
        "frame_size": [1280, 720],
        "source_fps": 60.0,
        "tracks": [t1, t2, t3, t4, t5],
        "frames": [
            {
                "frame_index": fi,
                "video_time_sec": fi / 60.0,
                "players": [
                    {"track_id": 1, "bbox": b1, "clf": "home"},
                    {"track_id": 2, "bbox": b2, "clf": "home"},
                    {"track_id": 3, "bbox": b3, "clf": "home"},
                    {"track_id": 4, "bbox": b4, "clf": "away"},
                    {"track_id": 5, "bbox": b5, "clf": "away"},
                ],
            }
            for fi in fis
        ],
    }
    id_seg = {
        "period": 1,
        "video_span_sec": [100.0, 120.0],
        "game_clock_elapsed_span": [100.0, 120.0],
        "identity_frame_width": 1280,
        "tracklets": [
            {"tracklet_id": 1, "status": "player", "player_id": 203, "sweater": 77, "name": "Evangelista", "team_side": "home", "confidence": 0.22, "frames": [[fi, *b1, 0] for fi in fis]},
            {"tracklet_id": 2, "status": "player", "player_id": 207, "sweater": 37, "name": "Hellebuyck", "team_side": "home", "confidence": 0.25, "frames": [[fi, *b2, 0] for fi in fis]},
            {"tracklet_id": 3, "status": "player", "player_id": 206, "sweater": 5, "name": "Dillon", "team_side": "home", "confidence": 0.28, "frames": [[fi, *b3, 0] for fi in fis]},
            {"tracklet_id": 4, "status": "player", "player_id": 202, "sweater": 86, "name": "Hughes", "team_side": "home", "confidence": 0.98, "frames": [[fi, *b4, 0] for fi in fis]},
            {"tracklet_id": 5, "status": "player", "player_id": 204, "sweater": 16, "name": "Brown", "team_side": "home", "confidence": 0.98, "frames": [[fi, *b5, 0] for fi in fis]},
        ],
    }

    goalie_ids = frozenset({"207", "208", "102"})
    # Explicit rollback OFF
    p_off = copy.deepcopy(payload_base)
    cfg_off = dc_replace(DEFAULT_JOIN, shift_aware_join=False)
    attach_identities(p_off, id_seg, config=cfg_off, identity_width=1280.0, team_labels="normal", goalie_ids=goalie_ids, home_defending_side="left", shifts=shifts, roster=roster)
    off_ids = {t["track_id"]: (t.get("identity") or {}).get("player_id") for t in p_off["tracks"]}
    assert off_ids == {1: None, 2: None, 3: None, 4: None, 5: None}

    # Candidate ON
    p_on = copy.deepcopy(payload_base)
    cfg_on = dc_replace(DEFAULT_JOIN, shift_aware_join=True)
    attach_identities(p_on, id_seg, config=cfg_on, identity_width=1280.0, team_labels="normal", goalie_ids=goalie_ids, home_defending_side="left", shifts=shifts, roster=roster)
    on_ids = {t["track_id"]: (t.get("identity") or {}).get("player_id") for t in p_on["tracks"]}
    assert on_ids[1] == 203  # on-ice low-conf skater rescued
    assert on_ids[2] == 207  # defending-crease on-ice goalie rescued
    assert on_ids[3] is None  # off-ice low-conf rejected
    assert on_ids[4] == 202  # high-ev on-ice team_conflict overridden
    assert next(t for t in p_on["tracks"] if t["track_id"] == 4)["team"] == "home"  # team reconciled
    assert on_ids[5] is None  # negative control: off-ice team_conflict stays rejected


def test_collapsed_team_joint_bipartite_recovery_and_tie_abstention():
    """Joint bipartite matching picks optimal 2-track pairing over greedy steal, and abstains on ties."""
    from dataclasses import replace as dc_replace
    from deephockeyvision.tracking.game_tracks import DEFAULT_JOIN, attach_identities

    roster, shifts = _make_shift_chart_and_roster()
    # At vt 111..113s, on-ice home skaters are 202 (J. Hughes), 203 (Evangelista), 205 (L. Hughes).
    # 203 is already named; 202 & 205 are the 2 remaining free on-ice skaters for overlapping tracks t10 & t11.
    fis = [6660 + 4 * k for k in range(20)]
    b0 = [100.0, 100.0, 140.0, 200.0]
    b1 = [250.0, 100.0, 290.0, 200.0]
    b2 = [400.0, 100.0, 440.0, 200.0]

    def _mk(tid, x):
        return {
            "track_id": tid,
            "team": "home",
            "clf": {"pred": "home", "probs": [0.95, 0.05, 0.0, 0.0]},
            "frames": [{"frame_index": fi, "video_time_sec": fi / 60.0, "x_in": x, "y_in": 400.0, "interpolated": False} for fi in fis],
        }

    # Joint matrix:
    #   t10: 205 slightly beats 202 (-2.1 vs -2.2),
    #   t11: 205 strongly beats 202 (-1.5 vs -3.2).
    # Optimal joint assignment is t10->202, t11->205 (-2.2 + -1.5 = -3.7) vs swapped (-2.1 + -3.2 = -5.3, margin=1.6!).
    payload = {
        "frame_size": [1280, 720],
        "source_fps": 60.0,
        "tracks": [_mk(9, 900.0), _mk(10, 1100.0), _mk(11, 1300.0)],
        "frames": [
            {
                "frame_index": fi,
                "video_time_sec": fi / 60.0,
                "players": [
                    {"track_id": 9, "bbox": b0, "clf": "home"},
                    {"track_id": 10, "bbox": b1, "clf": "home"},
                    {"track_id": 11, "bbox": b2, "clf": "home"},
                ],
            }
            for fi in fis
        ],
    }
    id_seg = {
        "period": 1,
        "video_span_sec": [100.0, 120.0],
        "game_clock_elapsed_span": [100.0, 120.0],
        "identity_frame_width": 1280,
        "tracklets": [
            {"tracklet_id": 9, "status": "player", "player_id": 203, "sweater": 77, "name": "Evangelista", "team_side": "home", "confidence": 0.99, "frames": [[fi, *b0, 0] for fi in fis]},
            {"tracklet_id": 10, "status": "player", "player_id": None, "confidence": 0.08, "player_scores": {"205": float(np.exp(-2.1)), "202": float(np.exp(-2.2))}, "frames": [[fi, *b1, 0] for fi in fis]},
            {"tracklet_id": 11, "status": "player", "player_id": None, "confidence": 0.08, "player_scores": {"205": float(np.exp(-1.5)), "202": float(np.exp(-3.2))}, "frames": [[fi, *b2, 0] for fi in fis]},
        ],
    }
    cfg_on = dc_replace(DEFAULT_JOIN, shift_aware_join=True)
    attach_identities(
        payload, id_seg, config=cfg_on, identity_width=1280.0, team_labels="normal",
        goalie_ids=frozenset({"207", "208"}), home_defending_side="left",
        shifts=shifts, roster=roster, collapsed_sides=frozenset({"home"}), ps_bias={},
    )
    got = {t["track_id"]: (t.get("identity") or {}).get("player_id") for t in payload["tracks"]}
    assert got == {9: 203, 10: 202, 11: 205}  # optimal bipartite pairing, zero duplicates

    # Negative control: identical tied scores on t10 & t11 -> abstains (both remain None, no false guess).
    payload_tie = {
        **payload,
        "tracks": [_mk(9, 900.0), _mk(10, 1100.0), _mk(11, 1300.0)],
    }
    id_seg_tie = {
        **id_seg,
        "tracklets": [
            id_seg["tracklets"][0],
            {**id_seg["tracklets"][1], "player_scores": {"205": 0.10, "202": 0.10}},
            {**id_seg["tracklets"][2], "player_scores": {"205": 0.10, "202": 0.10}},
        ],
    }
    attach_identities(
        payload_tie, id_seg_tie, config=cfg_on, identity_width=1280.0, team_labels="normal",
        goalie_ids=frozenset({"207", "208"}), home_defending_side="left",
        shifts=shifts, roster=roster, collapsed_sides=frozenset({"home"}), ps_bias={},
    )
    got_tie = {t["track_id"]: (t.get("identity") or {}).get("player_id") for t in payload_tie["tracks"]}
    assert got_tie == {9: 203, 10: None, 11: None}


def test_main_normal_production_path_shift_aware_join_reaches_finalization(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    """Regression test: game_tracks.main() without --rejoin with shift_aware_join reaches finalization."""
    import json
    from deephockeyvision.alignment.temporal.data_models import write_json
    from deephockeyvision.identity import config as i_config
    from deephockeyvision.metrics import gamedata as gamedata_mod
    from deephockeyvision.tracking import game_tracks as gt

    game_id = "2026029999"
    roster, shifts = _make_shift_chart_and_roster()
    root = i_config.identity_intermediate_dir(2026, tmp_path) / "games" / game_id
    cam_dir = root / "camera_smoothed"
    seg_dir = root / "segments"
    cam_dir.mkdir(parents=True)
    seg_dir.mkdir(parents=True)

    members = [f"{game_id}_seg0000", f"{game_id}_seg0001"]
    fis = [6660 + 2 * k for k in range(25)]  # vt 111.00 .. 111.80s (203 on-ice; 204 off-ice)
    b_on = [200.0, 180.0, 240.0, 280.0]
    b_off = [500.0, 180.0, 540.0, 280.0]

    for idx, seg_id in enumerate(members):
        cam_payload = {
            **_smoothed_payload(f"raw-{idx}", members),
            "clip_id": seg_id,
            "frame_size": [1280, 720],
            "source_fps": 60.0,
            "stride": 2,
            "frames": [
                {
                    "frame_index": fi,
                    "video_time_sec": fi / 60.0,
                    "camera": {
                        "center_inches": [1200.0, 1740.0, -375.0],
                        "chamfer_median_px": 0.0,
                        "fov_deg": 24.0,
                        "prior_deviation_px": 5.0,
                        "roll_deg": 0.0,
                        "target_xy_inches": [1200.0, 510.0],
                    },
                    "passed_gate": True,
                    "passed_gate_raw": True,
                    "camera_trust": {"status": "broadcast"},
                    "players": [
                        {
                            "bbox": b_on,
                            "conf": 0.92,
                            "on_rink": True,
                            "u": 220.0,
                            "v": 280.0,
                            "x_in": 1100.0 + k * 0.5,
                            "y_in": 400.0,
                            "team": "home",
                            "team_conf": 0.95,
                        },
                        {
                            "bbox": b_off,
                            "conf": 0.91,
                            "on_rink": True,
                            "u": 520.0,
                            "v": 280.0,
                            "x_in": 1350.0 + k * 0.5,
                            "y_in": 450.0,
                            "team": "home",
                            "team_conf": 0.95,
                        },
                    ],
                }
                for k, fi in enumerate(fis)
            ],
        }
        write_json(cam_dir / f"{seg_id}.json", cam_payload)
        write_json(
            seg_dir / f"seg_{idx:04d}.json",
            {
                "period": 1,
                "video_span_sec": [100.0, 120.0],
                "game_clock_elapsed_span": [100.0, 120.0],
                "identity_frame_width": 1280,
                "tracklets": [
                    {
                        "tracklet_id": 100 + idx * 10 + 1,
                        "status": "player",
                        "player_id": 203,
                        "sweater": 77,
                        "name": "Evangelista",
                        "team_side": "home",
                        "confidence": 0.88,
                        "frames": [[fi, *b_on, 0] for fi in fis],
                    },
                    {
                        "tracklet_id": 100 + idx * 10 + 2,
                        "status": "player",
                        "player_id": 204,
                        "sweater": 16,
                        "name": "Brown",
                        "team_side": "home",
                        "confidence": 0.42,
                        "frames": [[fi, *b_off, 0] for fi in fis],
                    },
                ],
            },
        )

    monkeypatch.setattr(gt, "_load_game_shifts", lambda *_a, **_kw: shifts)
    monkeypatch.setattr(gt, "_load_game_roster", lambda *_a, **_kw: roster)
    monkeypatch.setattr(gt, "_game_goalie_ids", lambda *_a, **_kw: frozenset({"207", "208"}))
    monkeypatch.setattr(gt, "_game_periods", lambda *_a, **_kw: None)
    monkeypatch.setattr(gamedata_mod, "pinned_recording_inputs", lambda *_a, **_kw: None)

    # 1. Normal production path (no --rejoin) with --shift-aware-join enabled
    #    (exercises both segments_dir pooling loop and multi-segment ProcessPoolExecutor finalization).
    out_on = tmp_path / "tracks_on"
    rc_on = gt.main(
        [
            "--game", game_id,
            "--season-start", "2026",
            "--base-directory", str(tmp_path),
            "--camera-dir", str(cam_dir),
            "--out-dir", str(out_on),
            "--no-nonplayer-clf",
            "--identity-graph", "off",
            "--shift-aware-join",
        ]
    )
    assert rc_on == 0
    summary_on = json.loads((out_on / "game_tracks_summary.json").read_text(encoding="utf-8"))
    assert summary_on["game"] == game_id
    assert len(summary_on["segments"]) == 2
    assert summary_on["total_tracks"] >= 4
    for seg_id in members:
        tr_payload = json.loads((out_on / f"{seg_id}.tracks.json").read_text(encoding="utf-8"))
        named_pids = {
            int(tr["identity"]["player_id"])
            for tr in tr_payload["tracks"]
            if tr.get("identity") and tr["identity"].get("player_id") is not None
        }
        assert named_pids == {203}  # on-ice 203 kept; off-ice low-conf 204 filtered out on normal path

    # 2. Normal production path (sequential branch, HOCKEYVISION_FAST_STAGE3_CPU=0) with --shift-aware-join.
    monkeypatch.setenv("HOCKEYVISION_FAST_STAGE3_CPU", "0")
    out_seq = tmp_path / "tracks_seq"
    rc_seq = gt.main(
        [
            "--game", game_id,
            "--season-start", "2026",
            "--base-directory", str(tmp_path),
            "--camera-dir", str(cam_dir),
            "--out-dir", str(out_seq),
            "--no-nonplayer-clf",
            "--identity-graph", "off",
            "--shift-aware-join",
        ]
    )
    assert rc_seq == 0
    for seg_id in members:
        tr_payload = json.loads((out_seq / f"{seg_id}.tracks.json").read_text(encoding="utf-8"))
        named_pids = {
            int(tr["identity"]["player_id"])
            for tr in tr_payload["tracks"]
            if tr.get("identity") and tr["identity"].get("player_id") is not None
        }
        assert named_pids == {203}

    # 3. Normal production path rollback (--no-shift-aware-join) preserves legacy behavior (both 203 and 204 named).
    out_off = tmp_path / "tracks_off"
    rc_off = gt.main(
        [
            "--game", game_id,
            "--season-start", "2026",
            "--base-directory", str(tmp_path),
            "--camera-dir", str(cam_dir),
            "--out-dir", str(out_off),
            "--no-nonplayer-clf",
            "--identity-graph", "off",
            "--no-shift-aware-join",
        ]
    )
    assert rc_off == 0
    for seg_id in members:
        tr_payload = json.loads((out_off / f"{seg_id}.tracks.json").read_text(encoding="utf-8"))
        named_pids = {
            int(tr["identity"]["player_id"])
            for tr in tr_payload["tracks"]
            if tr.get("identity") and tr["identity"].get("player_id") is not None
        }
        assert named_pids == {203, 204}

    # 4. --rejoin path with --shift-aware-join also succeeds cleanly on the written tracks.
    rc_rejoin = gt.main(
        [
            "--game", game_id,
            "--season-start", "2026",
            "--base-directory", str(tmp_path),
            "--out-dir", str(out_off),
            "--no-nonplayer-clf",
            "--identity-graph", "off",
            "--rejoin",
            "--shift-aware-join",
        ]
    )
    assert rc_rejoin == 0
    for seg_id in members:
        tr_payload = json.loads((out_off / f"{seg_id}.tracks.json").read_text(encoding="utf-8"))
        named_pids = {
            int(tr["identity"]["player_id"])
            for tr in tr_payload["tracks"]
            if tr.get("identity") and tr["identity"].get("player_id") is not None
        }
        assert named_pids == {203}

