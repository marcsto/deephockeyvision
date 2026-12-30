from deephockeyvision.tracking.camera_validity import CameraValidity
from deephockeyvision.tracking.camera_validity import filter_nonbroadcast_track_frames


def test_nonbroadcast_verdict_survives_grid_change_and_boundary_tie():
    validity = CameraValidity({"stride": 4, "source_fps": 60, "frames": [
        {"frame_index": i, "video_time_sec": i / 60,
         "camera_trust": "non_broadcast" if i == 4 else "broadcast"}
        for i in (0, 4, 8)]})
    for i in (2, 3, 4, 5, 6):
        assert validity.blocked_at_frame(i)
        assert validity.blocked_at_time(i / 60)
    for i in (0, 1, 7, 8, 40):
        assert not validity.blocked_at_frame(i)
        assert not validity.blocked_at_time(i / 60)


def test_old_payload_does_not_turn_raw_gate_failures_into_nonbroadcast():
    validity = CameraValidity({"frames": [{"frame_index": 4, "video_time_sec": 0.1,
                                           "passed_gate": False}]})
    assert not validity.blocked_at_frame(4)
    assert not validity.blocked_at_time(0.1)


def test_smoothed_or_recovered_player_rows_cannot_restore_rejected_frames():
    payload = {"stride": 4, "source_fps": 60, "frames": [
        {"frame_index": i, "video_time_sec": i / 60,
         "camera_trust": "non_broadcast" if i == 4 else "broadcast"} for i in (0, 4, 8)],
        "tracks": [{"track_id": 1, "frames": [{"frame_index": i} for i in (0, 4, 8)]}]}
    assert filter_nonbroadcast_track_frames(payload) == 1
    assert [f["frame_index"] for f in payload["tracks"][0]["frames"]] == [0, 8]


def test_prune_nonbroadcast_frame_players_drops_cutaway_boxes_even_without_tracks(monkeypatch):
    def _sample():
        return {
            "stride": 4,
            "source_fps": 60,
            "frames": [
                {
                    "frame_index": 0,
                    "video_time_sec": 0.0,
                    "camera_trust": "broadcast",
                    "passed_gate": True,
                    "camera": {"fov_deg": 18.0},
                    "players": [{"track_id": 1, "on_rink": True, "x_in": 1000.0, "y_in": 500.0}],
                },
                {
                    "frame_index": 4,
                    "video_time_sec": 4 / 60,
                    "camera_trust": "non_broadcast",
                    "passed_gate": None,
                    "camera": {"fov_deg": 18.0},
                    "players": [
                        {"track_id": None, "on_rink": True, "x_in": 1200.0, "y_in": 400.0},
                        {"track_id": None, "on_rink": True, "x_in": 1300.0, "y_in": 450.0},
                    ],
                },
            ],
            "tracks": [{"track_id": 1, "frames": [{"frame_index": 0}]}],
        }

    # Explicit opt-out keeps legacy cutaway players untouched
    p_off = _sample()
    assert filter_nonbroadcast_track_frames(p_off, prune_nonbroadcast_players=False) == 0
    assert len(p_off["frames"][1]["players"]) == 2
    assert p_off["frames"][1]["passed_gate"] is None

    # Production default (no env override) drops all cutaway players even when removed == 0
    monkeypatch.delenv("HOCKEYVISION_PRUNE_NONBROADCAST_FRAME_PLAYERS", raising=False)
    p_on = _sample()
    assert filter_nonbroadcast_track_frames(p_on) == 0
    assert p_on["frames"][0]["players"] == p_off["frames"][0]["players"]
    assert p_on["frames"][0]["passed_gate"] is True
    assert p_on["frames"][1]["players"] == []
    assert p_on["frames"][1]["passed_gate"] is False
    assert p_on["frames"][1]["camera_trust"] == "non_broadcast"
    assert p_on["frames"][1]["camera"] == {"fov_deg": 18.0}
    assert p_on["camera_blocked_frame_players"] == 2

    # Env var = 0 rolls back cleanly
    monkeypatch.setenv("HOCKEYVISION_PRUNE_NONBROADCAST_FRAME_PLAYERS", "0")
    p_rb = _sample()
    filter_nonbroadcast_track_frames(p_rb)
    assert len(p_rb["frames"][1]["players"]) == 2
