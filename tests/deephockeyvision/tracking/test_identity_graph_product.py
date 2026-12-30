from deephockeyvision.tracking.identity_graph_product import apply_identity_graph_product


def test_product_graph_is_noop_when_router_finds_no_ambiguity():
    baseline = {
        "frame_size": [1280, 720],
        "source_fps": 60.0,
        "frames": [],
        "tracks": [],
        "n_tracks": 0,
    }

    result, diagnostic = apply_identity_graph_product(
        baseline,
        {"tracklets": []},
        [],
        identity_width=1280,
    )

    assert result["tracks"] == []
    assert diagnostic["routed_windows"] == 0
    assert diagnostic["accepted_frames"] == 0
    assert diagnostic["version"] == "identity_graph_product_safe_v1"
    assert diagnostic["status"] == "accepted"
    assert diagnostic["invariants"]["named_observation_delta"] == 0
    assert diagnostic["invariants"]["errors"] == []


def test_product_graph_noop_preserves_detection_track_foreign_key():
    baseline = {
        "frame_size": [1280, 720],
        "source_fps": 60.0,
        "frames": [{"frame_index": 0, "players": [{"track_id": 17, "bbox": [0, 0, 10, 20]}]}],
        "tracks": [
            {
                "track_id": 17,
                "team": "home",
                "identity": None,
                "frames": [{"frame_index": 0, "x_in": 10.0, "y_in": 20.0, "interpolated": False}],
            }
        ],
        "n_tracks": 1,
    }

    result, diagnostic = apply_identity_graph_product(
        baseline,
        {"tracklets": []},
        [],
        identity_width=1280,
    )

    assert result["tracks"][0]["track_id"] == 17
    assert result["frames"][0]["players"][0] == {
        "track_id": 17,
        "source_track_id": 17,
        "bbox": [0, 0, 10, 20],
    }
    assert result["tracks"][0]["frames"][0]["source_track_id"] == 17
    assert result["track_lineage_version"] == "stable_track_ids_v1"
    assert diagnostic["track_lineage"]["linked_detections"] == 1
