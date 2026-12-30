from pathlib import Path

from deephockeyvision.rink.provenance import (
    camera_output_fingerprint,
    camera_pipeline_provenance,
    camera_smoother_provenance,
    is_valid_stamp,
    stamp,
)


def test_camera_component_fingerprints_partition(tmp_path: Path):
    """xy changes flip ONLY the xy component; solve/players stay stable —
    the property the enrich-instead-of-resolve path rests on."""
    from deephockeyvision.rink.provenance import camera_component_fingerprints

    seg = tmp_path / "seg.pt"
    seg.write_bytes(b"seg")
    yolo = tmp_path / "yolo.pt"
    yolo.write_bytes(b"yolo")
    team = tmp_path / "team.tflite"
    team.write_bytes(b"team")
    xy = tmp_path / "xy.pt"
    xy.write_bytes(b"xy")
    common = dict(
        feature_seg_checkpoint=seg,
        stride=1,
        bundle_frames=16,
        window_mode="window_file",
        max_frames=None,
        yolo_model=yolo,
        team_classify=True,
        team_model=team,
        arena_centers_enabled=True,
    )
    without = camera_component_fingerprints(xy_model=None, **common)
    with_xy = camera_component_fingerprints(xy_model=xy, **common)
    for comps in (without, with_xy):
        assert set(comps) == {"solve", "players", "xy"}
        assert all(is_valid_stamp(c) for c in comps.values())
    assert without["solve"]["fingerprint"] == with_xy["solve"]["fingerprint"]
    assert without["players"]["fingerprint"] == with_xy["players"]["fingerprint"]
    assert without["xy"]["fingerprint"] != with_xy["xy"]["fingerprint"]


def test_stamp_is_order_stable_and_self_verifying():
    first = stamp({"contract": "x", "settings": {"b": 2, "a": 1}})
    second = stamp({"settings": {"a": 1, "b": 2}, "contract": "x"})

    assert first["fingerprint"] == second["fingerprint"]
    assert is_valid_stamp(first)
    first["settings"]["a"] = 9
    assert not is_valid_stamp(first)


def test_camera_pipeline_fingerprint_tracks_checkpoint_content(tmp_path: Path):
    model = tmp_path / "camera.pt"
    model.write_bytes(b"one")
    kwargs = {
        "feature_seg_checkpoint": model,
        "stride": 1,
        "bundle_frames": 16,
        "window_mode": "window_file",
        "max_frames": None,
        "yolo_model": "named-model.pt",
        "team_classify": False,
        "team_model": None,
        "xy_model": None,
        "arena_centers_enabled": True,
    }
    first = camera_pipeline_provenance(**kwargs)
    model.write_bytes(b"two")
    second = camera_pipeline_provenance(**kwargs)

    assert first["fingerprint"] != second["fingerprint"]
    assert first["feature_seg"]["path"] == str(model)


def test_camera_provenance_tracks_evidence_topology_and_components(tmp_path: Path):
    from deephockeyvision.rink.provenance import camera_component_fingerprints

    model = tmp_path / "camera.pt"
    model.write_bytes(b"seg")
    common = dict(
        feature_seg_checkpoint=model,
        stride=4,
        bundle_frames=16,
        window_mode="live_play",
        max_frames=None,
        yolo_model="yolo.pt",
        team_classify=False,
        team_model=None,
        xy_model=None,
        arena_centers_enabled=True,
        chunk_frames=8,
        evidence_contract="rink_camera_evidence_v1",
    )
    local = camera_pipeline_provenance(
        **common, evidence_topology="local", evidence_config_fingerprint="local-fp"
    )
    shared = camera_pipeline_provenance(
        **common, evidence_topology="shared_process", evidence_config_fingerprint="shared-fp"
    )
    assert local["fingerprint"] != shared["fingerprint"]
    assert shared["contract"] == "rink_batch_camera_v2"
    assert shared["settings"]["evidence"]["topology"] == "shared_process"

    local_parts = camera_component_fingerprints(
        **common, evidence_topology="local", evidence_config_fingerprint="local-fp"
    )
    shared_parts = camera_component_fingerprints(
        **common, evidence_topology="shared_process", evidence_config_fingerprint="shared-fp"
    )
    assert local_parts["solve"]["fingerprint"] != shared_parts["solve"]["fingerprint"]
    assert local_parts["players"]["fingerprint"] != shared_parts["players"]["fingerprint"]
    assert local_parts["xy"]["fingerprint"] == shared_parts["xy"]["fingerprint"]


def test_camera_output_fingerprint_prefers_valid_smoother():
    raw = stamp({"contract": "raw"})
    smoother = camera_smoother_provenance(
        source_camera_fingerprint=raw["fingerprint"],
        config={"q": 1.0},
        game_lock=True,
        game_lock_members=["b", "a"],
    )
    payload = {
        "camera_provenance": raw,
        "camera_smooth": {"provenance": smoother},
    }

    assert camera_output_fingerprint(payload) == smoother["fingerprint"]
    payload["camera_smooth"]["provenance"]["game_lock"] = False
    assert camera_output_fingerprint(payload) == raw["fingerprint"]
