"""The viewer reads an output bundle as data only (a tiny synthetic bundle)."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from deephockeyvision.bundle import coords, schema
from deephockeyvision.visualization.bundle_source import BundleTracks, resolve_run


def _table(columns: dict, rows: list[dict]) -> pa.Table:
    fields = [pa.field(name, pa.string() if kind == "string" else getattr(pa, kind)())
              for name, kind in columns.items()]
    return pa.table({f.name: pa.array([r.get(f.name) for r in rows], f.type) for f in fields})


def _bundle(root):
    run = root / "2026020001" / "runs" / "r1"
    run.mkdir(parents=True)
    h_in = np.array([[0.5, 0.0, 10.0], [0.0, 0.5, 20.0], [0.0, 0.0, 1.0]])  # rink inches -> pixels
    h_ft = coords.image_from_rink_feet(h_in)
    time = {"period": 1, "game_time_sec": 1.0, "period_clock_remaining_sec": 1199.0}
    cam = [{"segment": 0, "frame_index": fi, "video_time_sec": fi / 60, **time, "valid": True,
            "valid_before_smoothing": True, "interpolated": False, "smoothed": True, "fov_deg": 20.0,
            "roll_deg": 0.0, "camera_x_ft": 0.0, "camera_y_ft": -80.0, "camera_z_ft": 40.0,
            "target_x_ft": 0.0, "target_y_ft": 0.0,
            **{f"h{i}{j}": float(h_ft[i, j]) for i in range(3) for j in range(3)}} for fi in (100, 104)]
    players = [{"segment": 0, "frame_index": fi, "video_time_sec": fi / 60, **time, "track_uid": 7,
                "team_side": "home", "player_id": 8470000, "x_ft": 10.0, "y_ft": -5.0, "vx_ft_s": 1.0,
                "vy_ft_s": 0.0, "speed_ft_s": 1.0, "position_sd_ft": 0.5, "interpolated": fi == 104,
                "ambiguous": False, "at_frame_edge": False,
                **({} if fi == 104 else {"bbox_x0": 100.0, "bbox_y0": 50.0, "bbox_x1": 120.0, "bbox_y1": 110.0})}
               for fi in (100, 104)]
    tracks = [{"track_uid": 7, "segment": 0, "track_id": 7, "start_frame": 100, "end_frame": 104,
               "role": "player", "team_side": "home", "player_id": 8470000, "name": "Example",
               "sweater": 14, "is_goalie": False, "identity_confidence": 0.9}]
    puck = [{"segment": 0, "frame_index": 100, "video_time_sec": 100 / 60, **time, "state": "tracked",
             "x_ft": 0.0, "y_ft": 0.0, "position_sd_ft": 0.5, "detector_score": 0.7},
            {"segment": 0, "frame_index": 104, "video_time_sec": 104 / 60, **time, "state": "inferred",
             "x_ft": 1.0, "y_ft": 1.0, "inferred_prob": 0.9, "inferred_source": "occupancy"}]
    for name, rows in (("camera", cam), ("players", players), ("tracks", tracks), ("puck", puck)):
        pq.write_table(_table(schema.COLUMNS[name], rows), run / f"{name}.parquet")
    (run / "manifest.json").write_text(json.dumps({
        "game_id": "2026020001", "run_id": "r1",
        "input": {"fps": 60.0, "processing_frame_size": [1280, 720], "frame_stride": 4},
        "components": {"puck": {"inferred": {"recommended_min_prob": 0.8}}}}), encoding="utf-8")
    (run / "segments.json").write_text(json.dumps([{"segment": 0, "period": 1, "frame_stride": 4,
                                                     "video_span_sec": [1.6, 1.8]}]), encoding="utf-8")
    (run / "roster.json").write_text(json.dumps({"players": [{"player_id": 8470000, "position": "C"}]}),
                                     encoding="utf-8")
    return run, h_in


def test_a_bundle_becomes_the_viewer_segment_contract(tmp_path):
    run, h_in = _bundle(tmp_path)
    assert resolve_run(tmp_path / "2026020001") == run and resolve_run(tmp_path) == run
    source = BundleTracks(tmp_path / "2026020001", cache_dir=tmp_path / "cache")
    data = source.segment_data(0)
    assert data["frame_indices"] == [100, 104] and data["frame_size"] == [1280, 720]
    assert np.allclose(np.reshape(data["camera_by_frame"]["100"]["h"], (3, 3)), h_in)
    (track,) = data["tracks"]
    assert track["identity"]["name"] == "Example" and track["identity"]["position"] == "C"
    assert track["frames"][0][:3] == [100, float(coords.x_in(10.0)), float(coords.y_in(-5.0))]
    assert track["frames"][1][5] == 1                        # interpolated
    assert list(data["by_frame"]) == ["100"]                 # no box on the interpolated frame
    assert data["by_frame"]["100"][0]["b"] == [100.0, 50.0, 120.0, 110.0]
    puck = data["puck_track"]["by_frame"]["100"]
    assert (puck["x"], puck["y"]) == (1200.0, 510.0) and (puck["u"], puck["v"]) == (610.0, 275.0)
    assert abs(data["prior_inferred"]["by_frame"]["104"]["prob"] - 0.9) < 1e-6
    assert data["prior_inferred"]["n_silent_frames"] == 1


def test_inferred_points_below_the_cut_are_left_out(tmp_path):
    _bundle(tmp_path)
    source = BundleTracks(tmp_path, cache_dir=tmp_path / "cache", inferred_min_prob=0.95)
    assert source.segment_data(0)["prior_inferred"] is None


def test_schema_v05_tables_populate_overlays_ownership_height_and_overview(tmp_path):
    run, _ = _bundle(tmp_path)
    # Upgrade puck.parquet with z_ft height
    time = {"period": 1, "game_time_sec": 1.0, "period_clock_remaining_sec": 1199.0}
    puck = [
        {"segment": 0, "frame_index": 100, "video_time_sec": 100 / 60, **time, "state": "tracked",
         "x_ft": 0.0, "y_ft": 0.0, "z_ft": 3.25, "position_sd_ft": 0.5, "detector_score": 0.7},
        {"segment": 0, "frame_index": 104, "video_time_sec": 104 / 60, **time, "state": "inferred",
         "x_ft": 1.0, "y_ft": 1.0, "inferred_prob": 0.9, "inferred_source": "entity_puck"},
    ]
    pq.write_table(_table(schema.COLUMNS["puck"], puck), run / "puck.parquet")

    ownership = [
        {"segment": 0, "frame_index": 101, "video_time_sec": 101 / 60, **time,
         "non_broadcast": False, "control_head": True,
         "owner_entity_id": "8470000", "owner_player_id": 8470000, "owner_prob": 0.91,
         "control_entity_id": "8470000", "control_player_id": 8470000, "control_prob": 0.85,
         "turnover_prob": 0.04},
        {"segment": 0, "frame_index": 104, "video_time_sec": 104 / 60, **time,
         "non_broadcast": True, "control_head": True,
         "owner_entity_id": "8470000", "owner_player_id": 8470000, "owner_prob": 0.99},
    ]
    pq.write_table(_table(schema.COLUMNS["ownership"], ownership), run / "ownership.parquet")

    passes = [
        {"pass_id": "p1", "segment": 0, "period": 1, "game_time_sec": 1.0,
         "video_time_sec": 100 / 60, "receive_video_sec": 104 / 60,
         "team_side": "home", "strength": "5v5",
         "passer_entity_id": "8470000", "passer_id": 8470000,
         "receiver_entity_id": "8470001", "receiver_id": 8470001,
         "origin_x_ft": 10.0, "origin_y_ft": -12.0, "dest_x_ft": 40.0, "dest_y_ft": 14.0,
         "origin_zone": "NZ", "dest_zone": "OZ", "dist_ft": 39.7,
         "flight_s": 0.7, "speed_mph": 38.5, "crosses_royal_road": True, "to_slot": True,
         "confidence": 0.88, "decoder": "v2"},
    ]
    pq.write_table(_table(schema.COLUMNS["passes"], passes), run / "passes.parquet")

    shots = [
        {"event_id": 501, "segment": 0, "period": 1, "game_time_sec": 1.5,
         "video_time_sec": 104 / 60, "covered": True, "team_side": "home",
         "shooter_id": 8470001, "type": "goal", "shot_sub_type": "wrist", "is_goal": True,
         "x_ft": 68.0, "y_ft": 4.0, "has_pre_shot_pass": True, "passer_id": 8470000,
         "pass_origin_x_ft": 40.0, "pass_origin_y_ft": -10.0, "is_one_timer": True},
        # Uncovered shot (segment=None) must be skipped cleanly without error
        {"event_id": 502, "segment": None, "period": 1, "game_time_sec": 20.0,
         "video_time_sec": None, "covered": False, "team_side": "away",
         "shooter_id": 8470002, "type": "shot", "is_goal": False},
    ]
    pq.write_table(_table(schema.COLUMNS["shots"], shots), run / "shots.parquet")

    events = [
        {"event_id": "zone_entry:1", "event_type": "zone_entry", "segment": 0,
         "video_time_sec": 100 / 60, "period": 1, "game_time_sec": 1.0,
         "period_clock_remaining_sec": 1199.0, "team_side": "home",
         "player_id": 8470000, "kind": "carry", "rink_area": "+x", "strength": "5v5",
         "x_ft": 25.0, "y_ft": 10.0, "actor_entity_id": "8470000", "crossing_source": "puck_retracked"},
        {"event_id": "turnover:1", "event_type": "turnover", "segment": 0,
         "video_time_sec": 104 / 60, "period": 1, "game_time_sec": 1.1,
         "period_clock_remaining_sec": 1198.9, "team_side": "away",
         "player_id": 8470002, "other_player_id": 8470000, "kind": "steal",
         "rink_area": "+x", "strength": "5v5", "x_ft": 30.0, "y_ft": -5.0},
    ]
    pq.write_table(_table(schema.COLUMNS["events"], events), run / "events.parquet")

    (run / "roster.json").write_text(json.dumps({
        "teams": {"home": {"abbrev": "MTL"}, "away": {"abbrev": "TOR"}},
        "periods": [{"period": 1, "start_game_time_sec": 0.0, "length_sec": 1200.0,
                     "home_attacks": "+x", "away_attacks": "-x"}],
        "players": [
            {"player_id": 8470000, "name": "Example One", "sweater": 14, "position": "C", "team_side": "home"},
            {"player_id": 8470001, "name": "Example Two", "sweater": 13, "position": "RW", "team_side": "home"},
            {"player_id": 8470002, "name": "Away Skater", "sweater": 34, "position": "C", "team_side": "away"},
        ],
    }), encoding="utf-8")
    (run / "metrics.json").write_text(json.dumps({
        "products": ["zone_time", "possession"],
        "zone_time": {"team_view": {"home": {"oz_sec": 420.0, "nz_sec": 300.0, "dz_sec": 360.0},
                                    "away": {"oz_sec": 360.0, "nz_sec": 300.0, "dz_sec": 420.0}}},
    }), encoding="utf-8")
    (run / "manifest.json").write_text(json.dumps({
        "schema_version": "0.5.0", "game_id": "2026020001", "run_id": "r1",
        "input": {"fps": 60.0, "processing_frame_size": [1280, 720], "frame_stride": 4},
        "components": {"puck": {"inferred": {"recommended_min_prob": 0.8}}},
        "coverage": {"shots": 2, "shots_covered": 1, "passes": 1},
    }), encoding="utf-8")

    source = BundleTracks(tmp_path / "2026020001", cache_dir=tmp_path / "cache")
    data = source.segment_data(0)
    assert data["puck_track"]["by_frame"]["100"]["z_ft"] == 3.25
    assert data["clock_by_frame"]["100"]["period"] == 1
    assert data["clock_by_frame"]["100"]["clock"] == "19:59"
    # Frame 101 snaps to frame 100; non_broadcast frame 104 is filtered out
    own = data["ownership_by_frame"]
    assert own["100"]["owner_player_id"] == "8470000"
    assert own["100"]["owner_name"] == "#14 Example One"
    assert own["100"]["owner_team"] == "home"
    assert "104" not in own
    # Segment overlay events include pass, goal, zone_entry, turnover
    kinds = {e["kind"] for e in data["bundle_events"]}
    assert kinds == {"pass", "goal", "zone_entry", "turnover"}
    pass_ev = next(e for e in data["bundle_events"] if e["kind"] == "pass")
    assert "royal road" in pass_ev["tags"] and "to slot" in pass_ev["tags"]
    assert pass_ev["x0"] == float(coords.x_in(10.0))

    overview = source.bundle_overview()
    assert overview["schema_version"] == "0.5.0"
    assert overview["has_video"] is False
    assert overview["teams"]["home"]["abbrev"] == "MTL"
    assert overview["counts"] == {"pass": 1, "goal": 1, "zone_entry": 1, "turnover": 1}
    assert any(ev["category"] == "goal" and "Example Two" in ev["title"] for ev in overview["events"])


def test_schema_v03_bundle_without_optional_tables_still_loads_overview(tmp_path):
    run, _ = _bundle(tmp_path)
    # Strip z_ft from puck.parquet to simulate a 0.3.0 bundle
    puck_v03 = pq.read_table(run / "puck.parquet").drop(["z_ft"])
    pq.write_table(puck_v03, run / "puck.parquet")

    source = BundleTracks(run, cache_dir=tmp_path / "cache")
    data = source.segment_data(0)
    assert "z_ft" not in data["puck_track"]["by_frame"]["100"]
    assert data["ownership_by_frame"] == {}
    assert data["bundle_events"] == []
    overview = source.bundle_overview()
    assert overview["events"] == []
    assert overview["has_video"] is False


def test_viewer_exposes_bundle_explorer_route_and_ui_hooks(tmp_path):
    from deephockeyvision.visualization.game_track_viewer import _PAGE

    for marker in (
        "/bundle-overview",
        'id="bundle_header"',
        'id="event_panel"',
        'id="puck_owner_view"',
        'id="events_overlay_view"',
        'id="puck_height_view"',
        "function drawBundleOverlays(",
        "function inspectTrack(",
        "function jumpToEvent(",
    ):
        assert marker in _PAGE
