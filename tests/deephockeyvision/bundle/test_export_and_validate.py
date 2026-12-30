"""The bundle exporter's tables and the data-only validator."""

import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

from deephockeyvision.alignment.temporal import config as t_config  # noqa: E402
from deephockeyvision.bundle import export, schema  # noqa: E402
from deephockeyvision.bundle.validate import validate  # noqa: E402


@pytest.mark.parametrize("separator", ["/", "\\"])
def test_fleet_checkpoint_requires_recorded_digest_and_registered_path(separator):
    from deephockeyvision import model_registry

    rel = "puck/puck_net_v012.pt"
    released = model_registry.by_file(rel)
    sha = released.files[rel]
    path = ("/fleet/" + "a" * 40 + "/models/" + rel).replace("/", separator)
    assert export._model_entry(path, sha) == dict(
        name=released.name, version=released.version, file=rel, sha256=sha)
    assert export._model_entry(path, "0" * 64)["name"] is None
    assert export._model_entry(path)["name"] is None
    assert export._model_entry(path.replace("a" * 40, "training"), sha)["name"] is None
    assert export._model_entry(path.replace("puck" + separator, "other" + separator), sha)["name"] is None


class _FakeClock:
    """Video second v -> game second 100 + v in period 1 (none after 50 s)."""

    def __init__(self):
        from deephockeyvision.metrics.zones import GamePeriods, PeriodInfo

        self.game = GamePeriods("g", 2, "HOM", "AWY")
        self.game.periods[1] = PeriodInfo(1, "REG", 1200.0, 0.0, "left")

    def lookup(self, t):
        return None if t > 50 else (100.0 + t, 1)


def _segment_docs():
    camera = {"center_inches": [1199.3, 1930.1, -466.6], "target_xy_inches": [1200.0, 510.0],
              "roll_deg": 0.0, "fov_deg": 32.0}
    tracks = {
        "frame_size": [1280, 720], "stride": 4,
        "frames": [
            {"frame_index": 0, "video_time_sec": 10.0, "camera": camera, "passed_gate": True,
             "passed_gate_raw": True},
            {"frame_index": 4, "video_time_sec": 60.0, "camera": None, "passed_gate": False},
        ],
        "tracks": [
            {"track_id": 3, "start_frame": 0, "end_frame": 4, "team": "home",
             "clf": {"pred": "home"},
             "identity": {"player_id": 8470000, "name": "A Player", "sweater": 9, "team_side": "home",
                          "is_goalie": False, "assign_confidence": 0.9, "join_coverage": 0.8,
                          "join_purity": 0.95},
             "frames": [
                 {"frame_index": 0, "video_time_sec": 10.0, "x_in": 1200 + 12 * 30, "y_in": 510 - 12 * 5,
                  "vx_in_s": 120, "vy_in_s": 0, "speed_in_s": 120, "pos_std_in": 6,
                  "interpolated": False, "ambiguous": False, "border": False},
                 {"frame_index": 4, "video_time_sec": 60.0, "x_in": 1200, "y_in": 510,
                  "interpolated": True, "ambiguous": False, "border": True},
             ]},
            {"track_id": 4, "start_frame": 0, "end_frame": 0, "clf": {"pred": "ref"}, "identity": None,
             "frames": [{"frame_index": 0, "video_time_sec": 10.0, "x_in": 1200, "y_in": 100}]},
        ],
    }
    puck = {"frames": [
        {"fi": 0, "t": 10.0, "x": 1200, "y": 510, "vx": 12, "vy": 24, "sigma": 6, "state": "tracked", "score": 0.7},
        {"fi": 2, "t": 10.03, "x": 1210, "y": 510, "sigma": 12, "state": "coasted", "score": 0.2},
    ]}
    occupancy = {"n_lattice_frames": 3, "frames": [
        {"fi": 1, "t": 10.017, "x": 1205, "y": 510, "prob": 0.85, "source": "occupancy"}]}
    return tracks, puck, occupancy


def _rows():
    return {name: {col: [] for col in cols} for name, cols in schema.COLUMNS.items()}


def test_segment_tables_convert_and_keep_nulls():
    fake = _FakeClock()
    rows = _rows()
    cov = export._segment_tables(7, *_segment_docs(), export._Clock(fake, fake.game), rows)
    assert cov["camera_valid_frames"] == 1 and cov["player_rows"] == 3
    assert (cov["puck_tracked_frames"], cov["puck_coasted_frames"], cov["puck_inferred_frames"]) == (1, 1, 1)
    pl = rows["players"]
    assert pl["x_ft"][0] == 30 and pl["y_ft"][0] == 5 and pl["vx_ft_s"][0] == 10
    assert pl["track_uid"][0] == 7_000_003 and pl["player_id"][0] == 8470000
    assert pl["game_time_sec"][0] == 110 and pl["period"][0] == 1
    assert pl["period_clock_remaining_sec"][0] == 1090
    assert pl["game_time_sec"][1] is None and pl["period"][1] is None       # clock unreadable: null, not zero
    assert pl["vx_ft_s"][1] is None                                          # no velocity stored: null
    tr = rows["tracks"]
    assert tr["role"] == ["player", "official"] and tr["team_side"] == ["home", None]
    assert tr["is_goalie"] == [False, None]
    pk = rows["puck"]
    assert pk["state"] == ["tracked", "coasted", "inferred"]
    assert pk["detector_score"] == [0.7, None, None]
    assert pk["inferred_prob"] == [None, None, 0.85]
    cam = rows["camera"]
    assert cam["valid"] == [True, False] and cam["h00"][1] is None and cam["camera_z_ft"][0] > 0


def _write_bundle(tmp_path: Path) -> Path:
    fake = _FakeClock()
    rows = _rows()
    export._segment_tables(0, *_segment_docs(), export._Clock(fake, fake.game), rows)
    run = tmp_path / "run"
    run.mkdir()
    files = {}
    for name, cols in schema.COLUMNS.items():
        table = export._table({c: (rows[name][c], k) for c, k in cols.items()})
        export._write_parquet(table, run / f"{name}.parquet")
        files[f"{name}.parquet"] = table.num_rows
    export._write_parquet(export._table({c: ([], k) for c, k in schema.CLOCK_COLUMNS.items()}),
                          run / "clock.parquet")
    files["clock.parquet"] = 0
    export._write_json({"players": []}, run / "roster.json")
    export._write_json([], run / "segments.json")
    export._write_json({}, run / "metrics.json")
    files["roster.json"] = files["segments.json"] = files["metrics.json"] = 0
    manifest = {"schema_version": schema.SCHEMA_VERSION, "exporter": {"source_sha256": "a" * 64},
                "stages": export._stage_records(tmp_path, []), "files": {
        name: {"rows": n, "sha256": export._sha256(run / name)} for name, n in files.items()}}
    export._write_json(manifest, run / "manifest.json")
    return run


def test_a_well_formed_bundle_passes(tmp_path):
    assert validate(_write_bundle(tmp_path)) == []


def test_validator_catches_tampering(tmp_path):
    run = _write_bundle(tmp_path)
    (run / "segments.json").write_text("[]\n\n", encoding="utf-8")         # bytes changed
    (run / "notes.txt").write_text("x", encoding="utf-8")                   # extra file
    problems = validate(run)
    assert any("segments.json: sha256" in p for p in problems)
    assert any("unexpected file notes.txt" in p for p in problems)


def test_validator_catches_local_paths_and_missing_files(tmp_path):
    run = _write_bundle(tmp_path)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    manifest["model"] = "/home/someone/models/best.pt"
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (run / "camera.parquet").unlink()
    problems = validate(run)
    assert any("local path" in p for p in problems)
    assert any("missing file camera.parquet" in p for p in problems)


def test_validator_catches_bad_values(tmp_path):
    import pyarrow.parquet as pq

    run = _write_bundle(tmp_path)
    table = pq.read_table(run / "puck.parquet").to_pydict()
    table["state"][0] = "guessed"
    table["x_ft"][1] = 400.0
    cols = schema.COLUMNS["puck"]
    export._write_parquet(export._table({c: (table[c], k) for c, k in cols.items()}), run / "puck.parquet")
    problems = validate(run)
    assert any("unknown states" in p for p in problems)
    assert any("far outside the rink" in p for p in problems)
    assert any("puck.parquet: sha256" in p for p in problems)


def test_exporter_drops_out_of_rink_player_rows_and_warns(tmp_path):
    import pyarrow.parquet as pq

    tracks_doc = {
        "frame_size": [1920, 1080],
        "stride": 4,
        "frames": [
            {"frame_index": 0, "video_time_sec": 10.0, "passed_gate": True, "passed_gate_raw": True,
             "camera_trust": "broadcast", "camera": None, "players": []},
            {"frame_index": 4, "video_time_sec": 10.1, "passed_gate": False, "passed_gate_raw": False,
             "camera_trust": "broadcast", "camera": None, "players": []},
            {"frame_index": 8, "video_time_sec": 10.2, "passed_gate": True, "passed_gate_raw": True,
             "camera_trust": "broadcast", "camera": None, "players": []},
        ],
        "tracks": [{
            "track_id": 7, "start_frame": 0, "end_frame": 8,
            "clf": {"pred": "home"}, "identity": {"player_id": 8478402, "name": "Test Skater", "team_side": "home"},
            "frames": [
                {"frame_index": 0, "video_time_sec": 10.0, "x_in": 1200.0, "y_in": 510.0, "interpolated": False},
                {"frame_index": 4, "video_time_sec": 10.1, "x_in": -600.0, "y_in": 1600.0, "interpolated": True},
                {"frame_index": 8, "video_time_sec": 10.2, "x_in": 1224.0, "y_in": 516.0, "interpolated": False},
            ],
        }],
    }
    rows = {name: {col: [] for col in cols} for name, cols in schema.COLUMNS.items()}

    class _DummyClock:
        def at(self, t):
            return (t, 1, 1200.0 - t)

    oob_dropped = []
    cov = export._segment_tables(0, tracks_doc, None, None, _DummyClock(), rows, oob_dropped=oob_dropped)
    assert cov["player_rows"] == 2
    assert oob_dropped == [(0, 1)]
    assert rows["players"]["frame_index"] == [0, 8]
    assert all(abs(x) <= 130.0 for x in rows["players"]["x_ft"])
    assert all(abs(y) <= 80.0 for y in rows["players"]["y_ft"])


GAMES = t_config.DEFAULT_BASE_DIRECTORY / "2026-2027" / "fullseason" / "intermediate" / "identity" / "games"


@pytest.mark.parametrize("game_id", ["2026020559", "2026020352"])
def test_real_game_exports_and_validates(tmp_path, game_id):
    from deephockeyvision.identity.clock_validation import ClockError

    game = GAMES / game_id
    if not game.is_dir():
        pytest.skip("needs a processed game (private data)")
    # The original Carolina archive dropped its 38-second overtime. Once
    # reprocessed, it must pass the same checks as the Buffalo control.
    if game_id == "2026020352" and not any(
        s["period"] == 4 for s in export.gamedata.segment_metas(game).values()
    ):
        with pytest.raises(ClockError, match=r"periods \[4\]"):
            export.export_game(game_id, tmp_path, run_id="t")
        assert not (tmp_path / game_id).exists()
        return
    run = export.export_game(game_id, tmp_path, run_id="t")
    try:
        assert validate(run) == []
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["files"]["players.parquet"]["rows"] > 100_000
        assert manifest["components"]["puck"]["model"]["name"] == "DeepHockeyVision-Puck"
    finally:
        shutil.rmtree(tmp_path / game_id, ignore_errors=True)
