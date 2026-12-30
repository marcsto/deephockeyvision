"""Local contribution workflow from a synthetic export to a second viewer."""

import json
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

from deephockeyvision import cli
from deephockeyvision.bundle import dataset, export
from deephockeyvision.bundle.contribution import inspect_bundle
from deephockeyvision.visualization.bundle_source import BundleTracks
from tests.deephockeyvision.bundle.test_export_and_validate import _write_bundle

GAME = "2026020001"


def _update(run, **fields):
    path = run / "manifest.json"
    doc = json.loads(path.read_bytes())
    doc.update(fields)
    for name, info in doc["files"].items():
        info.update(bytes=(run / name).stat().st_size, sha256=export._sha256(run / name))
    export._write_json(doc, path)


@pytest.fixture
def bundle(tmp_path):
    run = _write_bundle(tmp_path)
    export._write_json({"game_id": GAME, "players": [], "teams": {
        "away": {"abbrev": "AWY"}, "home": {"abbrev": "HOM"}}}, run / "roster.json")
    export._write_json([{"segment": 0, "period": 1}], run / "segments.json")
    files = json.loads((run / "manifest.json").read_bytes())["files"]
    files["segments.json"]["rows"] = 1
    _update(run, files=files, game_id=GAME, run_id="v1", status="complete", warnings=[],
            coverage=dict(segments=1, player_rows=3, camera_frames=2, tracks=2,
                          ownership_rows=0, puck_height_frames=0, passes=0, shots=0,
                          shots_covered=0, pre_shot_passes=0,
                          camera_valid_frames=1, camera_valid_share=0.5,
                          puck_tracked_frames=1, puck_coasted_frames=1, puck_inferred_frames=1),
            components={k: {"version": "1"} for k in ("camera", "players", "puck")})
    return run


@pytest.fixture
def store(tmp_path):
    return tmp_path / "local"


def test_cli_rehearsal(tmp_path, bundle, store, capsys, monkeypatch):
    def call(*args):
        assert cli.main(["dataset", *map(str, args), "--store", str(store)]) == 0
        return capsys.readouterr().out.strip()

    schedule = tmp_path / "schedule.csv"
    schedule.write_text(f"game_id,away,home\n{GAME},AWY,HOM\n2026020002,ABC,HOM\n")
    assert len(json.loads(call("catalog", "--schedule", schedule, "--json"))) == 2
    monkeypatch.setattr(export, "export_game", lambda game, out: bundle if game == GAME else None)
    receipt = json.loads(call("submit", "--game-id", GAME))
    assert receipt["status"] == "pending"
    assert "Incomplete model provenance" in receipt["warnings"][0]
    sha = receipt["sha256"]
    assert sha in call("catalog")
    assert json.loads(call("review", "--sha256", sha))["status"] == "pending"
    assert cli.main(["dataset", "download", "--store", str(store), "--game-id", GAME,
                     "--out", str(tmp_path / "reader")]) == 1
    assert "no accepted run" in capsys.readouterr().err
    assert json.loads(call("review", "--sha256", sha, "--accept", "--reason", "checked"))["preferred"]
    assert "available" in call("catalog", "--team", "awy", "--season", "2026")
    missing = json.loads(call("catalog", "--schedule", schedule, "--status", "missing", "--json"))
    assert [m["game_id"] for m in missing] == ["2026020002"]
    dest = Path(call("download", "--game-id", GAME, "--out", tmp_path / "reader"))
    assert dest == tmp_path / "reader" / GAME / "runs" / "v1"
    assert inspect_bundle(dest)["sha256"] == sha
    viewer = BundleTracks(dest, cache_dir=tmp_path / "cache")
    assert viewer.segment_index()[0]["period"] == 1
    assert viewer.segment_data(0)["n_tracks"] == 2
    with pytest.raises(ValueError, match="already exists"):
        dataset.download(store, GAME, tmp_path / "reader")


def test_duplicate_payload_and_preference(tmp_path, bundle, store):
    first = dataset.submit(store, bundle)["sha256"]
    with pytest.raises(ValueError, match="duplicate run"):
        dataset.submit(store, bundle)
    _update(bundle, run_id="v2")
    with pytest.raises(ValueError, match="duplicate payload"):
        dataset.submit(store, bundle)
    dataset.review(store, first, decision="accepted", reason="first")
    for i in (2, 3):
        export._write_json({"generation": i}, bundle / "metrics.json")
        _update(bundle, run_id=f"v{i}")
        sha = dataset.submit(store, bundle)["sha256"]
        dataset.review(store, sha, decision="accepted", reason="new version", prefer=i == 3)
        assert dataset.catalog(store)[0]["preferred_run"] == ("v1" if i == 2 else "v3")
    with pytest.raises(ValueError, match="already been reviewed"):
        dataset.review(store, first, decision="accepted", reason="repeat", prefer=True)
    assert dataset.download(store, GAME, tmp_path / "reader").name == "v3"
    assert dataset.download(store, GAME, tmp_path / "reader", run_id="v1").name == "v1"


@pytest.mark.parametrize("field,value", [
    ("game_id", "../outside"), ("game_id", "2026020099"), ("run_id", ".."),
    ("run_id", "sub/dir"), ("run_id", "NUL"), ("status", "partial"), ("components", {}),
    ("coverage", {"segments": 2}),
])
def test_invalid_submission(bundle, store, field, value):
    _update(bundle, **{field: value})
    with pytest.raises(ValueError):
        dataset.submit(store, bundle)
    assert not list(store.iterdir())


def test_incorrect_coverage_rejected(store, bundle):
    coverage = json.loads((bundle / "manifest.json").read_bytes())["coverage"]
    coverage.update(puck_inferred_frames=2, puck_tracked_frames=0)
    _update(bundle, coverage=coverage)
    with pytest.raises(ValueError, match="coverage differs"):
        dataset.submit(store, bundle)


@pytest.mark.parametrize("field,value", [("x_ft", float("nan")), ("inferred_source", "/home/test/input")])
def test_reject_nonfinite_or_local_table_values(bundle, store, field, value):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = bundle / "puck.parquet"
    table = pq.read_table(path)
    values = table[field].to_pylist()
    values[0] = value
    column = pa.array(values, type=table[field].type)
    export._write_parquet(table.set_column(table.schema.get_field_index(field), field, column), path)
    _update(bundle)
    with pytest.raises(ValueError, match="non-finite|local path"):
        dataset.submit(store, bundle)
    assert not (store / "reviews.sqlite").exists()


def test_reject_unexpected_files_and_corrupt_parquet(bundle, store):
    extra = bundle / "video.mp4"
    extra.write_bytes(b"extra")
    with pytest.raises(ValueError, match="unexpected"):
        dataset.submit(store, bundle)
    extra.unlink()
    (bundle / "players.parquet").write_bytes(b"invalid")
    _update(bundle)
    with pytest.raises(ValueError, match="unreadable Parquet"):
        dataset.submit(store, bundle)
    assert not list(store.iterdir())


def test_tampered_submission_cannot_be_accepted(bundle, store):
    sha = dataset.submit(store, bundle)["sha256"]
    snapshot = store / "objects" / sha
    export._write_json({"changed": True}, snapshot / "metrics.json")
    _update(snapshot)
    with pytest.raises(ValueError, match="changed"):
        dataset.review(store, sha, decision="accepted", reason="check")
    assert dataset.catalog(store)[0]["status"] == "pending"
    dataset.review(store, sha, decision="rejected", reason="changed")
    assert dataset.catalog(store) == []


def test_tampered_download_cannot_replace_output(tmp_path, bundle, store):
    sha = dataset.submit(store, bundle)["sha256"]
    dataset.review(store, sha, decision="accepted", reason="ok")
    (store / "objects" / sha / "tracks.parquet").write_bytes(b"broken")
    with pytest.raises(ValueError, match="byte count"):
        dataset.download(store, GAME, tmp_path / "reader")
    assert not (tmp_path / "reader" / GAME).exists()
