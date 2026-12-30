"""Offline regression tests for local NHL joins, transitions and attribution."""
import json
from types import SimpleNamespace

import pytest

pq = pytest.importorskip("pyarrow.parquet")
from deephockeyvision.bundle import dataset, export, nhl, validate
from deephockeyvision.tracking import stage_history
from tests.deephockeyvision.bundle.test_dataset import GAME, _update, bundle, store
from tests.deephockeyvision.bundle.test_export_and_validate import _FakeClock, _rows


def feeds():
    shift = dict(typeCode=517, gameId=int(GAME), period=1, teamId=1, playerId=8470000,
                 startTime="01:40", endTime="02:00", shiftNumber=1)
    play = dict(eventId=7, typeDescKey="hit", periodDescriptor={"number": 1}, timeInPeriod="01:50")
    return {"data": [shift]}, dict(id=int(GAME), homeTeam={"abbrev": "HOM"},
                                   awayTeam={"abbrev": "AWY"}, plays=[play])


def test_nhl_local_join(tmp_path, bundle, monkeypatch):
    roster = json.loads((bundle / "roster.json").read_bytes())
    roster["periods"] = [{"period": 1, "start_game_time_sec": 0}]
    export._write_json(roster, bundle / "roster.json")
    _update(bundle)
    original = nhl.inspect_bundle(bundle)
    responses = dict(zip((nhl.SHIFTS_URL, nhl.PLAY_BY_PLAY_URL), feeds()))

    def download(url, timeout):
        doc = responses[url.replace(GAME, "{game_id}")]
        return SimpleNamespace(content=json.dumps(doc).encode(), raise_for_status=lambda: None)

    monkeypatch.setattr(nhl.requests, "get", download)
    dest = tmp_path / "joined"
    with pytest.raises(ValueError, match="outside"):
        nhl.join(bundle, bundle / "nhl")
    report = nhl.join(bundle, dest)
    assert report["aligned_plays"] == report["shifts"] == 1
    assert report["player_rows"] == 3 and report["matched_player_rows"] >= 1
    play, = pq.read_table(dest / "plays.parquet").to_pylist()
    assert (play["alignment"], play["segment"], play["on_ice_player_ids"]) == ("clock", 0, [8470000])
    assert pq.read_table(dest / "players_with_shifts.parquet")["shift_id"][0].as_py() == 0
    assert nhl.inspect_bundle(bundle) == original
    with pytest.raises(ValueError, match="already|new output"):
        nhl.join(bundle, dest)
    (dest / "shifts.json").write_text('{"data":[]}')
    with pytest.raises(ValueError, match="no shifts"):
        nhl.join(bundle, tmp_path / "failed", shifts=dest / "shifts.json",
                 play_by_play=dest / "play_by_play.json")
    assert not (tmp_path / "failed").exists()


def test_repeated_clocks_and_wrong_game():
    shifts, pbp = feeds()
    samples = [dict(period=1, segment=i, frame_index=1, game_time_sec=110, video_time_sec=t)
               for i, t in enumerate([12, 80])]
    chart = nhl.ShiftChart.from_payload(shifts)
    row, = nhl._play_rows(pbp["plays"], chart, {1: 0}, samples, [])
    assert row["alignment"] == "ambiguous" and row["video_time_sec"] is None
    shifts["data"][0]["gameId"] += 1
    with pytest.raises(ValueError, match="different game"):
        nhl._feeds(GAME, {"teams": {"home": pbp["homeTeam"], "away": pbp["awayTeam"]}}, shifts, pbp)


@pytest.mark.parametrize("kind,side,delta,line", [("entry", "entered", 1, 1500), ("exit", "exited", 1, 900)])
def test_blue_line(tmp_path, kind, side, delta, line):
    frames = [dict(t=10, x=line - delta, y=480), dict(t=10.1, x=line + delta, y=540)]
    source = "puck_retracked"
    points = export._crossings({"frames": frames}, source)
    event = dict(event_id=1, segment=0, source=source, video_time_sec=10.05,
                 actor=dict(player_id=8470000, entity_id="id7"))
    event[side + "_side"] = "right" if line == 1500 else "left"
    name = "entries" if kind == "entry" else "exits"
    (tmp_path / "metrics").mkdir()
    export._write_json({name: [event, dict(event, event_id=2, source="camera", actor=None)]},
                       tmp_path / "metrics" / f"puck_zone_{name}.json")
    fake, rows = _FakeClock(), _rows()["events"]
    export._events_and_metrics(tmp_path, export._Clock(fake, fake.game), rows, {0: points})
    assert rows["player_id"] == [8470000, None] and rows["actor_entity_id"] == ["id7", None]
    assert rows["x_ft"] == [25 if line == 1500 else -25, None] and rows["y_ft"] == [0, None]
    frames[1]["t"] += 1
    assert not export._crossings({"frames": frames}, source)


def test_versions_follow_original_run(tmp_path, monkeypatch):
    monkeypatch.delenv("DHV_RELEASE", raising=False)
    history = stage_history.begin(tmp_path, "identity", [])
    output = tmp_path / "segments" / "seg_0000.json"
    output.parent.mkdir()
    output.write_text("{}")
    stage_history.finish(tmp_path, "identity", history)
    stage = history["stages"]["identity"]
    record = export._stage_records(tmp_path, [])["identity"]
    assert record["state"] == "local" and record["stage_version"] == stage["stage_version"]
    assert len(record["software"]["source_sha256"]) == 64
    stage.update(state="recorded", release="b" * 40, stage_version=None)
    export._write_json(history, tmp_path / stage_history.FILE)
    assert export._stage_records(tmp_path, [])["identity"]["state"] == "release_only"
    output.write_text('{"changed":true}')
    assert export._stage_records(tmp_path, [])["identity"]["state"] == "unverified"


def test_reject_bad_stage_version(bundle):
    doc = json.loads((bundle / "manifest.json").read_bytes())
    doc["stages"]["camera"].update(state="recorded", stage_version="new", release="a" * 40)
    _update(bundle, stages=doc["stages"])
    assert any("invalid stage version" in p for p in validate.validate(bundle))


def test_credit_survives_review_and_download(tmp_path, store, bundle):
    with pytest.raises(ValueError, match="public handle"):
        dataset.submit(store, bundle, contributor="invalid handle")
    receipt = dataset.submit(store, bundle, contributor="fan_7")
    assert receipt["attribution"] == "self_declared"
    decision = dataset.review(store, receipt["sha256"], decision="accepted", reason="checked")
    assert dataset.catalog(store)[0]["contributor"] == decision["contributor"] == "fan_7"
    run = dataset.download(store, GAME, tmp_path / "copy")
    credit = json.loads((run.parent.parent / "credits" / "v1.json").read_bytes())
    assert credit["contributor"] == "fan_7" and credit["sha256"] == receipt["sha256"]
    assert nhl.inspect_bundle(run) == nhl.inspect_bundle(bundle)
