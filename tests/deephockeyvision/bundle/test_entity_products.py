"""Public game exports preserve native samples and independent play products."""

import json

import numpy as np
import pytest

from deephockeyvision.bundle import export, schema
from deephockeyvision.bundle.validate import validate
from deephockeyvision.possession.game_possession import _retain_puck_heights
from tests.deephockeyvision.bundle.test_export_and_validate import (
    _FakeClock, _rows, _segment_docs, _write_bundle,
)


def _clock():
    fake = _FakeClock()
    return export._Clock(fake, fake.game)


def test_height_joins_sparse_frame_ids_and_never_invents_silent_heights():
    tracks, puck, occupancy = _segment_docs()
    candidates = [(0, 10., []), (1, 10.017, []), (2, 10.03, [])]
    times = np.array([c[1] for c in candidates], dtype=np.float32)
    delta = np.array([0., 7., 10.2])
    _retain_puck_heights(puck, candidates, (times, [True, True, True], None, None, delta))
    rows = _rows()
    cov = export._segment_tables(0, tracks, puck, occupancy, _clock(), rows)
    assert cov["puck_height_frames"] == 2
    assert rows["puck"]["z_ft"] == [0.15, 1.0, None]
    _, other, _ = _segment_docs()
    _retain_puck_heights(other, candidates, (times, [False, True, True], None, None, [5, 0, np.nan]))
    assert all("height_in" not in f for f in other["frames"])
    with pytest.raises(ValueError, match="time grids"):
        _retain_puck_heights(other, candidates, (times + 1, [True] * 3, None, None, delta))


def test_ownership_is_independent_of_puck_rows_and_control_fallback():
    frame = dict(fi=12, t=10, owner_id="trk0_12", owner_prob=0.7, ctrl_owner_id="8470000",
                 ctrl_owner_prob=0.81, ctrl_to_prob=0.2)
    doc = {"provenance": {"control_turnover_head": True},
           "frames": [frame, dict(frame, fi=18, t=10.1, non_broadcast=True),
                      dict(frame, fi=24, t=10.2, owner_id=None)]}
    rows = _rows()
    tracks, _, _ = _segment_docs()
    cov = export._segment_tables(0, tracks, None, doc, _clock(), rows)
    assert cov["ownership_rows"] == 3 and not rows["puck"]["state"]
    table = rows["ownership"]
    assert table["owner_entity_id"] == ["trk0_12", None, None]
    assert table["owner_player_id"] == [None] * 3
    assert table["owner_prob"] == [0.7, None, 0.7]
    assert table["control_player_id"] == [8470000, None, 8470000]
    assert table["turnover_prob"] == [0.2, None, 0.2]
    doc["provenance"]["control_turnover_head"] = False
    fallback = _rows()["ownership"]
    export._ownership_rows(1, doc, _clock(), fallback)
    assert fallback["control_prob"] == fallback["turnover_prob"] == [None] * 3


def test_shot_attempts_and_pass_endpoints_are_separate(tmp_path):
    metrics = tmp_path / "metrics"
    metrics.mkdir()
    play = dict(pass_id="p", segment=0, t_release_video=2., t_receive_video=3.,
                origin_xy_ft=[0., -5.], dest_xy_ft=[19., 2.], passer={"entity_id": "trk0_1"},
                receiver={"player_id": 17, "entity_id": "17"}, confidence=0.75)
    shot = dict(event_id=10, game_sec=3., period=1, covered=True, shooter_id="17", t_shot_video=4.,
                shot_xy_track_ft=[20., 3.], pbp_x_ft=21., pbp_y_ft=4., has_pre_shot_pass=True,
                t_release_video=2.2, t_receive_video=3., pass_origin_xy_ft=[1., -6.], passer_id="23")
    missed = dict(event_id=11, game_sec=45., period=1, covered=False, skip_reason="no_covering_segment")
    for name, plays in (("passes", [play]), ("shots", [shot, missed])):
        export._write_json({"game_id": "1", "contract": "test", name: plays},
                           metrics / f"game_{name}.json")
    rows = _rows()
    assert set(export._play_tables(tmp_path, "1", rows, [])) == {"passes", "shots"}
    assert rows["passes"]["origin_x_ft"] == [0.]
    assert rows["passes"]["dest_y_ft"] == [2.]
    assert rows["passes"]["passer_id"] == [None]
    assert rows["passes"]["passer_entity_id"] == ["trk0_1"]
    assert rows["shots"]["pass_origin_x_ft"] == [1., None]
    assert rows["shots"]["passer_id"] == [23, None]
    assert rows["shots"]["video_time_sec"] == [4., None]
    assert rows["shots"]["x_ft"] == [20., None]
    assert rows["shots"]["pbp_x_ft"] == [21., None]
    with pytest.raises(ValueError, match="another game"):
        export._play_tables(tmp_path, "2", _rows(), [])


def test_legacy_bundle_validates_without_new_tables_or_height(tmp_path):
    import pyarrow.parquet as pq

    run = _write_bundle(tmp_path)
    doc = json.loads((run / "manifest.json").read_bytes())
    doc["schema_version"] = "0.3.0"
    for name in ("ownership.parquet", "passes.parquet", "shots.parquet"):
        (run / name).unlink()
        del doc["files"][name]
    path = run / "puck.parquet"
    export._write_parquet(pq.read_table(path).drop(["z_ft"]), path)
    doc["files"][path.name]["sha256"] = export._sha256(path)
    events = run / "events.parquet"
    export._write_parquet(pq.read_table(events).select(list(schema.V03_COLUMNS["events"])), events)
    doc["files"][events.name]["sha256"] = export._sha256(events)
    export._write_json(doc, run / "manifest.json")
    assert validate(run) == []


@pytest.mark.parametrize("name,values,error", [
    ("ownership", dict(frame_index=1, non_broadcast=True, segment=0, video_time_sec=2., owner_prob=.7),
     "non-broadcast"),
    ("passes", dict(pass_id="1", video_time_sec=5., receive_video_sec=4.), "reception time"),
    ("shots", dict(event_id=1, covered=False, has_pre_shot_pass=True), "shot coverage"),
    ("shots", dict(event_id=1, covered=True, video_time_sec=2., x_ft=5., y_ft=0., has_pre_shot_pass=True),
     "pre-shot pass"),
    ("ownership", dict(frame_index=1, segment=0, non_broadcast=False, video_time_sec=2., owner_prob=1.1),
     "owner_prob outside"),
    ("puck", dict(z_ft=-1., state="tracked"), "invalid height"),
])
def test_invalid_play_values(tmp_path, name, values, error):
    run = _write_bundle(tmp_path)
    table = export._table({k: ([values.get(k)], typ) for k, typ in schema.COLUMNS[name].items()})
    export._write_parquet(table, run / f"{name}.parquet")
    assert any(error in problem for problem in validate(run))
