import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from deephockeyvision.detection import reuse, shared_cache
from deephockeyvision.tracking import game_puck as gp
from deephockeyvision.tracking import production_game_run as pgr
from deephockeyvision.tracking.puck_reuse import PuckIndex, _read_rows


def test_retired_layout_resume_checks_receipt(tmp_path, monkeypatch):
    game = "2026020345"
    target = tmp_path / game
    backup = tmp_path / ".superseded" / game / "123"
    target.mkdir()
    backup.mkdir(parents=True)
    trim = dict(game_id=game, trim_version="a", sha256="b")
    monkeypatch.setattr(reuse, "trim_reference", lambda _: trim)
    (target / "production_inputs.json").write_text(json.dumps(dict(trim=trim)))
    reuse.remember_retired(target, backup, tmp_path)
    assert reuse.source_for(target, target, game, tmp_path) == backup
    assert reuse.source_for(target, target, "other", tmp_path) is None
    trim["sha256"] = "changed"
    assert reuse.source_for(target, target, game, tmp_path) is None
    monkeypatch.setattr(reuse, "trim_reference", lambda _: None)
    assert reuse.source_for(target, target, game, tmp_path) is None


def test_exact_rows_only_and_conflicts_stay_missing(tmp_path):
    game = "2026020345"
    ref = {"game_id": game}
    info = dict(source_fps=10, frame_count=100, height=30, width=60)
    model = shared_cache.model_reference()
    from deephockeyvision.detection.person_detector import DEFAULT_PERSON_MODEL
    source = tmp_path / "detections"
    source.mkdir()

    def segment(i, indices, score=.7, **kw):
        frames = [dict(frame_index=n, video_time_sec=n / 10,
                       detections=[dict(bbox=[0, 0, 2, 2], conf=score)]) for n in indices]
        data = dict(contract=shared_cache.CONTRACT, video=ref, detector=model, frames=frames,
                    preprocess="native_bgr", **info)
        data.update(kw)
        (source / f"{game}_seg{i:04d}.json").write_text(json.dumps(shared_cache.stamp(data)))

    segment(0, [10, 11])
    segment(1, [11, 12])
    segment(2, [11], .8)
    segment(3, [11])
    segment(4, [13], width=1)
    segment(5, [14], video={"other": 1})
    segment(6, [15], detector={"other": 1})
    segment(7, [16], preprocess="other")
    segment(9, [17], viewport_native=[0, 5, 60, 25])
    (source / f"{game}_seg0008.json").write_text("corrupt")
    index = reuse.PersonIndex.load(tmp_path, game, tmp_path, DEFAULT_PERSON_MODEL, info, ref)
    assert set(index.rows) == {10, 12}
    assert index.conflicts == {11}
    assert index.skipped == 6
    seed = index.seed([10, 11, 12, 20], info=info, ref=ref, model=DEFAULT_PERSON_MODEL)
    assert shared_cache.is_valid_stamp(seed)
    assert sorted(r["frame_index"] for r in seed["frames"]) == [10, 12]


def fixture():
    fp = dict(contract="v1", video={"sha256": "a"}, checkpoint_sha256="m", puck_version="v012",
              preproc_version="v001", n_frames=3, temporal_offsets=[-1, 0, 1], amp=True, stride=2,
              k=2, batch=8, window_mode="active_play_segment", window_sec=[0, 1],
              native_frame_span=[2, 2])
    frame = dict(fi=2, t=.2, peaks=[dict(u=5, v=2, score=.3), dict(u=8, v=3, score=.1)],
                 rink_candidates=[dict(u=8, v=3, score=.1, x=999, y=999)])
    fine = dict(fi=2, t=.2, candidates=[dict(frame_index=2, u=8.001, v=3, score=.10001,
                                            nearest_player_in=999, x_in=999, y_in=999)])
    data = dict(clip_id="clip", run_fingerprint=dict(fp), run_fingerprint_sha256=gp._json_sha(fp),
                checkpoint_sha256="m", temporal_offsets=[-1, 0, 1], source_fps=10, frame_size=[20, 10],
                detector_frames=[frame], native_frame_span=[2, 2])
    cand = dict(clip_id="clip", stride=2, k=2, version="puck_track_candidates_v001", frames=[fine],
                meta=dict(native_frame_span=[2, 2], window_sec=[0, 1]))
    return data, cand, fp


def read_rows(data, cand, fp):
    return _read_rows("clip", data, cand, fp, 10, [20, 10], gp._json_sha)


def test_keep_off_ice_candidates_drop_old_geometry_and_reject_conflicts():
    rows = read_rows(*fixture())
    index = PuckIndex()
    index.add("a", "first", rows)
    assert index.peaks(2) == [dict(u=5, v=2, score=.3), dict(u=8.001, v=3, score=.10001)]
    index.add("b", "second", {2: b"changed"})
    assert not index.rows


@pytest.mark.parametrize("key", ["video", "checkpoint_sha256", "puck_version", "temporal_offsets",
                                 "k", "stride", "amp", "batch", "preproc_version", "contract"])
def test_stale_extraction_is_rejected(key):
    data, candidate, expected = fixture()
    expected[key] = "new"
    with pytest.raises(ValueError):
        read_rows(data, candidate, expected)


def test_reject_ambiguous_incomplete_or_untrusted_peaks():
    data, cand, fp = fixture()
    cand["frames"][0]["candidates"][0]["score"] = .6
    assert not read_rows(data, cand, fp)
    data["detector_frames"][0]["peaks"] = []
    assert not read_rows(data, cand, fp)
    for change in [dict(viewport_960=[1, 2, 3, 4]), dict(detection_reuse={"frames": 1}),
                   dict(run_fingerprint_sha256="bad"), dict(detector_frames=[])]:
        with pytest.raises(ValueError):
            read_rows(dict(data, **change), cand, fp)


@pytest.mark.parametrize("miss", [True, False])
def test_real_projection_partial_and_full_cache(monkeypatch, miss):
    # Frame 4 must stay blocked. Frame 6 is either a cache hit or GPU fallback.
    index = PuckIndex()
    index.add("clip", "sha", {fi: struct.pack("<ddd", 1, 2, .6) for fi in ([2, 4] if miss else [2, 4, 6])})
    ctx = SimpleNamespace(h_image_to_rink=np.diag([3., 2., 1.]))
    camera = SimpleNamespace(n_frames=2, camera_at_frame=lambda fi, *args: None if fi == 4 else ctx)
    monkeypatch.setattr(gp, "BatchCameraSource", lambda _: camera)
    monkeypatch.setattr(gp, "_player_lookup", lambda _: lambda *args: 42.)
    requested = []

    def decode(job, *, chunk_centers, out, **kwargs):
        requested.extend(chunk_centers)
        out.put(("batch", chunk_centers, np.empty((1, 3, 10, 20, 3), np.uint8)))
        out.put(("worker_done", dict(decoded_frames=3, decode_s=0.)))

    monkeypatch.setattr(gp, "_parallel_chunk_decode_worker", decode)
    detector = SimpleNamespace(device="cpu", n_frames=3,
                               infer_uint8=lambda *a, **kw: [[dict(u=1, v=2, score=.6)]])
    job = SimpleNamespace(clip_id="clip", first_center=2, last_center=6,
                          payload={"frame_size": [20, 10], "source_fps": 10.})
    _, state, stats = gp._run_segment_gpu(
        job, detector, checkpoint=None, checkpoint_sha256="m", puck_version="v012",
        stride=2, k=1, batch=8, prefetch_batches=1, track_cfg=None, fast_puck=True, reuse=index)
    assert requested == ([6] if miss else [])
    assert [d["fi"] for d in state["detector_frames"]] == [2, 4, 6]
    assert stats.no_camera_frames == 1 and stats.inference_frames == 3
    assert not state["detector_frames"][1]["peaks"]
    for i in (0, 2):
        p = state["candidates_per_frame"][i][2][0]
        assert (p.x_in, p.y_in, p.nearest_player_in) == (3., 4., 42.)


def test_orchestrator_opt_in_only_on_detection_stages(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pgr, "check_preconditions", lambda *a: ("COMPLETE", "ok"))
    monkeypatch.setattr(pgr, "stage_state", lambda *a: ("MISSING", ""))
    for source in [None, tmp_path / "old"]:
        pgr.run("2026020345", 2026, tmp_path, str(tmp_path), ["identity", "puck", "products"],
                True, (tmp_path / "video", tmp_path / "db"), reuse_from=source)
        lines = capsys.readouterr().out.splitlines()
        hits = [line for line in lines if "--reuse-detections-from" in line]
        assert len(hits) == (2 if source else 0)
        assert all("game_pipeline" in line or "game_puck" in line for line in hits)


def test_required_low_confidence_sidecars_disable_primary_only_reuse(monkeypatch):
    monkeypatch.setattr(shared_cache, "low_conf_cache_enabled", lambda: True, raising=False)
    assert not reuse.can_seed_primary_boxes()
    monkeypatch.setattr(shared_cache, "low_conf_cache_enabled", lambda: False)
    assert reuse.can_seed_primary_boxes()
