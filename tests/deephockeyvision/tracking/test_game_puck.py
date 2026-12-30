"""game_puck: the sidecar-stage glue (pure logic only).

The heavy paths (decode, inference, tracking) are exercised by the real
runs; these pin the readiness check and the K-split fingerprint rule that
a --track-k run must satisfy its own final validation (the 2026-08-19
regression: the completeness loop omitted track_k and reported 0/62
current on a healthy run)."""

from __future__ import annotations

import json
from pathlib import Path

from deephockeyvision.tracking.game_puck import _prior_inferred_ready


def _fill(sidecar_dir: Path, clips, prov: dict) -> None:
    sidecar_dir.mkdir(parents=True, exist_ok=True)
    (sidecar_dir / "provenance.json").write_text(json.dumps(prov))
    for c in clips:
        (sidecar_dir / f"{c}.json").write_text("{}")


def test_prior_inferred_ready_requires_provenance_and_every_clip(tmp_path):
    expected = {"version": "prior_inferred_v001", "tau": 0.26}
    clips = ["g_seg0000", "g_seg0001"]
    assert not _prior_inferred_ready(tmp_path / "none", clips, expected)

    _fill(tmp_path / "ok", clips, expected)
    assert _prior_inferred_ready(tmp_path / "ok", clips, expected)

    _fill(tmp_path / "drift", clips, {**expected, "tau": 0.5})
    assert not _prior_inferred_ready(tmp_path / "drift", clips, expected)

    _fill(tmp_path / "partial", clips[:1], expected)
    assert not _prior_inferred_ready(tmp_path / "partial", clips, expected)


def test_full_game_frames_reach_the_detector_at_the_camera_solve_size():
    import numpy as np

    from deephockeyvision.tracking.game_puck import _to_solve_size

    native = np.zeros((1080, 1920, 3), dtype=np.uint8)
    native[540:543, 960:963] = 255                      # a 3x3 mark at the centre of a 1080p frame
    resized = _to_solve_size(native, (1280, 720))
    assert resized.shape == (720, 1280, 3)
    ys, xs = np.nonzero(resized[..., 0])
    assert abs(xs.mean() - 640.5) < 1.5 and abs(ys.mean() - 360.5) < 1.5   # same place, 720p pixels
    same = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert _to_solve_size(same, (1280, 720)) is same     # a 720p source is untouched
    assert _to_solve_size(native, None) is native        # no stated solve size: as before


def test_full_game_occupancy_stage_is_default_on_resumable_and_never_fatal(tmp_path, monkeypatch, capsys):
    import json
    import subprocess
    from dataclasses import asdict
    from types import SimpleNamespace

    from deephockeyvision.puck import occupancy_inferred_pass as occ
    from deephockeyvision.puck.occupancy_smoother import OccupancyConfig
    from deephockeyvision.tracking import game_puck

    tracks, sidecars = tmp_path / "puck", tmp_path / "occupancy_inferred"
    tracks.mkdir()
    clip = "2025030315_seg0003"
    (tracks / f"{clip}.puck.json").write_text(json.dumps(
        {"checkpoint_sha256": "det", "camera_fingerprint": "cam", "frames": [{"fi": 2}, {"fi": 4}]}), encoding="utf-8")
    v2b = tmp_path / "v2b.pt"
    v2b.write_bytes(b"weights")
    jobs = {clip: SimpleNamespace(video_path=tmp_path / "game.mp4")}
    calls = []

    def fake_run(cmd):
        calls.append(cmd)
        out = Path(cmd[cmd.index("--out-dir") + 1])
        provenance = {"version": occ.PASS_VERSION, "v2b_sha256": game_puck._file_sha256(v2b),
                      "config": asdict(OccupancyConfig()), "scene_evidence": asdict(occ.SCENE_EVIDENCE),
                      "hop_frames": occ.HOP_FRAMES, "default_min_prob": occ.DEFAULT_MIN_PROB, "maps": occ.MAPS_ENCODING}
        (out / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
        (out / f"{clip}.json").write_text(json.dumps(
            {"version": occ.PASS_VERSION, "camera_fingerprint": "cam", "puck_checkpoint_sha256": "det",
             "n_tracker_frames": 2, "frames": []}), encoding="utf-8")
        (out / f"{clip}{occ.MAPS_SUFFIX}").write_bytes(b"maps")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    kwargs = dict(clips=[clip], jobs=jobs, camera_dir=tmp_path / "camera", tracks_dir=tracks, candidates_dir=None,
                  sidecar_dir=sidecars, season_start=2025, base_directory=str(tmp_path), v2b=str(v2b), force=False)
    game_puck._run_occupancy_inferred_stage(**kwargs)
    assert len(calls) == 1
    cmd = calls[0]
    assert cmd[2] == "deephockeyvision.puck.occupancy_inferred_pass"
    assert cmd[cmd.index("--tracks-suffix") + 1] == ".puck.json" and "--video-file" in cmd
    assert "--candidates-dir" not in cmd                         # no caches given: the lattice in the tracks is used
    game_puck._run_occupancy_inferred_stage(**kwargs)             # everything current: nothing runs
    assert len(calls) == 1
    (tracks / f"{clip}.puck.json").write_text(json.dumps(         # the puck track was rebuilt: stale
        {"checkpoint_sha256": "det", "camera_fingerprint": "cam", "frames": [{"fi": 2}]}), encoding="utf-8")
    game_puck._run_occupancy_inferred_stage(**kwargs)
    assert len(calls) == 2

    def boom(cmd):
        raise OSError("no gpu")

    monkeypatch.setattr(subprocess, "run", boom)
    game_puck._run_occupancy_inferred_stage(**{**kwargs, "force": True})   # a failure is a warning, never an exception
    assert "WARNING: occupancy_inferred stage error" in capsys.readouterr().out

