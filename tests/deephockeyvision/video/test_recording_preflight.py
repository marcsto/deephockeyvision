"""Unit tests for broadcast recording preflight checks."""

from __future__ import annotations

import io
import json
import subprocess

from deephockeyvision.video import recording_preflight as rp


def _stream(
    *,
    width: int = 1920,
    height: int = 1080,
    r_fps: float | None = 60000 / 1001,
    avg_fps: float | None = 60000 / 1001,
    field_order: str | None = "progressive",
    codec_name: str | None = "h264",
    pix_fmt: str | None = "yuv420p",
    sar: tuple[int, int] | None = (1, 1),
) -> rp.VideoStreamInfo:
    return rp.VideoStreamInfo(
        width=width,
        height=height,
        r_fps=r_fps,
        avg_fps=avg_fps,
        field_order=field_order,
        codec_name=codec_name,
        pix_fmt=pix_fmt,
        sample_aspect_ratio=sar,
    )


def test_optimal_1080p_and_720p_60fps_have_no_warnings():
    assert rp.check_video_stream(_stream(width=1920, height=1080, r_fps=60.0, avg_fps=60.0)) == []
    assert rp.check_video_stream(_stream(width=1280, height=720)) == []
    # Small rounding noise between r_frame_rate and avg_frame_rate stays quiet.
    assert rp.check_video_stream(_stream(r_fps=60000 / 1001, avg_fps=59.90)) == []


def test_low_resolution_warns():
    warnings = rp.check_video_stream(_stream(width=960, height=540))
    assert any("Low resolution (960x540)" in w for w in warnings)
    assert not any("Non-16:9" in w for w in warnings)


def test_non_16_9_aspect_ratio_warns():
    w_16_10 = rp.check_video_stream(_stream(width=1920, height=1200))
    assert any("Non-16:9 aspect ratio" in w for w in w_16_10)

    w_ultrawide = rp.check_video_stream(_stream(width=2560, height=1080))
    assert any("Non-16:9 aspect ratio" in w for w in w_ultrawide)

    # Anamorphic 1440x1080 with SAR 4:3 displays as 16:9 -> no aspect warning.
    assert rp.check_video_stream(_stream(width=1440, height=1080, sar=(4, 3))) == []


def test_low_fps_and_vfr_warn():
    w_30fps = rp.check_video_stream(_stream(r_fps=30.0, avg_fps=30.0))
    assert any("Low frame rate (30.00 fps)" in w for w in w_30fps)
    assert not any("Variable frame rate" in w for w in w_30fps)

    w_vfr = rp.check_video_stream(_stream(r_fps=60.0, avg_fps=54.0))
    assert any("Variable frame rate" in w for w in w_vfr)


def test_interlaced_and_hdr_warn():
    warnings = rp.check_video_stream(_stream(field_order="tt", pix_fmt="yuv420p10le"))
    assert any("Interlaced video" in w for w in warnings)
    assert any("High bit-depth / HDR" in w for w in warnings)


def test_parse_ffprobe_stream_handles_zero_and_missing_fields():
    info = rp.parse_ffprobe_stream({
        "width": 1280,
        "height": 720,
        "r_frame_rate": "60/1",
        "avg_frame_rate": "0/0",
        "sample_aspect_ratio": "N/A",
    })
    assert info is not None
    assert info.r_fps == 60.0
    assert info.avg_fps is None
    assert info.sample_aspect_ratio is None
    assert rp.check_video_stream(info) == []


def test_probe_video_stream_parses_ffprobe_and_fails_open(tmp_path, monkeypatch):
    video = tmp_path / "game.mp4"
    video.write_bytes(b"placeholder")

    payload = {
        "streams": [{
            "width": 1280,
            "height": 720,
            "r_frame_rate": "30000/1001",
            "avg_frame_rate": "30000/1001",
            "field_order": "progressive",
            "codec_name": "h264",
            "pix_fmt": "yuv420p",
            "sample_aspect_ratio": "1:1",
        }]
    }

    def fake_run(*_args, **_kwargs):
        return subprocess.CompletedProcess([], 0, stdout=json.dumps(payload), stderr="")

    monkeypatch.setattr(rp.subprocess, "run", fake_run)
    info = rp.probe_video_stream(video)
    assert info is not None
    assert info.width == 1280 and info.height == 720
    assert len(rp.check_video_stream(info)) == 1

    # Missing file -> None without error.
    assert rp.probe_video_stream(tmp_path / "missing.mp4") is None

    # Missing ffprobe -> None without error.
    def missing_ffprobe(*_args, **_kwargs):
        raise FileNotFoundError("ffprobe")

    monkeypatch.setattr(rp.subprocess, "run", missing_ffprobe)
    assert rp.probe_video_stream(video) is None


def test_emit_recording_warnings_formats_basename_and_honors_skip_env(tmp_path, monkeypatch):
    video = tmp_path / "subdir" / "bad_capture.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    video.write_bytes(b"placeholder")

    monkeypatch.setattr(
        rp,
        "probe_video_stream",
        lambda _p, timeout=15.0: _stream(width=854, height=480, r_fps=30.0, avg_fps=30.0),
    )
    buf = io.StringIO()
    monkeypatch.delenv(rp.SKIP_PREFLIGHT_ENV, raising=False)
    warnings = rp.emit_recording_warnings(video, prefix="[game_run]", stream=buf)
    assert len(warnings) == 2
    out = buf.getvalue()
    assert "[game_run] WARNING:" in out
    assert "bad_capture.mp4" in out
    assert str(tmp_path) not in out

    buf2 = io.StringIO()
    monkeypatch.setenv(rp.SKIP_PREFLIGHT_ENV, "1")
    assert rp.emit_recording_warnings(video, prefix="[clock]", stream=buf2) == []
    assert buf2.getvalue() == ""


def test_clock_runner_main_calls_preflight(tmp_path, monkeypatch):
    from deephockeyvision.clock import runner

    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(
        runner,
        "emit_recording_warnings",
        lambda video, prefix="[preflight]": seen.append((str(video), prefix)) or [],
    )
    monkeypatch.setattr(runner, "nvidia_decode_available", lambda: False)
    monkeypatch.setattr(runner, "process_video", lambda *_args, **_kwargs: None)

    video = tmp_path / "clip.mp4"
    db = tmp_path / "game_data.db"
    assert runner.main([str(video), "--db", str(db), "--game-id", "2026020001"]) == 0
    assert seen == [(str(video), "[clock]")]


def test_production_game_run_calls_preflight(tmp_path, monkeypatch):
    from deephockeyvision.tracking import production_game_run as pgr

    video = tmp_path / "game.mp4"
    db = tmp_path / "game_data.db"
    video.write_bytes(b"placeholder")
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(
        pgr,
        "emit_recording_warnings",
        lambda path, prefix="[preflight]": seen.append((str(path), prefix)) or [],
    )
    monkeypatch.setattr(pgr, "check_preconditions", lambda *_args, **_kwargs: ("MISSING", "test"))

    rc = pgr.run(
        "2026020001",
        2026,
        tmp_path / "out",
        str(tmp_path),
        [],
        dry_run=True,
        inputs=(video, db),
    )
    assert rc == 2
    assert seen == [(str(video), "[game_run]")]
