"""Lightweight ffprobe preflight check for broadcast recording settings.

Inspects basic video stream properties (resolution, aspect ratio, frame rate,
constant-vs-variable frame rate, scan type, and bit depth) before starting a
multi-hour inference or clock-OCR run, and prints advisory warnings when a
recording falls outside the settings the pipeline expects.

The check is strictly advisory and fails open: if ``ffprobe`` is unavailable or
cannot inspect the input, no warnings are emitted and the caller continues.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import sys

SKIP_PREFLIGHT_ENV = "DEEPHOCKEYVISION_SKIP_RECORDING_PREFLIGHT"

MIN_WIDTH = 1280
MIN_HEIGHT = 720
TARGET_ASPECT = 16.0 / 9.0
ASPECT_TOL = 0.05
MIN_FPS = 50.0
VFR_REL_TOL = 0.02
INTERLACED_FIELD_ORDERS = frozenset({"tt", "bb", "tb", "bt"})
HIGH_BIT_DEPTH_TOKENS = ("10le", "10be", "12le", "12be", "p010", "p012", "p210", "p410")


@dataclass(frozen=True)
class VideoStreamInfo:
    """Basic video stream metadata extracted via ``ffprobe``."""

    width: int
    height: int
    r_fps: float | None = None
    avg_fps: float | None = None
    field_order: str | None = None
    codec_name: str | None = None
    pix_fmt: str | None = None
    sample_aspect_ratio: tuple[int, int] | None = None

    @property
    def display_aspect_ratio(self) -> float | None:
        if self.width <= 0 or self.height <= 0:
            return None
        sar_num, sar_den = self.sample_aspect_ratio or (1, 1)
        if sar_num <= 0 or sar_den <= 0:
            sar_num, sar_den = 1, 1
        return (self.width * sar_num) / (self.height * sar_den)

    @property
    def effective_fps(self) -> float | None:
        if self.avg_fps is not None and self.avg_fps > 0:
            return self.avg_fps
        if self.r_fps is not None and self.r_fps > 0:
            return self.r_fps
        return None


def _parse_ratio(raw: object, sep: str = "/") -> tuple[int, int] | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or text.upper() == "N/A":
        return None
    parts = text.split(sep)
    if len(parts) != 2:
        return None
    try:
        num = int(parts[0].strip())
        den = int(parts[1].strip())
    except ValueError:
        return None
    if num <= 0 or den <= 0:
        return None
    return (num, den)


def _parse_fps(raw: object) -> float | None:
    ratio = _parse_ratio(raw, "/")
    if ratio is None:
        return None
    fps = ratio[0] / ratio[1]
    if not math.isfinite(fps) or fps <= 0:
        return None
    return fps


def parse_ffprobe_stream(stream: dict) -> VideoStreamInfo | None:
    """Convert one ``ffprobe`` video stream dict to :class:`VideoStreamInfo`."""
    try:
        width = int(stream["width"])
        height = int(stream["height"])
    except (KeyError, TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None
    return VideoStreamInfo(
        width=width,
        height=height,
        r_fps=_parse_fps(stream.get("r_frame_rate")),
        avg_fps=_parse_fps(stream.get("avg_frame_rate")),
        field_order=str(stream.get("field_order") or "").strip().lower() or None,
        codec_name=str(stream.get("codec_name") or "").strip().lower() or None,
        pix_fmt=str(stream.get("pix_fmt") or "").strip().lower() or None,
        sample_aspect_ratio=_parse_ratio(stream.get("sample_aspect_ratio"), ":"),
    )


def probe_video_stream(video: str | Path, *, timeout: float = 15.0) -> VideoStreamInfo | None:
    """Probe the first video stream of ``video`` with ``ffprobe``.

    Returns ``None`` if ``video`` does not exist, ``ffprobe`` is missing, or
    probing fails.
    """
    path = Path(video)
    if not path.is_file():
        return None
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,field_order,codec_name,pix_fmt,sample_aspect_ratio",
        "-of",
        "json",
        str(path),
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0 or not result.stdout:
        return None
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None
    streams = payload.get("streams")
    if not isinstance(streams, list) or not streams or not isinstance(streams[0], dict):
        return None
    return parse_ffprobe_stream(streams[0])


def check_video_stream(info: VideoStreamInfo) -> list[str]:
    """Return human-readable quality warnings for ``info`` (empty if optimal)."""
    warnings: list[str] = []
    if info.width < MIN_WIDTH or info.height < MIN_HEIGHT:
        warnings.append(
            f"Low resolution ({info.width}x{info.height}): below the 1280x720 target "
            "used by camera registration and puck tracking; 1920x1080 or 1280x720 is recommended."
        )
    dar = info.display_aspect_ratio
    if dar is not None and abs(dar - TARGET_ASPECT) > ASPECT_TOL:
        warnings.append(
            f"Non-16:9 aspect ratio ({info.width}x{info.height}, {dar:.2f}:1): "
            "camera and puck stages normalize frames to 16:9 (1280x720), which stretches "
            "non-16:9 captures and degrades camera geometry."
        )
    fps = info.effective_fps
    if fps is not None and fps < MIN_FPS:
        warnings.append(
            f"Low frame rate ({fps:.2f} fps): full-game camera and puck strides expect "
            "~60 fps (59.94/60 fps); lower frame rates reduce effective tracking rate "
            "and increase inter-frame puck displacement."
        )
    if (
        info.r_fps is not None
        and info.avg_fps is not None
        and info.r_fps > 0
        and info.avg_fps > 0
    ):
        rel_diff = abs(info.r_fps - info.avg_fps) / max(info.r_fps, info.avg_fps)
        if rel_diff > VFR_REL_TOL:
            warnings.append(
                f"Variable frame rate detected (r_frame_rate={info.r_fps:.2f} fps vs "
                f"avg_frame_rate={info.avg_fps:.2f} fps): frame-index timing assumes "
                "Constant Frame Rate (CFR); VFR recordings can drift out of sync with the game clock."
            )
    if info.field_order in INTERLACED_FIELD_ORDERS:
        warnings.append(
            f"Interlaced video detected (field_order={info.field_order}): progressive "
            "(60p) capture is recommended to avoid combing artifacts on the puck and jersey numbers."
        )
    if info.pix_fmt and any(tok in info.pix_fmt for tok in HIGH_BIT_DEPTH_TOKENS):
        warnings.append(
            f"High bit-depth / HDR pixel format ({info.pix_fmt}): 8-bit SDR (yuv420p) "
            "is recommended for consistent color balance and hardware decoding."
        )
    return warnings


def check_recording_warnings(
    video: str | Path,
    *,
    timeout: float = 15.0,
) -> tuple[VideoStreamInfo | None, list[str]]:
    """Probe ``video`` and return ``(stream_info, warnings)``."""
    info = probe_video_stream(video, timeout=timeout)
    if info is None:
        return None, []
    return info, check_video_stream(info)


def emit_recording_warnings(
    video: str | Path,
    *,
    prefix: str = "[preflight]",
    stream=None,
    timeout: float = 15.0,
) -> list[str]:
    """Probe ``video`` and print any recording-setting warnings to ``stream``.

    Honors ``DEEPHOCKEYVISION_SKIP_RECORDING_PREFLIGHT=1`` so parent callers
    that already ran the check can suppress duplicate output in child commands.
    """
    if os.environ.get(SKIP_PREFLIGHT_ENV, "").strip().lower() in ("1", "true", "yes"):
        return []
    _info, warnings = check_recording_warnings(video, timeout=timeout)
    if not warnings:
        return []
    out = sys.stdout if stream is None else stream
    name = Path(video).name
    print(
        f"{prefix} WARNING: recording settings may reduce tracking quality ({name}):",
        file=out,
    )
    for item in warnings:
        print(f"  - {item}", file=out)
    print(
        "  (Recommended: fullscreen 16:9, 1920x1080 or 1280x720, 59.94/60 fps "
        "progressive CFR H.264, 8-bit SDR.)",
        file=out,
    )
    return warnings
