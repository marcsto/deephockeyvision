"""Location-independent identity for a verified copy of a recorder trim."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

DIRECT_VIDEO_SUFFIXES = frozenset({".mp4", ".mkv", ".mov", ".avi", ".ts", ".m4v"})


def is_direct_video_file(path: str | Path) -> bool:
    """True for direct container video files (not HLS playlists like ``.m3u8``)."""
    return Path(path).suffix.lower() in DIRECT_VIDEO_SUFFIXES


def extract_game_relative_video_suffix(recorded_path: str | Path, game_id: str) -> Path | None:
    """Extract ``<game_id>/.../<filename>`` relative suffix from a cross-machine path."""
    raw = str(recorded_path or "").strip()
    gid = str(game_id or "").strip()
    if not raw or not gid:
        return None
    parts = [p for p in raw.replace("\\", "/").split("/") if p]
    idx = -1
    for i, part in enumerate(parts):
        if part == gid:
            idx = i
    if idx < 0 or idx >= len(parts) - 1:
        return None
    return Path(*parts[idx:])


def resolve_local_video_in_roots(
    recorded_path: str | Path | None,
    game_id: str,
    roots: Sequence[str | Path],
    *,
    fallback_paths: Sequence[str | Path | None] = (),
) -> Path | None:
    """Resolve a local playable video path across candidate recording roots.

    Prefers direct container video files (e.g. ``recording.mp4``) over playlist
    files (e.g. ``.m3u8``), checking:
      1. ``recorded_path`` directly if it exists and is a direct video file;
      2. remapping ``<game_id>/.../<filename>`` from ``recorded_path`` across ``roots``;
      3. any existing direct video file in ``fallback_paths`` (or remapped across ``roots``);
      4. trimmed ``<root>/<game_id>/*/recording.mp4`` (or ``<root>/<game_id>/recording.mp4``);
      5. as a last resort, any existing non-direct file (e.g. ``.m3u8``).
    """
    seen_roots: list[Path] = []
    seen_root_keys: set[str] = set()
    for r in roots:
        if not r:
            continue
        rp = Path(r)
        key = str(rp).lower()
        if key not in seen_root_keys:
            seen_root_keys.add(key)
            seen_roots.append(rp)

    non_direct_fallback: Path | None = None

    def _check_existing(candidate: str | Path | None) -> Path | None:
        nonlocal non_direct_fallback
        if not candidate:
            return None
        p = Path(candidate)
        if not p.exists():
            return None
        if is_direct_video_file(p):
            return p
        if non_direct_fallback is None:
            non_direct_fallback = p
        return None

    direct = _check_existing(recorded_path)
    if direct is not None:
        return direct

    rel = extract_game_relative_video_suffix(recorded_path, game_id) if recorded_path else None
    if rel is not None:
        for root in seen_roots:
            hit = _check_existing(root / rel)
            if hit is not None:
                return hit

    for fb in fallback_paths:
        hit = _check_existing(fb)
        if hit is not None:
            return hit
        if fb:
            fb_rel = extract_game_relative_video_suffix(fb, game_id)
            if fb_rel is not None:
                for root in seen_roots:
                    hit = _check_existing(root / fb_rel)
                    if hit is not None:
                        return hit

    gid = str(game_id or "").strip()
    if gid:
        for root in seen_roots:
            gdir = root / gid
            if not gdir.is_dir():
                continue
            for cand in sorted(gdir.glob("*/recording.mp4")):
                if cand.is_file():
                    return cand
            top = gdir / "recording.mp4"
            if top.is_file():
                return top

    return non_direct_fallback


def trim_reference(video: str | Path) -> dict | None:
    path = Path(video)
    if path.name != "recording.mp4":
        return None
    try:
        receipt = json.loads(path.with_name("trim-media.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    record = receipt["files"][path.name]
    stat = path.stat()
    if (receipt.get("schema") != 1 or not re.fullmatch(r"\d+", receipt["game_id"])
            or not re.fullmatch(r"[0-9a-f]{32}", receipt["version"])
            or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"])
            or path.is_symlink() or record["size"] != stat.st_size
            or receipt["video_mtime_ns"] != stat.st_mtime_ns):
        raise ValueError(f"Invalid or changed recorder trim: {path}")
    return {"game_id": receipt["game_id"], "trim_version": receipt["version"],
            "size": record["size"], "sha256": record["sha256"]}


def matches_trim(video: Path, expected: dict) -> bool:
    try:
        return trim_reference(video) == expected
    except (OSError, ValueError, TypeError, KeyError):
        return False
