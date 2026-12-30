"""Lightweight data models shared by temporal alignment modules."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


def parse_clip_id(clip_id: str) -> tuple[str, str]:
    parts = clip_id.split("_", 1)
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise ValueError(f"Expected clip id '<game_id>_<event_id>', got {clip_id!r}")
    if len(parts[0]) != 10:
        raise ValueError(f"Expected a 10-digit game id in {clip_id!r}")
    return parts[0], parts[1]


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, data: Any) -> None:
    """Write JSON atomically: readers never observe a half-written file.

    Opening the destination for writing truncates it first, so an interrupted
    corpus job used to leave files that exist but do not parse -- and a resume
    that skips on existence alone would then treat them as complete. Writing to
    a sibling temp file and replacing keeps the destination either the old
    content or the new one.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if is_dataclass(data):
        data = asdict(data)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
