"""Machine settings: where data and recordings live on this computer.

Each setting comes from, in order: its environment variable, the settings
file, and the built-in default. The settings file is JSON with any of the
keys below; ``DEEPHOCKEYVISION_SETTINGS`` names it, else
``deephockeyvision.settings.json`` at the root of a source checkout is used
when it exists.

- ``data_root`` (``HOCKEYVISION_DATA_ROOT``): the folder every stage reads
  and writes under; commands still take ``--base-directory``. Default:
  ``~/DeepHockeyVision``.
- ``video_roots`` (``HOCKEYVISION_VIDEO_ROOTS``, folders joined with the OS
  path separator): where full-game recordings are looked up, in order.
  Default: none.
- ``live_recording_roots`` (``HOCKEYVISION_LIVE_RECORDING_ROOTS``, folders
  joined with the OS path separator): where a recording that is still being
  written is found, as ``<root>/<game id>/`` holding an HLS playlist and its
  clock database. Only the game page for a game in progress looks here; the
  production run never does. Default: none.
- ``legacy_team_model`` (``HOCKEYVISION_LEGACY_TEAM_MODEL``): the legacy
  player-type TFLite model, used only by the ``--legacy-team-classify``
  rollback; it is not distributed. Default: ``player_type_classifier5.tflite``.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

SETTINGS_ENV = "DEEPHOCKEYVISION_SETTINGS"
CHECKOUT_FILE = Path(__file__).resolve().parents[2] / "deephockeyvision.settings.json"

DEFAULTS: dict[str, Any] = {
    "data_root": str(Path.home() / "DeepHockeyVision"),
    "video_roots": [],
    "live_recording_roots": [],
    "legacy_team_model": "player_type_classifier5.tflite",
}
ENV_VARS = {
    "data_root": "HOCKEYVISION_DATA_ROOT",
    "video_roots": "HOCKEYVISION_VIDEO_ROOTS",
    "live_recording_roots": "HOCKEYVISION_LIVE_RECORDING_ROOTS",
    "legacy_team_model": "HOCKEYVISION_LEGACY_TEAM_MODEL",
}
_LIST_SETTINGS = {"video_roots", "live_recording_roots"}


def settings_file(environ=os.environ) -> Path | None:
    named = environ.get(SETTINGS_ENV)
    if named:
        return Path(named)
    return CHECKOUT_FILE if CHECKOUT_FILE.is_file() else None


@lru_cache(maxsize=None)
def _read(path: str) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    unknown = sorted(set(data) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"{path}: unknown settings {unknown} (known: {sorted(DEFAULTS)})")
    return data


def get(name: str, environ=os.environ) -> Any:
    """The setting ``name``: environment variable, else settings file, else default."""
    if name not in DEFAULTS:
        raise KeyError(f"unknown setting {name!r} (known: {sorted(DEFAULTS)})")
    value = environ.get(ENV_VARS[name])
    if value:
        if name in _LIST_SETTINGS:
            return [p for p in value.split(os.pathsep) if p.strip()]
        return value
    path = settings_file(environ)
    if path is not None:
        data = _read(str(path))
        if name in data:
            return data[name]
    return DEFAULTS[name]
