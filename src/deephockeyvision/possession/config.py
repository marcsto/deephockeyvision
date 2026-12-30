"""Paths, vocabulary, and shared constants for possession.

The vocabulary here is the **label contract**: five states, a
reason enum on ``unknown``, and an event layer whose times are *intervals*
(10 Hz undersamples contacts, so no manual or mined event claims a frame-exact
instant).
"""

from __future__ import annotations

import json
from pathlib import Path

from deephockeyvision.alignment.temporal import config as t_config

POSSESSION_DIRNAME = "possession"
LABELS_VERSION = "possession_labels_v001"

# --- vocabulary --------------------------------------------------------------
CONTROLLED = "controlled"
IN_FLIGHT = "in_flight"
LOOSE = "loose"
CONTESTED = "contested"
UNKNOWN = "unknown"
STATES = (CONTROLLED, IN_FLIGHT, LOOSE, CONTESTED, UNKNOWN)

# unknown is never a single bucket: the reasons carry different training masks
# and different stats treatment.
UNKNOWN_REASONS = ("puck_dropout", "dead_play", "window_censored", "ambiguous")

# Manual event layer. release/reception/takeover are *derivable* from span
# boundaries, so a human only marks what boundaries cannot say:
# sub-dwell contacts, and how a control ended.
EVENT_TYPES = ("touch",)
ACTION_KINDS = ("pass", "shot", "clear", "mishandle", "unknown")

MIN_DWELL_SEC = 0.4  # below this a contact is a touch event, not controlled
STEP_SEC = 1.0 / t_config.GRID_RATE_HZ
DEFAULT_EVENT_HALF_SUPPORT_SEC = 0.05  # half a grid step either side

# Pooled puck-feed lag: the joint fit over the corpus (puck_lag_pooled.json,
# 8.83 ms). Used when a clip has no MEDIUM/HIGH per-clip sidecar; this is
# the default policy, not a measurement.
POOLED_LAG_SEC = 0.00883


def possession_intermediate_dir(
    season_start: int = t_config.DEFAULT_SEASON_START,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
) -> Path:
    return (
        t_config.fullseason_dir(season_start, base_directory)
        / t_config.INTERMEDIATE_DIRNAME
        / POSSESSION_DIRNAME
    )


def labels_store_path(
    season_start: int = t_config.DEFAULT_SEASON_START,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
    version: str = LABELS_VERSION,
) -> Path:
    return possession_intermediate_dir(season_start, base_directory) / version / "labels.json"


def pooled_lag_sec(
    season_start: int = t_config.DEFAULT_SEASON_START,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
) -> float:
    """Pooled corpus puck lag from the fitted sidecar, else the constant."""
    path = (
        t_config.temporal_intermediate_dir(season_start, base_directory)
        / "puck_lag"
        / "puck_lag_pooled.json"
    )
    try:
        with open(path, encoding="utf-8") as fh:
            return float(json.load(fh)["pooled_lag_ms"]) / 1000.0
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return POOLED_LAG_SEC
