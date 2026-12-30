"""Path helpers and knobs for the player-XY area."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from deephockeyvision.alignment.temporal import config as t_config

PLAYERXY_DIRNAME = "playerxy"
XY_LABELS_VERSION = "xy_labels_v001"
PRODUCTION_XY_VERSION = "v003"
ROLLBACK_XY_VERSION = "v002"
PLAYERXY_V002_SHA256 = "cea21059a0bf9782dae0141ee68ce857ce499b0983fe554e4a03c315642671fa"

DEFAULT_PLAYERXY_V003: bool = True
_PLAYERXY_V003_ENV = "HOCKEYVISION_PLAYERXY_V003"


def playerxy_v003_enabled(environ=os.environ) -> bool:
    raw = environ.get(_PLAYERXY_V003_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_PLAYERXY_V003)


def active_xy_version(environ=os.environ) -> str:
    return PRODUCTION_XY_VERSION if playerxy_v003_enabled(environ) else ROLLBACK_XY_VERSION


def production_xy_checkpoint(
    season_start: int = t_config.DEFAULT_SEASON_START,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
) -> Path:
    """The production player-XY refinement checkpoint (``v003``), one file for
    every season and for both orchestrators.

    ``v003`` (promoted 2026-12-20) adds 14 closed-form 3D pinhole camera-geometry
    scalars recovered from the ground homography, fixes horizontal-flip scalar
    symmetry, and retrains across multi-season RT-DETRv2-R50 solved-camera clips.
    ``HOCKEYVISION_PLAYERXY_V003=0`` selects ``v002`` for rollback.

    The copy committed under ``data/production_models/playerxy/`` wins, so
    every season and every machine resolves the same bytes; the training run
    directory is the fallback. ``v002`` and ``v001`` stay in the repo as
    rollbacks.
    """
    from deephockeyvision.model_registry import path as model_path

    version = active_xy_version()
    candidates = [
        model_path(f"{PLAYERXY_DIRNAME}/{version}.pt"),
        playerxy_intermediate_dir(t_config.DEFAULT_SEASON_START, base_directory) / "runs" / "v002_solverlabels" / "best.pt",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def playerxy_intermediate_dir(
    season_start: int = t_config.DEFAULT_SEASON_START,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
) -> Path:
    return (
        t_config.fullseason_dir(season_start, base_directory)
        / t_config.INTERMEDIATE_DIRNAME
        / PLAYERXY_DIRNAME
    )


def xy_labels_dir(
    season_start: int = t_config.DEFAULT_SEASON_START,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
) -> Path:
    return playerxy_intermediate_dir(season_start, base_directory) / XY_LABELS_VERSION


@dataclass(frozen=True)
class XyLabelConfig:
    """Knobs for turning factory matches into per-detection XY training records."""

    anchor_tolerance_sec: float = 0.025  # label_factory's nearest-frame rule
    # Tracker-contamination guard. Generous: measured near-board occlusion errors
    # reach ~15 ft (a torso-cut bbox at the near boards), so 15 ft truncated the
    # headline stratum; contamination typically blows up far beyond 20 ft.
    sanity_cap_in: float = 240.0
    min_bbox_height_px: float = 12.0  # degenerate boxes carry no signal
    refined_delta_min_confidence: str = "MEDIUM"
