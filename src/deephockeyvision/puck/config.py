"""Path helpers and shared constants for the puck area."""

from __future__ import annotations

from pathlib import Path

from deephockeyvision.alignment.temporal import config as t_config

PUCK_DIRNAME = "puck"
MINING_LABELS_VERSION = "labels_v001"

PUCK_DIAMETER_IN = 3.0
PUCK_PROMPT = "puck"

# Speed bands: possession/pass/shot.
INCHES_PER_SEC_PER_MPH = 17.6
CARRY_MAX_MPH = 10.0
PASS_MAX_MPH = 45.0

# Default corpus roots (the large high-quality Stage 2 run + its SAM sidecars).
DEFAULT_SAM_ROOT_DIRNAME = "sam3_1_text_stage2_high_v004_prompt_v005"

# Puck reference guidance (mined labels, gold hints) is only as trustworthy as the temporal
# alignment behind it: the projected reference puck is placed at `best_delta_sec`. A LOW /
# boundary-pinned fit (e.g. 2025020439_453, whose best_delta sat on the ±2s search edge and
# scored a single frame) puts the reference puck seconds off the real one, poisoning labels. So
# only trust an alignment's delta when its confidence clears this bar.
PUCK_MIN_ALIGNMENT_CONFIDENCE = "HIGH"
_ALIGNMENT_CONFIDENCE_RANK = {"REJECT": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3}


def confident_alignment_delta(
    result: dict,
    *,
    min_confidence: str = PUCK_MIN_ALIGNMENT_CONFIDENCE,
) -> tuple[float | None, str]:
    """Return ``(best_delta_sec, "ok")`` only when the alignment is confident enough.

    ``result`` is a parsed ``alignment_result.json``. On a missing delta or a
    below-bar confidence, return ``(None, reason)`` so callers can skip the clip
    rather than seed puck data from a bad temporal offset.
    """
    delta = result.get("best_delta_sec")
    if delta is None:
        return None, "no_best_delta"
    confidence = str(result.get("confidence") or "").upper()
    floor = _ALIGNMENT_CONFIDENCE_RANK.get(min_confidence.upper(), _ALIGNMENT_CONFIDENCE_RANK["HIGH"])
    if _ALIGNMENT_CONFIDENCE_RANK.get(confidence, 0) < floor:
        return None, f"alignment_confidence_{confidence or 'UNKNOWN'}_below_{min_confidence.upper()}"
    return float(delta), "ok"


def default_sam_root(
    season_start: int = t_config.DEFAULT_SEASON_START,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
) -> Path:
    return t_config.temporal_intermediate_dir(season_start, base_directory) / DEFAULT_SAM_ROOT_DIRNAME


def puck_intermediate_dir(
    season_start: int = t_config.DEFAULT_SEASON_START,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
) -> Path:
    return (
        t_config.fullseason_dir(season_start, base_directory)
        / t_config.INTERMEDIATE_DIRNAME
        / PUCK_DIRNAME
    )


def mining_labels_dir(
    season_start: int = t_config.DEFAULT_SEASON_START,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
) -> Path:
    return puck_intermediate_dir(season_start, base_directory) / MINING_LABELS_VERSION


def speed_band(speed_in_s: float) -> str:
    mph = speed_in_s / INCHES_PER_SEC_PER_MPH
    if mph < CARRY_MAX_MPH:
        return "carry"
    if mph < PASS_MAX_MPH:
        return "pass"
    return "shot"
