"""Configuration and path helpers for temporal alignment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from deephockeyvision import settings

# The data root every stage reads and writes under (deephockeyvision.settings:
# HOCKEYVISION_DATA_ROOT, the settings file, or the default). Commands still
# take --base-directory.
DEFAULT_BASE_DIRECTORY = Path(settings.get("data_root"))
DEFAULT_SEASON_START = 2024
FULLSEASON_DIRNAME = "fullseason"
INTERMEDIATE_DIRNAME = "intermediate"
TEMPORAL_ALIGNMENT_DIRNAME = "temporal_alignment"
ALIGNMENT_RESULTS_DIRNAME = "alignment_results"

PLAY_BY_PLAY_DIRNAME = "play_by_play"
GOALS_RAW_DATA_DIRNAME = "goals_raw_data"
GOAL_VIDEOS_DIRNAME = "goal_videos"

RINK_LENGTH_INCHES = 2400.0
RINK_WIDTH_INCHES = 1020.0
RINK_CORNER_RADIUS_INCHES = 336.0
RINK_CENTER_LINE_X_INCHES = 1200.0
RINK_CENTER_LINE_WIDTH_INCHES = 12.0
RINK_BLUE_LINE_X_INCHES = (900.0, 1500.0)
RINK_BLUE_LINE_WIDTH_INCHES = 12.0
RINK_GOAL_LINE_X_INCHES = (132.0, 2268.0)
RINK_GOAL_LINE_WIDTH_INCHES = 2.0
RINK_KICKPLATE_HEIGHT_INCHES = 8.0
# Dasher-board height above the ice. The lower boards are opaque (the safety glass
# above them is see-through), so from an elevated broadcast camera the near boards
# occlude the strip of near ice between their base and their top rail: the visible
# near-ice boundary is the projection of the board *top* edge, at this height.
RINK_BOARD_HEIGHT_INCHES = 42.0
RINK_CENTER_FACE_OFF_SPOT_RADIUS_INCHES = 6.0
RINK_FACE_OFF_SPOT_RADIUS_INCHES = 12.0
RINK_FACE_OFF_CIRCLE_RADIUS_INCHES = 180.0
RINK_FACE_OFF_CIRCLE_LINE_WIDTH_INCHES = 2.0
RINK_NET_WIDTH_INCHES = 72.0
RINK_NET_DEPTH_INCHES = 40.0
RINK_CREASE_RADIUS_INCHES = 72.0
RINK_CREASE_WIDTH_INCHES = 96.0
RINK_CREASE_SIDE_DEPTH_INCHES = 54.0
RINK_CREASE_NOTCH_OFFSET_INCHES = 48.0
RINK_CREASE_NOTCH_LENGTH_INCHES = 6.0
RINK_CREASE_LINE_WIDTH_INCHES = 2.0
GRID_RATE_HZ = 10.0


def rink_geometry() -> dict:
    """Return NHL rink geometry in this project's top-left inch coordinate system."""
    center_y = RINK_WIDTH_INCHES / 2.0
    return {
        "length": RINK_LENGTH_INCHES,
        "width": RINK_WIDTH_INCHES,
        "corner_radius": RINK_CORNER_RADIUS_INCHES,
        "center_line_x": RINK_CENTER_LINE_X_INCHES,
        "center_line_width": RINK_CENTER_LINE_WIDTH_INCHES,
        "blue_line_x": list(RINK_BLUE_LINE_X_INCHES),
        "blue_line_width": RINK_BLUE_LINE_WIDTH_INCHES,
        "goal_line_x": list(RINK_GOAL_LINE_X_INCHES),
        "goal_line_width": RINK_GOAL_LINE_WIDTH_INCHES,
        "kickplate_height": RINK_KICKPLATE_HEIGHT_INCHES,
        "board_height": RINK_BOARD_HEIGHT_INCHES,
        "goals": [
            {
                "side": "left",
                "line_x": RINK_GOAL_LINE_X_INCHES[0],
                "center_y": center_y,
                "width": RINK_NET_WIDTH_INCHES,
                "depth": RINK_NET_DEPTH_INCHES,
            },
            {
                "side": "right",
                "line_x": RINK_GOAL_LINE_X_INCHES[1],
                "center_y": center_y,
                "width": RINK_NET_WIDTH_INCHES,
                "depth": RINK_NET_DEPTH_INCHES,
            },
        ],
        "crease": {
            "radius": RINK_CREASE_RADIUS_INCHES,
            "width": RINK_CREASE_WIDTH_INCHES,
            "side_depth": RINK_CREASE_SIDE_DEPTH_INCHES,
            "notch_offset": RINK_CREASE_NOTCH_OFFSET_INCHES,
            "notch_length": RINK_CREASE_NOTCH_LENGTH_INCHES,
            "line_width": RINK_CREASE_LINE_WIDTH_INCHES,
        },
        "faceoff": {
            "center": {
                "x": RINK_LENGTH_INCHES / 2.0,
                "y": center_y,
                "spot_radius": RINK_CENTER_FACE_OFF_SPOT_RADIUS_INCHES,
                "circle_radius": RINK_FACE_OFF_CIRCLE_RADIUS_INCHES,
                "circle_line_width": RINK_FACE_OFF_CIRCLE_LINE_WIDTH_INCHES,
            },
            "neutral_spots": [
                {"x": 960.0, "y": 246.0},
                {"x": 960.0, "y": 774.0},
                {"x": 1440.0, "y": 246.0},
                {"x": 1440.0, "y": 774.0},
            ],
            "end_circles": [
                {"x": 372.0, "y": 246.0},
                {"x": 372.0, "y": 774.0},
                {"x": 2028.0, "y": 246.0},
                {"x": 2028.0, "y": 774.0},
            ],
            "spot_radius": RINK_FACE_OFF_SPOT_RADIUS_INCHES,
            "circle_radius": RINK_FACE_OFF_CIRCLE_RADIUS_INCHES,
            "circle_line_width": RINK_FACE_OFF_CIRCLE_LINE_WIDTH_INCHES,
        },
    }


def season_label(season_start: int) -> str:
    return f"{season_start}-{season_start + 1}"


def fullseason_dir(
    season_start: int = DEFAULT_SEASON_START,
    base_directory: str | Path = DEFAULT_BASE_DIRECTORY,
) -> Path:
    return Path(base_directory) / season_label(season_start) / FULLSEASON_DIRNAME


def play_by_play_dir(season_start: int, base_directory: str | Path = DEFAULT_BASE_DIRECTORY) -> Path:
    return fullseason_dir(season_start, base_directory) / PLAY_BY_PLAY_DIRNAME


def goals_raw_data_dir(season_start: int, base_directory: str | Path = DEFAULT_BASE_DIRECTORY) -> Path:
    return fullseason_dir(season_start, base_directory) / GOALS_RAW_DATA_DIRNAME


def goal_videos_dir(season_start: int, base_directory: str | Path = DEFAULT_BASE_DIRECTORY) -> Path:
    return fullseason_dir(season_start, base_directory) / GOAL_VIDEOS_DIRNAME


def temporal_intermediate_dir(
    season_start: int,
    base_directory: str | Path = DEFAULT_BASE_DIRECTORY,
) -> Path:
    return (
        fullseason_dir(season_start, base_directory)
        / INTERMEDIATE_DIRNAME
        / TEMPORAL_ALIGNMENT_DIRNAME
    )


def alignment_results_dir(
    season_start: int,
    base_directory: str | Path = DEFAULT_BASE_DIRECTORY,
) -> Path:
    return fullseason_dir(season_start, base_directory) / ALIGNMENT_RESULTS_DIRNAME


def clip_output_dir(
    clip_id: str,
    season_start: int,
    base_directory: str | Path = DEFAULT_BASE_DIRECTORY,
) -> Path:
    return alignment_results_dir(season_start, base_directory) / clip_id


def intermediate_path(
    season_start: int,
    category: str,
    clip_id: str,
    *,
    suffix: str = ".json",
    base_directory: str | Path = DEFAULT_BASE_DIRECTORY,
) -> Path:
    return temporal_intermediate_dir(season_start, base_directory) / category / f"{clip_id}{suffix}"


@dataclass(frozen=True)
class SearchConfig:
    search_radius_sec: float = 2.0
    coarse_step_sec: float = 0.05
    fine_radius_sec: float = 0.15
    fine_step_sec: float = 0.01
    top_k: int = 3


@dataclass(frozen=True)
class AssignmentConfig:
    match_sigma_px: float = 40.0
    match_cap_px: float = 180.0
    false_positive_cost: float = 2.0
    missed_visible_cost: float = 2.0
    missed_near_cost: float = 1.0
    missed_outside_cost: float = 0.05
    visibility_margin_px: float = 50.0
    large_cost: float = 1_000_000.0
