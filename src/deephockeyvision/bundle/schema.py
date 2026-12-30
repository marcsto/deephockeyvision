"""The bundle's table schema: column names and Arrow types.

Shared by the exporter and the validator, which must not import pipeline code.
Bump ``SCHEMA_VERSION`` with every change: minor for added columns or files,
major for a renamed, removed or reinterpreted column.
"""

from __future__ import annotations

SCHEMA_VERSION = "0.6.0"  # adds lateral_dy_ft and OZ counts to shots.parquet

TIME_COLUMNS = {
    "video_time_sec": "float64", "period": "int8", "game_time_sec": "float64",
    "period_clock_remaining_sec": "float32",
}

COLUMNS = {
    "players": {
        "segment": "int16", "frame_index": "int32", "video_time_sec": "float64",
        "period": "int8", "game_time_sec": "float64", "period_clock_remaining_sec": "float32",
        "track_uid": "int64", "team_side": "string", "player_id": "int64",
        "x_ft": "float32", "y_ft": "float32", "vx_ft_s": "float32", "vy_ft_s": "float32",
        "speed_ft_s": "float32", "position_sd_ft": "float32",
        "interpolated": "bool_", "ambiguous": "bool_", "at_frame_edge": "bool_",
        "bbox_x0": "float32", "bbox_y0": "float32", "bbox_x1": "float32", "bbox_y1": "float32",
    },
    "tracks": {
        "track_uid": "int64", "segment": "int16", "track_id": "int32",
        "start_frame": "int32", "end_frame": "int32", "role": "string", "team_side": "string",
        "player_id": "int64", "name": "string", "sweater": "int16", "is_goalie": "bool_",
        "identity_confidence": "float32", "identity_coverage": "float32", "identity_purity": "float32",
    },
    "puck": {
        "segment": "int16", "frame_index": "int32", "video_time_sec": "float64",
        "period": "int8", "game_time_sec": "float64", "period_clock_remaining_sec": "float32",
        "state": "string", "x_ft": "float32", "y_ft": "float32",
        "z_ft": "float32",
        "vx_ft_s": "float32", "vy_ft_s": "float32", "position_sd_ft": "float32",
        "detector_score": "float32", "inferred_prob": "float32", "inferred_source": "string",
    },
    "ownership": {
        "segment": "int16", "frame_index": "int32", **TIME_COLUMNS,
        "non_broadcast": "bool_", "control_head": "bool_",
        "owner_entity_id": "string", "owner_player_id": "int64", "owner_prob": "float32",
        "control_entity_id": "string", "control_player_id": "int64", "control_prob": "float32",
        "turnover_prob": "float32",
    },
    "passes": {
        "pass_id": "string", "segment": "int16", "period": "int8", "game_time_sec": "float64",
        "video_time_sec": "float64", "receive_video_sec": "float64",
        "team_side": "string", "strength": "string",
        "passer_entity_id": "string", "passer_id": "int64",
        "receiver_entity_id": "string", "receiver_id": "int64",
        "origin_x_ft": "float32", "origin_y_ft": "float32", "dest_x_ft": "float32", "dest_y_ft": "float32",
        "origin_zone": "string", "dest_zone": "string", "dist_ft": "float32",
        "flight_s": "float32", "speed_mph": "float32", "receiver_hold_s": "float32",
        "forward_dx_ft": "float32", "lateral_dy_ft": "float32",
        "is_breakout": "bool_", "is_zone_entry_pass": "bool_", "is_d_to_d": "bool_",
        "is_oz_pass": "bool_", "crosses_royal_road": "bool_", "is_cross_ice": "bool_",
        "to_slot": "bool_", "is_stretch_pass": "bool_", "is_one_touch_recv": "bool_",
        "confidence": "float32", "decoder": "string",
    },
    "shots": {
        "event_id": "int64", "segment": "int16", "period": "int8", "game_time_sec": "float64",
        "video_time_sec": "float64", "covered": "bool_", "skip_reason": "string",
        "team_side": "string", "situation_code": "string", "shooter_id": "int64",
        "type": "string", "shot_sub_type": "string", "is_goal": "bool_",
        "x_ft": "float32", "y_ft": "float32", "pbp_x_ft": "float32", "pbp_y_ft": "float32",
        "pbp_err_ft": "float32", "delta_pbp_s": "float32",
        "shooter_owner_prob": "float32", "shooter_release_prob": "float32",
        "has_pre_shot_pass": "bool_", "passer_id": "int64", "pass_prob": "float32",
        "pass_origin_x_ft": "float32", "pass_origin_y_ft": "float32", "pass_dist_ft": "float32",
        "lateral_dy_ft": "float32",
        "pass_release_video_sec": "float64", "receive_video_sec": "float64",
        "flight_s": "float32", "hold_time_s": "float32", "hold_time_fallback": "bool_",
        "crosses_royal_road": "bool_", "is_cross_ice": "bool_", "is_one_timer": "bool_",
        "is_one_timer_strict": "bool_", "is_quick_release": "bool_", "release_speed_tier": "string",
        "nearest_def_ft": "float32", "defenders_in_shot_lane": "int16", "n_def_within_6ft": "int16",
        "n_att_in_oz": "int16", "n_def_in_oz": "int16",
        "goalie_tracked": "bool_", "goalie_depth_ft": "float32", "goalie_slide_ft": "float32",
        "goalie_lateral_off_ft": "float32", "goalie_track_source": "string",
    },
    "camera": {
        "segment": "int16", "frame_index": "int32", "video_time_sec": "float64",
        "period": "int8", "game_time_sec": "float64", "period_clock_remaining_sec": "float32",
        "valid": "bool_", "valid_before_smoothing": "bool_", "interpolated": "bool_", "smoothed": "bool_",
        "fov_deg": "float32", "roll_deg": "float32",
        "camera_x_ft": "float32", "camera_y_ft": "float32", "camera_z_ft": "float32",
        "target_x_ft": "float32", "target_y_ft": "float32",
        **{f"h{i}{j}": "float64" for i in range(3) for j in range(3)},
    },
    "events": {
        "event_id": "string", "event_type": "string", "segment": "int16",
        "video_time_sec": "float64", "video_end_sec": "float64",
        "period": "int8", "game_time_sec": "float64", "period_clock_remaining_sec": "float32",
        "team_side": "string", "player_id": "int64", "other_player_id": "int64",
        "kind": "string", "rink_area": "string", "strength": "string",
        "x_ft": "float32", "y_ft": "float32", "status": "string",
        "actor_entity_id": "string", "crossing_source": "string",
    },
}

CLOCK_COLUMNS = dict(TIME_COLUMNS)

PUCK_STATES = ("tracked", "coasted", "inferred")
ROLES = ("player", "official", "off_ice")
TEAM_SIDES = ("home", "away")
EVENT_TYPES = ("zone_entry", "zone_exit", "turnover", "uncertain_transfer", "possession")
RINK_AREAS = ("-x", "neutral", "+x")
JSON_FILES = ("manifest.json", "roster.json", "segments.json", "metrics.json")
PARQUET_FILES = tuple(f"{name}.parquet" for name in COLUMNS) + ("clock.parquet",)

# Old runs in a local dataset remain downloadable with their original digests.
V05_COLUMNS = dict(COLUMNS)
V05_COLUMNS["shots"] = {k: v for k, v in COLUMNS["shots"].items()
                        if k not in ("lateral_dy_ft", "n_att_in_oz", "n_def_in_oz")}
V04_COLUMNS = dict(V05_COLUMNS)
V04_COLUMNS["events"] = {k: v for k, v in COLUMNS["events"].items()
                         if k not in ("actor_entity_id", "crossing_source")}
V03_COLUMNS = {name: cols for name, cols in V04_COLUMNS.items() if name not in ("ownership", "passes", "shots")}
V03_COLUMNS["puck"] = {k: v for k, v in COLUMNS["puck"].items() if k != "z_ft"}


def columns_for(version: str) -> dict:
    if version == "0.3.0":
        return V03_COLUMNS
    if version == "0.4.0":
        return V04_COLUMNS
    if version == "0.5.0":
        return V05_COLUMNS
    if version != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version {version!r}")
    return COLUMNS


def bundle_files(version: str) -> frozenset[str]:
    return frozenset((*JSON_FILES, "clock.parquet", *(f"{k}.parquet" for k in columns_for(version))))
