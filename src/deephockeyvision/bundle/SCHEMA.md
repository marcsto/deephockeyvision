# DeepHockeyVision Game Bundle Schema (`0.6.0`)

This document is the complete data dictionary for DeepHockeyVision portable game
bundles (schema `0.6.0`) and the Hugging Face dataset catalog files
(`catalog.json`, `verification.json`).

Each processed NHL game run lives in an immutable directory:

```text
games/<game_id>/runs/<run_id>/
  manifest.json      Provenance, versions, models, input specs, coverage, warnings, SHA-256 digests
  roster.json        Teams, dressed players, period definitions and attack directions
  segments.json      Contiguous live-play video stretches, clock spans and per-segment coverage
  metrics.json       Pre-aggregated game summaries (zone time, possession, entries, exits)
  clock.parquet      Broadcast game-clock OCR readings mapping video time to game time
  camera.parquet     Per-frame broadcast camera validity, 3D pose and image <- rink homography
  players.parquet    Per-track, per-frame ice positions, velocities, flags and pixel boxes (~15 Hz)
  tracks.parquet     Track-level identity, role, team side, sweater number and confidence
  puck.parquet       Puck 2D/3D positions separated by tracked, coasted and inferred states
  ownership.parquet  10 Hz puck ownership, control and turnover probability predictions
  passes.parquet     All-play decoded completed passes with geometry and tactical flags
  shots.parquet      All NHL shot attempts with tracking coords, pre-shot pass, defense and goalie context
  events.parquet     Unified event log (zone entries, zone exits, turnovers, possession runs)
```

---

## Core Conventions

### Coordinate System (`nhl_feet_centre_v1`)

All rink positions are in **feet from centre ice** on the standard NHL
play-by-play axes:

- **`x_ft`**: along the rink, `-100.0` to `+100.0`. Positive `+x` is the
  right-hand end as the main broadcast camera sees it. Blue lines are at
  `x = -25.0` and `x = +25.0`; goal lines are at `x = -89.0` and `x = +89.0`.
- **`y_ft`**: across the rink, `-42.5` to `+42.5`. Positive `+y` is the far
  boards from the main broadcast camera.
- **`z_ft`**: height above the ice surface in feet (`>= 0`).
- **Not attack-normalized:** Coordinates remain in the physical broadcast rink
  frame across all periods. Join `roster.json["periods"]` (`home_attacks` /
  `away_attacks` = `"+x"` or `"-x"`) to flip into an attacking-right view.
- **Bounds:** Player and puck rows outside `|x_ft| <= 130.0` or
  `|y_ft| <= 80.0` are rejected (tracks slightly beyond the boards can exist
  near benches or camera boundaries).

### Time Axes and Null Semantics

- **`video_time_sec`**: seconds from the start of the processed broadcast
  recording. Monotonic within each segment and track.
- **`period`**: integer period number (`1`, `2`, `3`, `4` = OT, etc.).
- **`game_time_sec`**: cumulative elapsed game clock in seconds since the
  opening face-off (e.g., Period 1 is `0..1200`, Period 2 is `1200..2400`,
  Period 3 is `2400..3600`, regular-season OT is `3600..3900`).
- **`period_clock_remaining_sec`**: countdown seconds remaining on the period
  clock (`1200..0` in regulation).
- **Nulls:** Whenever the broadcast clock was unreadable, `period`,
  `game_time_sec`, and `period_clock_remaining_sec` are all `null` together.
  Missing estimates are always `null`, never `0`.

### Sampling Rates, Row Groups, and Join Keys

- **Sampling rates:**
  - `camera.parquet` and `players.parquet`: native stride (typically stride 4 on
    60 fps video, i.e., ~15 Hz).
  - `puck.parquet`: tracker frames (`tracked` / `coasted`, typically 30 Hz) plus
    `inferred` fills (~10 Hz) on frames the tracker left silent.
  - `ownership.parquet`: 10 Hz lattice.
- **HTTP Range streaming:** `players.parquet`, `puck.parquet`, and
  `ownership.parquet` are written with **one Zstd-compressed Parquet row group
  per segment**, allowing web and Python clients to read a single segment
  without downloading the full file.
- **Primary join keys:**
  - `players.parquet` ↔ `tracks.parquet` on `track_uid` (globally unique within
    the game: `segment * 1_000_000 + track_id`).
  - `player_id` / `owner_player_id` / `passer_id` / `receiver_id` /
    `shooter_id` ↔ `roster.json["players"][*]["player_id"]` (official NHL
    integer player ID, `null` when unnamed).
  - `*_entity_id` columns hold the string form of the NHL `player_id` when
    identified, or a segment-local anonymous track key (e.g., `trk15_29`) when
    unidentified. Never treat a non-numeric `*_entity_id` as an NHL ID.
  - Cross-table frame alignment: join on `(segment, frame_index)` for exact
    frame matches, or align by `video_time_sec` within the same `segment`.

### Important Analysis Caveats

- **Independent pass decoders:** `passes.parquet` (all-play decoder) and
  `shots.parquet` (`has_pre_shot_pass`, shot-specific decoder) are decoded
  independently. Do not add them together when counting total passes.
- **Tracked vs. inferred puck:** `puck.parquet` keeps hidden/occluded puck
  estimates strictly separated (`state = "inferred"`) from visual tracker
  observations (`state = "tracked"` or `"coasted"`).
- **Uncovered shots:** `shots.parquet` includes every NHL play-by-play shot
  attempt. Attempts outside covered broadcast segments have `covered = false`,
  a `skip_reason`, NHL PBP coordinates/clock, and `null` tracking fields.
- **Non-broadcast frames:** On replays, close-ups, or cutaways,
  `camera.parquet` has `valid = false` and `ownership.parquet` has
  `non_broadcast = true` with `null` ownership/control predictions.

---

## Parquet Tables

### 1. `players.parquet`

One row per tracked person per processed frame (~15 Hz, 1 row group per
segment). Contains on-ice players, officials, and off-ice detections that have
valid rink coordinates; join `tracks.parquet` on `track_uid` to filter by
`role == "player"` or inspect identity metadata.

| Column | Arrow Type | Units / Values | Nullable | Description |
| --- | --- | --- | --- | --- |
| `segment` | `int16` | `>= 0` | No | Processed live-play segment index (`segments.json`). |
| `frame_index` | `int32` | `>= 0` | No | 0-based video frame index in the source recording. |
| `video_time_sec` | `float64` | seconds | No | Recording timestamp of the frame. |
| `period` | `int8` | `1, 2, 3, ...` | Yes | Period number from broadcast clock; `null` if clock unreadable. |
| `game_time_sec` | `float64` | seconds | Yes | Cumulative elapsed game clock; `null` if clock unreadable. |
| `period_clock_remaining_sec` | `float32` | seconds | Yes | Time remaining in period; `null` if clock unreadable. |
| `track_uid` | `int64` | `seg*1e6 + tid` | No | Game-unique track key joining to `tracks.parquet`. |
| `team_side` | `string` | `home`, `away` | Yes | Team assignment (`null` for officials or unresolved tracks). |
| `player_id` | `int64` | NHL ID | Yes | Identified NHL player ID joining to `roster.json`; `null` if unnamed. |
| `x_ft` | `float32` | feet `[-130, 130]` | No | Ice x-coordinate (along rink from centre ice). |
| `y_ft` | `float32` | feet `[-80, 80]` | No | Ice y-coordinate (across rink from centre ice). |
| `vx_ft_s` | `float32` | ft/s | Yes | Smoothed x-velocity along the rink. |
| `vy_ft_s` | `float32` | ft/s | Yes | Smoothed y-velocity across the rink. |
| `speed_ft_s` | `float32` | ft/s (`>= 0`) | Yes | Planar skating speed `sqrt(vx^2 + vy^2)`. |
| `position_sd_ft` | `float32` | feet (`>= 0`) | Yes | Estimated 1-sigma positional uncertainty from tracker/projection. |
| `interpolated` | `bool` | `true`/`false` | No | `true` if position was gap-interpolated rather than directly detected. |
| `ambiguous` | `bool` | `true`/`false` | No | `true` if detection had overlapping/crowded track association ambiguity. |
| `at_frame_edge` | `bool` | `true`/`false` | No | `true` if the person bounding box touches the broadcast frame boundary. |
| `bbox_x0` | `float32` | pixels | Yes | Detector box left x in `manifest.input.processing_frame_size` coords; `null` on interpolated frames. |
| `bbox_y0` | `float32` | pixels | Yes | Detector box top y in processing pixels; `null` on interpolated frames. |
| `bbox_x1` | `float32` | pixels | Yes | Detector box right x in processing pixels; `null` on interpolated frames. |
| `bbox_y1` | `float32` | pixels | Yes | Detector box bottom y in processing pixels; `null` on interpolated frames. |

---

### 2. `tracks.parquet`

One row per person track in the game. Join to `players.parquet` on `track_uid`.

| Column | Arrow Type | Units / Values | Nullable | Description |
| --- | --- | --- | --- | --- |
| `track_uid` | `int64` | unique | No | Primary key (`segment * 1_000_000 + track_id`). |
| `segment` | `int16` | `>= 0` | No | Segment index containing this track. |
| `track_id` | `int32` | `>= 0` | No | Segment-local ByteTrack track ID. |
| `start_frame` | `int32` | `>= 0` | No | First video `frame_index` of the track. |
| `end_frame` | `int32` | `>= 0` | No | Last video `frame_index` of the track. |
| `role` | `string` | `player`, `official`, `off_ice` | Yes | Track classification from the role classifier. |
| `team_side` | `string` | `home`, `away` | Yes | Resolved team side (`null` for officials/off-ice/unknown). |
| `player_id` | `int64` | NHL ID | Yes | Assigned NHL player ID joining to `roster.json`; `null` if unnamed. |
| `name` | `string` | text | Yes | Assigned player display name; `null` if unnamed. |
| `sweater` | `int16` | `1..99` | Yes | Assigned jersey number; `null` if unnamed. |
| `is_goalie` | `bool` | `true`/`false` | Yes | Whether the assigned player is a goaltender; `null` if unnamed. |
| `identity_confidence` | `float32` | `[0, 1]` | Yes | Assignment model confidence for the track-to-player match. |
| `identity_coverage` | `float32` | `[0, 1]` | Yes | Fraction of the track's frames matched during identity join. |
| `identity_purity` | `float32` | `[0, 1]` | Yes | Dominant-identity agreement share across the track's tracklets. |

---

### 3. `puck.parquet`

One row per `(segment, frame_index)` with a puck estimate (1 row group per
segment). Visual tracker frames (`tracked`, `coasted`) take precedence;
`inferred` rows fill frames where the tracker had no estimate.

| Column | Arrow Type | Units / Values | Nullable | Description |
| --- | --- | --- | --- | --- |
| `segment` | `int16` | `>= 0` | No | Segment index. |
| `frame_index` | `int32` | `>= 0` | No | 0-based video frame index. |
| `video_time_sec` | `float64` | seconds | No | Recording timestamp. |
| `period` | `int8` | `1, 2, 3, ...` | Yes | Period number; `null` if clock unreadable. |
| `game_time_sec` | `float64` | seconds | Yes | Cumulative elapsed game clock; `null` if clock unreadable. |
| `period_clock_remaining_sec` | `float32` | seconds | Yes | Time remaining in period; `null` if clock unreadable. |
| `state` | `string` | `tracked`, `coasted`, `inferred` | No | `tracked`: matched visual puck detection; `coasted`: short kinematic bridge between detections; `inferred`: model estimate while hidden/occluded. |
| `x_ft` | `float32` | feet | No | Puck x-coordinate along the rink. |
| `y_ft` | `float32` | feet | No | Puck y-coordinate across the rink. |
| `z_ft` | `float32` | feet (`>= 0`) | Yes | Estimated height above the ice from Traj3D (`null` on `inferred` rows, older runs, or frames without a valid 3D ray). |
| `vx_ft_s` | `float32` | ft/s | Yes | Tracker x-velocity (`null` on `inferred` rows). |
| `vy_ft_s` | `float32` | ft/s | Yes | Tracker y-velocity (`null` on `inferred` rows). |
| `position_sd_ft` | `float32` | feet (`>= 0`) | Yes | Tracker positional uncertainty (`null` on `inferred` rows). |
| `detector_score` | `float32` | `[0, 1]` | Yes | Calibrated puck detector confidence (set on `tracked` rows only). |
| `inferred_prob` | `float32` | `[0, 1]` | Yes | Inference confidence (set exclusively on `inferred` rows; `null` otherwise). |
| `inferred_source` | `string` | e.g. `entity_puck` | Yes | Producing model/branch for `inferred` rows (`null` on tracker rows). |

---

### 4. `ownership.parquet`

One row per 10 Hz sample in each segment (1 row group per segment), giving
decoded puck ownership, puck control, and turnover probability from
EntityPuck.

| Column | Arrow Type | Units / Values | Nullable | Description |
| --- | --- | --- | --- | --- |
| `segment` | `int16` | `>= 0` | No | Segment index. |
| `frame_index` | `int32` | `>= 0` | No | 0-based video frame index nearest the 10 Hz tick. |
| `video_time_sec` | `float64` | seconds | No | Recording timestamp. |
| `period` | `int8` | `1, 2, 3, ...` | Yes | Period number; `null` if clock unreadable. |
| `game_time_sec` | `float64` | seconds | Yes | Cumulative elapsed game clock; `null` if clock unreadable. |
| `period_clock_remaining_sec` | `float32` | seconds | Yes | Time remaining in period; `null` if clock unreadable. |
| `non_broadcast` | `bool` | `true`/`false` | No | `true` on replays, cutaways, or non-main-camera frames (all predictions below are `null`). |
| `control_head` | `bool` | `true`/`false` | Yes | Whether the separate control/turnover head was active (`false` means `control_*` and `turnover_prob` are `null`). |
| `owner_entity_id` | `string` | ID or local key | Yes | Decoded puck owner (NHL ID as string, or segment-local track key); `null` if free puck or `non_broadcast`. |
| `owner_player_id` | `int64` | NHL ID | Yes | Numeric NHL player ID of the decoded owner; `null` if unnamed, free puck, or `non_broadcast`. |
| `owner_prob` | `float32` | `[0, 1]` | Yes | Probability of the decoded owner class (or free-puck class when `owner_entity_id` is `null` on a live frame). |
| `control_entity_id` | `string` | ID or local key | Yes | Decoded puck controller entity (stricter possession than touch/ownership); `null` if loose, `non_broadcast`, or `control_head = false`. |
| `control_player_id` | `int64` | NHL ID | Yes | Numeric NHL player ID of the decoded controller; `null` if unnamed/unavailable. |
| `control_prob` | `float32` | `[0, 1]` | Yes | Control-head probability for the decoded controller. |
| `turnover_prob` | `float32` | `[0, 1]` | Yes | Instantaneous turnover probability predicted by the control/turnover head. |

---

### 5. `passes.parquet`

One row per completed pass decoded across all play by the all-play pass model
(e.g., `all_pass_v002`). Decoded independently from `shots.parquet` pre-shot
passes.

| Column | Arrow Type | Units / Values | Nullable | Description |
| --- | --- | --- | --- | --- |
| `pass_id` | `string` | unique | No | Unique pass identifier within the game. |
| `segment` | `int16` | `>= 0` | No | Segment index. |
| `period` | `int8` | `1, 2, 3, ...` | Yes | Period number. |
| `game_time_sec` | `float64` | seconds | Yes | Cumulative elapsed game time at pass release. |
| `video_time_sec` | `float64` | seconds | No | Recording timestamp at pass release. |
| `receive_video_sec` | `float64` | seconds | No | Recording timestamp at pass reception (`>= video_time_sec`). |
| `team_side` | `string` | `home`, `away` | Yes | Passing team side. |
| `strength` | `string` | `5v5`, `EV`, `PP`, `SH`, `other` | Yes | Strength state from the passing team's perspective (`EV` = non-5v5 even strength such as 4v4 or 3v3). |
| `passer_entity_id` | `string` | ID or local key | Yes | Passer entity ID (NHL ID string or segment-local track key). |
| `passer_id` | `int64` | NHL ID | Yes | Passer NHL player ID; `null` if unnamed. |
| `receiver_entity_id` | `string` | ID or local key | Yes | Receiver entity ID (NHL ID string or segment-local track key). |
| `receiver_id` | `int64` | NHL ID | Yes | Receiver NHL player ID; `null` if unnamed. |
| `origin_x_ft` | `float32` | feet | No | Pass release x-coordinate. |
| `origin_y_ft` | `float32` | feet | No | Pass release y-coordinate. |
| `dest_x_ft` | `float32` | feet | No | Pass reception x-coordinate. |
| `dest_y_ft` | `float32` | feet | No | Pass reception y-coordinate. |
| `origin_zone` | `string` | `D`, `N`, `O` | Yes | Defensive, Neutral, or Offensive zone at release (from passing team's perspective). |
| `dest_zone` | `string` | `D`, `N`, `O` | Yes | Defensive, Neutral, or Offensive zone at reception. |
| `dist_ft` | `float32` | feet | Yes | Euclidean pass distance from origin to destination. |
| `flight_s` | `float32` | seconds | Yes | Pass flight duration (`receive_video_sec - video_time_sec`). |
| `speed_mph` | `float32` | mph | Yes | Estimated average pass speed (`dist_ft / flight_s` converted to mph). |
| `receiver_hold_s` | `float32` | seconds | Yes | Duration the receiver held the puck after reception. |
| `forward_dx_ft` | `float32` | feet | Yes | Signed progress toward the attacked net (positive = up-ice, negative = back-pass). |
| `lateral_dy_ft` | `float32` | feet (`>= 0`) | Yes | Absolute lateral distance across the ice (`|dest_y_ft - origin_y_ft|`). |
| `is_breakout` | `bool` | `true`/`false` | Yes | `origin_zone == "D"` and `dest_zone` in `("N", "O")`. |
| `is_zone_entry_pass` | `bool` | `true`/`false` | Yes | `origin_zone` in `("D", "N")` and `dest_zone == "O"`. |
| `is_d_to_d` | `bool` | `true`/`false` | Yes | Defensive-zone-to-defensive-zone pass (`origin_zone == "D"` and `dest_zone == "D"`). |
| `is_oz_pass` | `bool` | `true`/`false` | Yes | Offensive-zone-to-offensive-zone pass (`origin_zone == "O"` and `dest_zone == "O"`). |
| `crosses_royal_road` | `bool` | `true`/`false` | Yes | `is_oz_pass` and the pass crosses the centre line (`y = 0`) between origin and destination. |
| `is_cross_ice` | `bool` | `true`/`false` | Yes | `crosses_royal_road` or `lateral_dy_ft >= 15.0`. |
| `to_slot` | `bool` | `true`/`false` | Yes | Reception lies in front of the attacked goal line, within `24 ft` of net centre and `|y_ft| <= 15 ft`. |
| `is_stretch_pass` | `bool` | `true`/`false` | Yes | `dist_ft >= 40.0` and `forward_dx_ft >= 30.0`. |
| `is_one_touch_recv` | `bool` | `true`/`false` | Yes | Receiver held the puck `<= 0.35 s` after reception. |
| `confidence` | `float32` | `[0, 1]` | Yes | Pass decoder confidence score. |
| `decoder` | `string` | e.g. `all_pass_v002` | Yes | Name/version of the pass decoder that emitted this row. |

---

### 6. `shots.parquet`

One row per NHL play-by-play shot attempt (`shot-on-goal`, `goal`,
`missed-shot`, `blocked-shot`). Uncovered attempts keep `covered = false`,
`skip_reason`, and NHL PBP fields, with `null` tracking fields.

| Column | Arrow Type | Units / Values | Nullable | Description |
| --- | --- | --- | --- | --- |
| `event_id` | `int64` | NHL event ID | No | Unique NHL play-by-play event ID for the shot attempt. |
| `segment` | `int16` | `>= 0` | Yes | Segment covering the shot; `null` if `covered = false`. |
| `period` | `int8` | `1, 2, 3, ...` | Yes | Period number. |
| `game_time_sec` | `float64` | seconds | Yes | Elapsed game time of the shot from play-by-play. |
| `video_time_sec` | `float64` | seconds | Yes | Refined recording timestamp of shot release; `null` if `covered = false`. |
| `covered` | `bool` | `true`/`false` | No | `true` if the shot fell inside a covered broadcast segment and was aligned. |
| `skip_reason` | `string` | e.g. `no_covering_segment`, `non_broadcast_at_shot`, `missing_segment_artifacts` | Yes | Reason tracking fields are absent (`null` when `covered = true`). |
| `team_side` | `string` | `home`, `away` | Yes | Shooting team side. |
| `situation_code` | `string` | 4-digit NHL code | Yes | NHL 4-digit situation code `[away_goalie][away_skaters][home_skaters][home_goalie]` (e.g., `1551` = 5v5 with both goalies). |
| `shooter_id` | `int64` | NHL ID | Yes | Shooter NHL player ID joining to `roster.json`. |
| `type` | `string` | `goal`, `shot-on-goal`, `missed-shot`, `blocked-shot` | Yes | NHL shot attempt outcome type. |
| `shot_sub_type` | `string` | `wrist`, `slap`, `snap`, `backhand`, `tip-in`, `deflected`, ... | Yes | NHL play-by-play shot subtype. |
| `is_goal` | `bool` | `true`/`false` | Yes | `true` if `type == "goal"`. |
| `x_ft` | `float32` | feet | Yes | Optical-tracking shot release x-coordinate (`null` if uncovered). |
| `y_ft` | `float32` | feet | Yes | Optical-tracking shot release y-coordinate (`null` if uncovered). |
| `pbp_x_ft` | `float32` | feet | Yes | NHL play-by-play reported x-coordinate. |
| `pbp_y_ft` | `float32` | feet | Yes | NHL play-by-play reported y-coordinate. |
| `pbp_err_ft` | `float32` | feet | Yes | Euclidean distance between optical-tracking `(x_ft, y_ft)` and `(pbp_x_ft, pbp_y_ft)`. |
| `delta_pbp_s` | `float32` | seconds | Yes | Time offset between refined optical shot release and PBP clock alignment. |
| `shooter_owner_prob` | `float32` | `[0, 1]` | Yes | EntityPuck ownership probability on the shooter at shot release. |
| `shooter_release_prob` | `float32` | `[0, 1]` | Yes | Shot-release timing confidence on the shooter. |
| `has_pre_shot_pass` | `bool` | `true`/`false` | Yes | Whether the shot-specific pre-shot pass model detected a setup pass (`null` if uncovered). |
| `passer_id` | `int64` | NHL ID | Yes | Identified passer NHL player ID for the pre-shot pass; `null` if no pass or unnamed. |
| `pass_prob` | `float32` | `[0, 1]` | Yes | Pre-shot pass model probability. |
| `pass_origin_x_ft` | `float32` | feet | Yes | Pre-shot pass release x-coordinate (`null` if no pass). |
| `pass_origin_y_ft` | `float32` | feet | Yes | Pre-shot pass release y-coordinate (`null` if no pass). |
| `pass_dist_ft` | `float32` | feet | Yes | Euclidean distance of the pre-shot pass. |
| `lateral_dy_ft` | `float32` | feet (`>= 0`) | Yes | Absolute lateral movement across the ice of the pre-shot pass. |
| `pass_release_video_sec` | `float64` | seconds | Yes | Recording timestamp when the pre-shot pass was released. |
| `receive_video_sec` | `float64` | seconds | Yes | Recording timestamp when the shooter received the pre-shot pass (`<= video_time_sec`). |
| `flight_s` | `float32` | seconds | Yes | Pre-shot pass flight time (`receive_video_sec - pass_release_video_sec`). |
| `hold_time_s` | `float32` | seconds | Yes | Time the shooter held the puck from reception to shot release (`video_time_sec - receive_video_sec`). |
| `hold_time_fallback` | `bool` | `true`/`false` | Yes | `true` when decoded reception fell at or after shot release and a fallback hold time was used. |
| `crosses_royal_road` | `bool` | `true`/`false` | Yes | `true` if the pre-shot pass crossed the centre line (`y = 0`) in the offensive zone. |
| `is_cross_ice` | `bool` | `true`/`false` | Yes | `true` if `crosses_royal_road` or large lateral movement across the ice. |
| `is_one_timer` | `bool` | `true`/`false` | Yes | Broad one-timer flag (`hold_time_s <= 0.6 s` after a pre-shot pass). |
| `is_one_timer_strict` | `bool` | `true`/`false` | Yes | Strict one-timer flag (`release_speed_tier == "one_timer"`, i.e., `hold_time_s <= 0.3 s`). |
| `is_quick_release` | `bool` | `true`/`false` | Yes | Quick-release flag (`release_speed_tier == "quick_release"`, i.e., `0.3 s < hold_time_s <= 0.5 s`). |
| `release_speed_tier` | `string` | `one_timer`, `quick_release`, `settled` | Yes | Post-pass shooter release tier (`<= 0.3 s`, `<= 0.5 s`, `> 0.5 s`; `null` if no pre-shot pass). |
| `nearest_def_ft` | `float32` | feet | Yes | Distance from shooter to the nearest tracked defending skater at shot release. |
| `defenders_in_shot_lane` | `int16` | `>= 0` | Yes | Count of defending skaters inside the shooter-to-goalposts triangle (expanded by 1.5 ft). |
| `n_def_within_6ft` | `int16` | `>= 0` | Yes | Count of defending skaters within 6 ft of the shooter at shot release. |
| `n_att_in_oz` | `int16` | `>= 0` | Yes | Count of attacking skaters tracked in the offensive zone at shot release. |
| `n_def_in_oz` | `int16` | `>= 0` | Yes | Count of defending skaters tracked in the defensive zone at shot release. |
| `goalie_tracked` | `bool` | `true`/`false` | Yes | `true` if the opposing goalie was located in the crease region at shot release. |
| `goalie_depth_ft` | `float32` | feet | Yes | Distance of the opposing goalie out from the attacked goal line (positive = in front of goal line). |
| `goalie_slide_ft` | `float32` | feet (`>= 0`) | Yes | Euclidean displacement of the goalie between pre-shot pass release and shot release. |
| `goalie_lateral_off_ft` | `float32` | feet (`>= 0`) | Yes | Perpendicular distance of the goalie from the shooter-to-net-centre sightline at shot release. |
| `goalie_track_source` | `string` | `exact`, `interp`, `nearest` | Yes | How the goalie position at shot release was resolved (exact frame, bounded interpolation, or nearest frame). |

---

### 7. `camera.parquet`

One row per processed video frame. Provides broadcast camera validity, 3D
pinhole camera pose in rink feet, and the 3×3 `image <- rink_ft` homography
mapping homogeneous rink feet `(x_ft, y_ft, 1)` to pixel coordinates
`(u, v, 1)` in `manifest.input.processing_frame_size`.

| Column | Arrow Type | Units / Values | Nullable | Description |
| --- | --- | --- | --- | --- |
| `segment` | `int16` | `>= 0` | No | Segment index. |
| `frame_index` | `int32` | `>= 0` | No | 0-based video frame index. |
| `video_time_sec` | `float64` | seconds | No | Recording timestamp. |
| `period` | `int8` | `1, 2, 3, ...` | Yes | Period number; `null` if clock unreadable. |
| `game_time_sec` | `float64` | seconds | Yes | Cumulative elapsed game clock; `null` if clock unreadable. |
| `period_clock_remaining_sec` | `float32` | seconds | Yes | Time remaining in period; `null` if clock unreadable. |
| `valid` | `bool` | `true`/`false` | No | `true` if the frame is main-broadcast and passed camera quality gates after smoothing. |
| `valid_before_smoothing` | `bool` | `true`/`false` | No | `true` if the raw per-frame camera solve passed quality gates before temporal smoothing. |
| `interpolated` | `bool` | `true`/`false` | No | `true` if camera pose was interpolated across a brief solve gap. |
| `smoothed` | `bool` | `true`/`false` | No | `true` if temporal camera smoothing was applied. |
| `fov_deg` | `float32` | degrees | Yes | Horizontal/configured pinhole camera field of view. |
| `roll_deg` | `float32` | degrees | Yes | Camera roll angle around the optical axis. |
| `camera_x_ft` | `float32` | feet | Yes | 3D camera mount x-coordinate in rink feet. |
| `camera_y_ft` | `float32` | feet | Yes | 3D camera mount y-coordinate in rink feet (typically negative, on the broadcast camera side). |
| `camera_z_ft` | `float32` | feet | Yes | 3D camera mount height above the ice surface. |
| `target_x_ft` | `float32` | feet | Yes | Ice x-coordinate where the camera optical axis intersects the ice (`z = 0`). |
| `target_y_ft` | `float32` | feet | Yes | Ice y-coordinate where the camera optical axis intersects the ice (`z = 0`). |
| `h00` .. `h22` | `float64` (9 cols) | normalized (`h22 = 1`) | Yes | Row-major entries (`h00`, `h01`, `h02`, `h10`, `h11`, `h12`, `h20`, `h21`, `h22`) of the 3×3 homography `H` such that `[u*w, v*w, w]^T = H @ [x_ft, y_ft, 1]^T`. |

---

### 8. `events.parquet`

Unified event table combining five derived analytics products (`event_type`).
Columns keep each product's vocabulary in `kind` and `status`.

| Column | Arrow Type | Units / Values | Nullable | Description |
| --- | --- | --- | --- | --- |
| `event_id` | `string` | unique | No | Prefixed unique event ID (`"<event_type>:<local_id>"`). |
| `event_type` | `string` | `zone_entry`, `zone_exit`, `turnover`, `uncertain_transfer`, `possession` | No | Event family. |
| `segment` | `int16` | `>= 0` | Yes | Segment index containing the event. |
| `video_time_sec` | `float64` | seconds | No | Event timestamp (or start time for `possession` runs). |
| `video_end_sec` | `float64` | seconds | Yes | End timestamp (`>= video_time_sec`); populated for `possession` runs, `null` for point events. |
| `period` | `int8` | `1, 2, 3, ...` | Yes | Period number. |
| `game_time_sec` | `float64` | seconds | Yes | Cumulative elapsed game clock. |
| `period_clock_remaining_sec` | `float32` | seconds | Yes | Time remaining in period. |
| `team_side` | `string` | `home`, `away` | Yes | Primary team side (entering/exiting team, possession team, or team committing the turnover). |
| `player_id` | `int64` | NHL ID | Yes | Primary NHL player ID (entry/exit actor, possession holder, or turnover committer); `null` if unnamed. |
| `other_player_id` | `int64` | NHL ID | Yes | Secondary NHL player ID (takeaway/receiving player on `turnover` / `uncertain_transfer`; `null` otherwise). |
| `kind` | `string` | product vocabulary | Yes | Subtype: `C` (carry) / `D` (dump) / `DK` (unknown) for `zone_entry`; `carry`, `fwd_kept`, `fwd_lost`, `fwd_chip_deep`, `DK` for `zone_exit`; `direct` / `via_loose` for `turnover` and `uncertain_transfer`; `null` for `possession`. |
| `rink_area` | `string` | `-x`, `neutral`, `+x` | Yes | Rink end or zone in physical public axes (the blue line crossed for entries/exits, or location for turnovers). |
| `strength` | `string` | `5v5`, `special` | Yes | Game strength bucket. |
| `x_ft` | `float32` | feet | Yes | Event x-coordinate (`-25.0` or `+25.0` on blue-line crossings when interpolated from puck samples; turnover location; `null` if unsupported). |
| `y_ft` | `float32` | feet | Yes | Event y-coordinate (`null` on camera-only crossings or `possession` runs). |
| `status` | `string` | provenance vocabulary | Yes | Attribution confidence/provenance (e.g., `entity_puck_verified`, `offensive_end_assumption_unverified`, `zone_owner_assumption_unverified`, `sequence_supported`, `unresolved_gap`). |
| `actor_entity_id` | `string` | ID or local key | Yes | Primary actor entity ID for `zone_entry` / `zone_exit` (NHL ID string or local track key). |
| `crossing_source` | `string` | `puck`, `puck_retracked`, `entity_puck_10hz`, `camera` | Yes | Evidence stream that detected the blue-line crossing (`null` for non-crossing events). |

---

### 9. `clock.parquet`

Raw OCR broadcast clock samples mapping recording time to game clock. Empty if
`manifest.time.clock_source == "segment_spans"`.

| Column | Arrow Type | Units / Values | Nullable | Description |
| --- | --- | --- | --- | --- |
| `video_time_sec` | `float64` | seconds | No | Recording timestamp of the OCR clock reading (strictly non-decreasing). |
| `period` | `int8` | `1, 2, 3, ...` | No | Period read from the scorebug. |
| `game_time_sec` | `float64` | seconds | No | Cumulative elapsed game clock at this reading. |
| `period_clock_remaining_sec` | `float32` | seconds | Yes | Countdown time remaining on the scorebug. |

---

## Bundle JSON Files

### `manifest.json`

Self-describing provenance and integrity record for one game run:

- `schema_version`: bundle format version (`"0.6.0"`).
- `game_id`, `run_id`, `created_utc`, `status` (`"complete"`), `license` (`"CC-BY-4.0"`).
- `exporter`: software snapshot (`package_version`, `git_head`, `source_sha256`, `python`, `dependencies`).
- `stages`: per-stage provenance (`identity`, `camera`, `tracks`, `puck`, `entity_puck`, `products`) recording `state` (`recorded`, `local`, `release_only`, `mixed`, `unverified`, `unknown`, `pending`), `stage_version`, `release`, and `software`.
- `coordinates`: description of the `nhl_feet_centre_v1` coordinate system.
- `time`: definitions of `video_time_sec`, `game_time_sec`, and `clock_source` (`"ocr"` or `"segment_spans"`).
- `input`: `recording_sha256`, `recording_bytes`, `fps`, `processing_frame_size` (`[width, height]`), and `frame_stride`.
- `components`: model names, versions, filenames, and weight SHA-256 digests for `camera`, `players`, `puck`, `passes`, and `shots`.
- `analysis`: list of analytics products included in the export.
- `coverage`: game-wide counts (`segments`, `camera_frames`, `camera_valid_frames`, `camera_valid_share`, `player_rows`, `tracks`, `puck_tracked_frames`, `puck_coasted_frames`, `puck_inferred_frames`, `puck_height_frames`, `ownership_rows`, `passes`, `shots`, `shots_covered`, `pre_shot_passes`).
- `warnings`: human-readable list of data-quality or provenance caveats for this run.
- `files`: map of every payload filename to `{"rows", "bytes", "sha256"}`.

### `roster.json`

- `game_id`: 10-digit NHL game ID.
- `teams`: `{"home": {"abbrev": "..."}, "away": {"abbrev": "..."}}`.
- `players`: list of dressed players, each with `player_id`, `name`, `sweater`, `position`, `team_side`, `team_abbrev`, and `is_goalie`.
- `periods`: list of periods, each with `period`, `type` (`"REG"`, `"OT"`, `"SO"`), `start_game_time_sec`, `length_sec`, `home_attacks` (`"+x"` or `"-x"`), and `away_attacks`.

### `segments.json`

JSON array with one object per processed live-play segment:

- `segment`: integer segment index.
- `period`: period number.
- `video_span_sec`: `[start_sec, end_sec]` in recording time.
- `game_clock_elapsed_span_sec`: `[start_sec, end_sec]` elapsed within the period.
- `processed_frames`, `frame_stride`: frame count and video stride.
- `off_camera_spans_sec`: list of `[start_sec, end_sec]` recording intervals identified as replays or non-broadcast cutaways.
- `coverage`: per-segment row and frame counts matching `manifest.json["coverage"]`.

### `metrics.json`

Pre-aggregated game-level analytics summaries:

- `products`: list of summary products present (`zone_entries`, `zone_exits`, `possession`, `zone_time`).
- `zone_time`: camera-target-based zone time (`source`, `observed_sec`, `clock_total_sec`, `coverage_frac`, `end_sec`, `team_view` defensive/neutral/offensive seconds and fractions, `per_period`).
- `possession`: contract, coverage, `team_stats` (controlled time, goalie controlled time, share, runs, per-period and per-strength seconds, turnovers by path/zone), `notes`, and per-player `players` breakdown (`controlled_s`, `runs`, `longest_run_s`, `turnovers`, `takeaways`, `per_period`).
- `zone_entries`: contract, `countable_minutes`, `n_entries`, `n_entries_5v5`, `by_team_5v5` (`C` carry vs. `D` dump), `type_counts_5v5`, `typing_status`.
- `zone_exits`: contract, `countable_minutes`, `n_exits`, `n_exits_5v5`, `by_team_5v5` (`carry`, `fwd_kept`, `fwd_lost`, `fwd_chip_deep`, `DK`), `type_counts_5v5`, `typing`.

---

## Repository Index Files (Hugging Face Root)

### `catalog.json`

Top-level searchable index maintained on the Hugging Face dataset repository:

- `catalog_version`: catalog schema version (`"1.0.0"`).
- `repo_id`, `updated_utc`, `license` (`"CC-BY-4.0"`), `homepage`, `attribution`.
- `games`: map keyed by 10-digit `game_id`. Each entry stores `game_id`, `season`, `away`, `home`, `preferred_run`, `verification_status`, `preferred_verification`, `preferred_coverage`, `preferred_contributor`, `preferred_schema`, and `runs` (list of submitted runs with `run_id`, `path`, `sha256`, `payload_sha256`, `schema_version`, `bytes`, `contributor`, `pr_num`, `submitted_utc`, `game_date`, `coverage`, `warnings`, `verification`).
- `contributors`: contributor leaderboard (`handle`, `verified_games`, `games`, `runs`, `avg_accuracy_pct`).

### `verification.json`

Asynchronous Stage-2 accuracy verification results keyed by `manifest.json`
SHA-256 (`runs[sha256]`):

- `status`: `"verified"` (passed all accuracy checks), `"partial"` (no reference goal sequences available locally yet), `"flagged"` (failed one or more thresholds or could not align), or `"unverified"` (queued; default in `catalog.json` before Stage-2 runs).
- `verified_utc`, `verifier_version`, `goals_checked`, `goals_total`, `note`.
- `metrics` (when available): aggregate optical-tracking accuracy metrics evaluated on reference goal sequences:
  - `overall_accuracy_pct`: weighted composite score across player position (`within_2ft`), player ID, and puck (`within_4ft`).
  - `player_pos_median_err_ft`, `player_pos_within_2ft_pct`: skater positional error vs. reference.
  - `player_id_accuracy_pct`: percentage of matched skater observations with the correct NHL player ID.
  - `puck_median_err_ft`, `puck_within_2ft_pct`, `puck_within_4ft_pct`: puck positional accuracy.
  - `timing_offset_sec`: median clock alignment residual in seconds.

---

## Attribution and License

Game bundles and catalog files are licensed under **CC-BY-4.0**. If you use
this dataset in a paper, article, visualization, social media post, or project,
please credit **Marc Stogaitis at [DeepHockey.com](https://www.deephockey.com)**
(for example: `Tracking data via DeepHockeyVision — Marc Stogaitis at DeepHockey.com`).
