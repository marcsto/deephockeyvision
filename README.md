# DeepHockeyVision

DeepHockeyVision turns a recorded NHL broadcast into rink coordinates: where
every player and the puck are, frame by frame, who each player is, and the
game events built on top of that (zone entries and exits, zone time,
possession and turnovers).

**Status: pre-release.** Model weights and the community dataset are still
being prepared. You can rehearse the contribution workflow locally.

## What it does

For each segment of live play in a recording it:

1. reads the broadcast game clock, so every frame gets a game time;
2. finds the people in each frame (RT-DETRv2 person detector);
3. solves the broadcast camera against the rink lines
   (DeepHockeyVision-Camera), and smooths it over the game;
4. classifies each person as a dark- or light-jersey player, an official or
   someone off the ice (DeepHockeyVision-HomeAwayRef), places them on the ice
   (DeepHockeyVision-GroundPoint), links them into tracks, and names the
   tracks from the game's roster and shift chart (DeepHockeyVision-Players,
   DeepHockeyVision-Numbers);
5. detects and tracks the puck (DeepHockeyVision-Puck), estimates where it
   most likely is while it is hidden (DeepHockeyVision-PuckScene), and refines
   3D puck trajectories, passes, shots, ownership and turnovers
   (DeepHockeyVision-EntityPuck), keeping hidden estimates separate from
   tracked positions;
6. derives zone entries and exits, zone time and possession
   (DeepHockeyVision-Analytics).

The roster, shift chart and play-by-play come from the NHL's public game
data, so a run needs the game's NHL game ID. A mode without a game ID
(anonymous tracks with team labels) is planned and will be marked
experimental.

## Install

Python 3.11 or newer and ffmpeg on the PATH. An NVIDIA GPU (Windows or
Linux) is the tested setup; Apple Silicon Macs also work (an M5 Pro processed a
full game in about 4.5 hours). Model weights are stored in
`~/DeepHockeyVision/models` (or `<data_root>/models`, overridable via
`DEEPHOCKEYVISION_MODELS`).

Two runs of the same game on different machines agree closely but are not
identical, so compare models on one machine. GPU arithmetic differs a little
between cards, and the video decoder that comes with OpenCV differs between
systems: on Windows it converts the broadcast's colours with the BT.601
formula, on Linux with the BT.709 formula the file declares, about one level
of 255 apart. The models were trained on the Windows rendering; a full game
processed on Linux scored the same as the Windows run against tracking truth.

```
pip install -e .            # the pipeline
pip install -e ".[clock]"   # plus the game-clock reader (install PaddlePaddle first)
deephockeyvision check      # this machine: device, ffmpeg, models, one pass of each model
```

## Configure

Two settings say where things live; set them in `deephockeyvision.settings.json`
at the repository root (or name another file with `DEEPHOCKEYVISION_SETTINGS`):

```json
{
 "data_root": "/data/hockey",
 "video_roots": ["/data/recordings"]
}
```

`data_root` holds every stage's outputs (default `~/DeepHockeyVision`).
A recording is found as `<video root>/<NHL game id>/<file>.mp4` (or `.mkv`,
`.m3u8`), with the clock readings in `game_data.db` beside it; `run` also
takes `--video` and `--game-db` directly. The environment variables
`HOCKEYVISION_DATA_ROOT` and `HOCKEYVISION_VIDEO_ROOTS` override the file.

## Use

```
deephockeyvision run --game-id <NHL game id> --video <recording>   # single-command full run (runs clock OCR automatically if needed)
deephockeyvision clock <recording> --db <folder>/game_data.db --game-id <id>   # or run clock OCR standalone
deephockeyvision status --game-id <NHL game id>   # what is done and what is stale
deephockeyvision export --game-id <id> --out <folder>
deephockeyvision validate <folder>/<id>/runs/<run id>
deephockeyvision hub catalog --repo marcsto/deephockeyvision-games --team MTL --season 2026
deephockeyvision hub download --repo marcsto/deephockeyvision-games --game-id <id> --out <folder>
deephockeyvision hub submit --repo marcsto/deephockeyvision-games --bundle <folder>/<id>/runs/<run id>
deephockeyvision view --game <id>                  # the browser viewer on a processed game
deephockeyvision view --bundle <folder>/<id> --video <recording>   # or on a bundle (--video optional)
deephockeyvision models --verify                   # check the model files (--download fetches missing assets)
```

## Output

`export` writes a portable bundle per game (about 18 MB): a JSON manifest
(which models and versions produced it), the roster, and Parquet tables for
the clock, player positions (15 per second, each with the detector box it
came from), tracks with names and sweater numbers, puck positions, the camera
and the game events. The viewer opens a bundle directly; give it the
recording to see the broadcast under the overlay, or open the bundle alone to
see the rink. Positions
are in feet from centre ice on the same axes as the NHL play-by-play (X along
the rink, about -100 to 100; Y across it, about -42.5 to 42.5). Hidden-puck
estimates carry their probability and never replace a tracked position.

### Game data in schema 0.6.0

The bundle has four JSON files and nine Parquet tables (see
[`src/deephockeyvision/bundle/SCHEMA.md`](src/deephockeyvision/bundle/SCHEMA.md)
for the complete column-by-column data dictionary). The manifest gives
row counts, checksums, coverage and warnings for the run. Dense time-series
tables (`players.parquet`, `puck.parquet`, `ownership.parquet`) are written
with one Zstd-compressed row group per segment so consumers can stream single
segments directly over HTTP Range requests. Older 0.3.0, 0.4.0 and 0.5.0
bundles remain readable. Products absent from the original game produce
empty tables or null fields in a new export.

| Table | How to use it |
| --- | --- |
| `events.parquet` | Zone entries and exits include the attributed `player_id` when known and the local `actor_entity_id` when available. `crossing_source` identifies the evidence. `x_ft` and `y_ft` locate the puck at the blue line, independently of player attribution. |
| `puck.parquet` | Combine `x_ft`, `y_ft` and `z_ft` for the estimated 3D trajectory. Height is positive above the ice. It is null for older runs without saved height, samples without a valid ray and inferred positions. |
| `ownership.parquet` | Each 10 Hz sample gives the decoded owner and controller, their probabilities and the turnover probability. A numeric player ID can be joined to the roster. A local entity ID alone indicates an unnamed track. |
| `passes.parquet` | Each decoded pass has a release time (`video_time_sec`), reception time, passer and receiver, origin and destination in feet, speed, confidence and tactical flags. |
| `shots.parquet` | One row per shot attempt, including misses and blocks. `x_ft` and `y_ft` are tracking estimates; `pbp_x_ft` and `pbp_y_ft` are play-by-play coordinates. Includes pre-shot pass geometry (`lateral_dy_ft`, origin, speed, release tier), offensive/defensive zone skater counts (`n_att_in_oz`, `n_def_in_oz`) and crease-bounded goalie context. Uncovered attempts keep game time and a skip reason with null tracking fields. |

For shots with `has_pre_shot_pass`, the same row records the passer when
identified, pass origin, release and reception times, and probability.
The shot-specific model and the all-play pass model decode independently.
Do not count these setup passes a second time when totaling passes.

The ownership and puck tables have different sampling rates. Use segment
and frame index for exact matches, or align by video time within a segment.
Outside broadcast play the ownership predictions are null. On a live frame
with no decoded entity the probability can describe the free-puck class.
No separate control prediction is reported when the control head was off.

Crossing coordinates use rink feet from center ice. The blue lines are at
x = −25 and +25. The exporter interpolates between nearby puck samples
in the same segment, matching the crossing time, source, direction and line.
Camera-only transitions and uncertain matches have null coordinates.

### What produced a run

In `manifest.json`, `schema_version` identifies the data format and
`exporter` identifies the software that packaged it. `stages` describes
identity, camera, tracks, puck, EntityPuck and final products separately.
Compare each stage's version and release or local build before combining
runs. New processing journals include a source digest, Python version,
selected dependency versions and Git revision when available. `components`
describes models and saved weight digests. A historical run can have a
known release without a stage version (`release_only`). Mixed, unfinished,
missing or changed records carry warnings. Re-exporting a game never
assigns it the current processing versions.

Recording metadata is automatic. `input` reports frame rate, processing
dimensions, sampling stride and, when saved, the trimmed recording's size
and SHA-256. Processing dimensions can differ from the original video.
Two encodes of the same broadcast can have different digests. No contributor
needs to identify a broadcaster. The recording, filenames, source links
and local paths stay out of the bundle.

```python
from pathlib import Path
import pyarrow.parquet as pq

run = Path("games/2026020352/runs/example")  # replace with the downloaded run directory
shots = pq.read_table(run / "shots.parquet", filters=[("has_pre_shot_pass", "=", True)])
print(shots.select(["shooter_id", "passer_id", "pass_origin_x_ft", "pass_origin_y_ft", "is_goal"]))
```

## Community dataset on Hugging Face

Community game bundles can be browsed, downloaded one game at a time, and
submitted as pull requests without cloning the full dataset repository. The CLI
defaults to `marcsto/deephockeyvision-games` (override with `--repo` or
`DEEPHOCKEYVISION_HF_DATASET`):

```
deephockeyvision hub catalog --repo marcsto/deephockeyvision-games --team MTL --season 2026
deephockeyvision hub download --repo marcsto/deephockeyvision-games --game-id 2026020573 --out ./games
deephockeyvision hub submit --repo marcsto/deephockeyvision-games --bundle ./games/2026020573/runs/<run id> --contributor rinkfan
```

`submit` runs `validate` locally before uploading only the bundle's JSON and
Parquet files to a dataset pull request. `download` fetches one verified run
and checks every file's SHA-256 against `manifest.json`; pass
`--allow-unverified` to download runs still awaiting verification.

## Try the community dataset locally

Use a directory outside the code checkout for the review workspace. These
commands operate entirely on local files. Anyone with write access to that
directory can review games. Keep the workspace on a trusted machine.

**Find and contribute a game.** Supply a schedule CSV with a header
`game_id,away,home` and rows such as `2026020352,MTL,CAR`. The schedule
lets the catalog show gaps even before the first submission. Without a
schedule it lists the games already in the workspace.

```
deephockeyvision dataset catalog --store ../review --schedule schedule.csv --team MTL --season 2026
deephockeyvision dataset submit --store ../review --game-id 2026020352
```

Submission exports an already processed game. You can also use
`--bundle <run-directory>` in place of `--game-id` to submit an existing
export. Only the bundle's JSON and Parquet files are staged. The command
returns a pending receipt with a manifest digest, coverage and warnings.

For credit, add `--contributor rinkfan` or set `DEEPHOCKEYVISION_CONTRIBUTOR`
once. Choose a public handle of up to 64 letters, digits, underscores and
hyphens beginning with a letter or digit. The local catalog marks credit as
self-declared. Downloads include it in `<game-id>/credits/<run-id>.json`
alongside the immutable run. Leaving it unset is allowed.

**Review a submission.** Copy the full `sha256` from the receipt or catalog
for the following commands. Check the teams, tracking coverage, model versions
and warnings. Passing validation alone cannot establish tracking quality.

```
deephockeyvision dataset review --store ../review --sha256 <digest>
deephockeyvision dataset review --store ../review --sha256 <digest> --accept --reason "Checked coverage and teams"
```

Use `--reject` with a reason to decline a submission. The first accepted run
becomes the default. Include `--prefer` when accepting a later run to make
it the new default. Other accepted runs remain available by run ID.

**Explore an accepted game.** Download copies one verified run to a separate
folder. Use the exact run directory printed by the command in the viewer.
You can also read `players.parquet` and `puck.parquet` directly with PyArrow.
Neither operation needs a recording or model weights.

```
deephockeyvision dataset catalog --store ../review --status available --json
deephockeyvision dataset download --store ../review --game-id 2026020352 --out ../games
deephockeyvision view --bundle <run-directory>
```

## Join NHL shifts and play-by-play locally

After exporting or downloading a run, give the command the directory
containing `manifest.json` and a new output directory outside that run.

```
deephockeyvision nhl --bundle ../games/2025020703/runs/example --out ../joined/2025020703
```

The command uses the game ID to fetch both NHL feeds. It keeps the JSON
responses and the following files locally, separate from the contribution.

| File | Contents |
| --- | --- |
| `shifts.parquet` | One row per NHL shift with a local `shift_id` and start and end seconds within the period. |
| `players_with_shifts.parquet` | All player samples with a nullable `shift_id`. A unique match requires player ID, period and game time inside a shift. |
| `plays.parquet` | NHL events with on-ice player IDs, event details and video alignment. Covered shots use the matching NHL event ID. Other plays use a nearby clock sample in the same period within half a second. Ambiguous times and gaps stay unaligned. |
| `join.json` | Run and feed checksums, feed sources and match counts. |

NHL responses may change. To repeat a join or recover from an unavailable
feed, supply either or both saved files with `--shifts shifts.json` and
`--play-by-play play_by_play.json`. An empty shift response stops the join.

## Attribution

If you use DeepHockeyVision or data from the community game dataset in a paper,
article, visualization, social media post, or project, please credit
**Marc Stogaitis at [DeepHockey.com](https://www.deephockey.com)** (for example:
`Tracking data via DeepHockeyVision — Marc Stogaitis at DeepHockey.com`).

This is a polite community request, not an additional license restriction.

## Licence

The code is licensed under the Apache License 2.0 (see `LICENSE` and
`NOTICE`). The model weights will be published with their own terms. Community
game bundles are licensed under CC BY 4.0.
