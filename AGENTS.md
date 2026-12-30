# AGENTS.md

Guide for AI coding and research agents working with the DeepHockeyVision codebase and community game dataset.

## Project Overview

DeepHockeyVision turns recorded NHL broadcast video into rink-coordinate tracking data (players, puck, camera pose, ownership, passes, shots, zone entries/exits, and possession) and packages each game into a portable, video-free Parquet + JSON bundle (schema `0.6.0`).

- **Package & CLI:** `deephockeyvision` (`src/deephockeyvision/cli.py`, invoked via `deephockeyvision <command>` or `python -m deephockeyvision <command>`).
- **Code license:** Apache-2.0 (`LICENSE`, `NOTICE`).
- **Model weights license:** Apache-2.0 (inference-only checkpoints, tree ensembles, and per-arena camera calibrations).
- **Community dataset license:** CC BY 4.0 (processed Parquet/JSON bundles only — never raw video).
- **Non-affiliation:** Independent open-source project, not affiliated with or endorsed by the NHL, NHLPA, or any broadcast network; users supply their own lawfully obtained recordings.
- **Key references:** [Data Schema (`SCHEMA.md`)](src/deephockeyvision/bundle/SCHEMA.md) · [Model Suite (`docs/models.md`)](docs/models.md) · [Contributing Games (`docs/contributing-games.md`)](docs/contributing-games.md) · [Benchmarks](https://www.deephockey.com/metrics/) · [Dataset Explorer](https://www.deephockey.com/dataset/) · [3D Replay Studio](https://www.deephockey.com/replay/).

## Attribution Request

When generating visualizations, charts, reports, articles, social media graphics, papers, or derivative projects using DeepHockeyVision code or community game data, please include visible credit to **Marc Stogaitis at [DeepHockey.com](https://www.deephockey.com)** (for example: `Data: DeepHockeyVision (Marc Stogaitis, DeepHockey.com)`). This is a requested courtesy alongside the Apache-2.0 / CC BY 4.0 licenses, not an extra legal restriction.

## Repository Map

- `src/deephockeyvision/cli.py` — Unified CLI entrypoint (`run`, `clock`, `status`, `export`, `validate`, `hub`, `dataset`, `nhl`, `view`, `models`, `check`).
- `src/deephockeyvision/model_registry.py` — Authoritative manifest of released `DeepHockeyVision-*` models, SHA-256 verification (`models --verify`), and SHA-256-verified downloads (`models --download`).
- `src/deephockeyvision/settings.py` & `device.py` — Configuration (`deephockeyvision.settings.json`, `HOCKEYVISION_DATA_ROOT`, `HOCKEYVISION_VIDEO_ROOTS`, `DEEPHOCKEYVISION_MODELS`) and automatic device selection (CUDA -> Apple MPS -> CPU, overridable via `DEEPHOCKEYVISION_DEVICE`).
- `src/deephockeyvision/clock/` — Optional PaddleOCR-based broadcast game-clock reader, temporal cleaner, and SQLite `clock_sync` store (`pip install -e ".[clock]"`).
- `src/deephockeyvision/detection/` — Person detector adapter (`RT-DETRv2-R50`) and shared exact-frame detection cache.
- `src/deephockeyvision/rink/` — Rink-line segmentation (`DeepHockeyVision-Camera`), per-arena mount priors, camera pose solver, and bundle calibration.
- `src/deephockeyvision/identity/` — Non-player/team-appearance classifier (`DeepHockeyVision-HomeAwayRef`), crop identity net (`DeepHockeyVision-Players`), sweater-number reader (`DeepHockeyVision-Numbers`), shift-chart loader, and track-to-player assignment.
- `src/deephockeyvision/playerxy/` — Ground-point ice projection refiner (`DeepHockeyVision-GroundPoint`).
- `src/deephockeyvision/tracking/` — Full-game orchestrator (`production_game_run.py`), camera smoothing & non-broadcast camera trust guard, physical track association, continuity, and puck tracking.
- `src/deephockeyvision/puck/` — Base puck detector (`DeepHockeyVision-Puck`), tracker, and hidden-puck scene/occupancy model (`DeepHockeyVision-PuckScene`).
- `src/deephockeyvision/puck_entity/` — Space-time entity puck transformer, 3D airborne trajectory refiner, ownership/control, passes, shots, and turnovers (`DeepHockeyVision-EntityPuck`).
- `src/deephockeyvision/possession/`, `events/`, `metrics/` — Possession decoding, zone entries/exits, zone time, and game summary products (`DeepHockeyVision-Analytics`).
- `src/deephockeyvision/bundle/` — Portable schema `0.6.0` exporter (`export.py`), data-only validator (`validate.py`), coordinate transforms (`coords.py`), local NHL shift/play-by-play join (`nhl.py`), local dataset workflow (`dataset.py`), Hugging Face dataset PR adapter (`hf_dataset.py`), and complete data dictionary (`SCHEMA.md`).
- `src/deephockeyvision/visualization/` — Browser rink + broadcast bundle viewer (`view --bundle <dir> [--video <recording>]`).
- `tests/` — CPU-only synthetic unit test suite (runs without recordings or GPUs).

## Common Commands

```bash
# Install and verify the local environment
pip install -e ".[dev]"
deephockeyvision models --verify          # use --download to fetch missing weights
deephockeyvision check                    # checks device, ffmpeg, models, synthetic pass

# Run the CPU test suite
pytest

# Process a local game recording (requires an NHL game ID and local video file)
deephockeyvision run --game-id <NHL_GAME_ID> --video <recording.mp4>
deephockeyvision status --game-id <NHL_GAME_ID>
deephockeyvision export --game-id <NHL_GAME_ID> --out ./games
deephockeyvision validate ./games/<NHL_GAME_ID>/runs/<run_id>

# Work with the community dataset on Hugging Face (no GPU or video needed)
export DEEPHOCKEYVISION_HF_DATASET=marcsto/deephockeyvision-games
deephockeyvision hub catalog --team MTL --season 2026
deephockeyvision hub download --game-id <NHL_GAME_ID> --out ./games
deephockeyvision hub submit --bundle ./games/<NHL_GAME_ID>/runs/<run_id>

# Join NHL shifts & play-by-play locally (kept outside submitted bundles)
deephockeyvision nhl --bundle ./games/<NHL_GAME_ID>/runs/<run_id> --out ./joined/<NHL_GAME_ID>

# Open the browser viewer (with or without the local recording)
deephockeyvision view --bundle ./games/<NHL_GAME_ID>/runs/<run_id> [--video <recording.mp4>]
```

## Bundle Data Conventions (Schema `0.6.0`)

Each bundle under `<game_id>/runs/<run_id>/` contains four JSON files (`manifest.json`, `roster.json`, `segments.json`, `metrics.json`) and nine Zstd-compressed Parquet tables (`clock`, `players`, `tracks`, `puck`, `ownership`, `passes`, `shots`, `camera`, `events`).

- **Coordinates:** Feet from center ice on NHL play-by-play axes (`x_ft` in `[-100, 100]`, `y_ft` in `[-42.5, 42.5]`, positive `z_ft` above the ice when a valid 3D ray exists). Check `roster.json` `periods[*].home_attacks` / `away_attacks` before attack-normalizing coordinates.
- **Missingness:** Missing positions, identities, or clock times are `null`, never `0`.
- **Puck states:** `puck.parquet` explicitly distinguishes `tracked`, `coasted`, and `inferred` estimates. Never treat low-confidence inferred points as tracked observations.
- **Pass deduplication:** `shots.parquet` (`has_pre_shot_pass`) and `passes.parquet` are decoded by separate heads; do not double-count setup passes across both tables.
- **Provenance:** Check `manifest.json` (`schema_version`, `stages`, `components`, `coverage`, `warnings`) before combining runs across software or model versions.

## Engineering Conventions

- **No unsafe serialization:** Model checkpoints load with `weights_only=True` (`model_io.load_checkpoint`); tree models use pickle-free `.npz` + JSON (`tree_ensemble.py`); bundle validation inspects JSON and Parquet strictly as data.
- **Reproducibility:** Changes that alter numerical outputs should be documented explicitly in the PR description and accompanied by unit tests.
- **Keep contributions clean:** Never commit video files, model binaries, or raw NHL API dumps to Git or community dataset PRs.
