# Configuring, Contributing Games & Local Workflows

This guide covers full local configuration, submitting processed NHL game bundles to the community dataset on Hugging Face (`marcsto/deephockeyvision-games`), rehearsing the contribution workflow offline, and joining official NHL shift and play-by-play feeds locally.

---

## 1. Configure Local Folders

DeepHockeyVision reads two settings from `deephockeyvision.settings.json` at the repository root (or any path set via `DEEPHOCKEYVISION_SETTINGS`):

```json
{
  "data_root": "/data/hockey",
  "video_roots": ["/data/recordings"]
}
```

- **`data_root`** (default `~/DeepHockeyVision`): holds per-stage intermediate outputs and, when `DEEPHOCKEYVISION_MODELS` is unset, `models/`.
- **`video_roots`**: folders searched automatically for `<video root>/<NHL game id>/<file>.mp4` (or `.mkv`, `.m3u8`), with clock readings in `game_data.db` beside the video. You can also pass `--video` and `--game-db` directly to `deephockeyvision run`.
- **Environment overrides:** `HOCKEYVISION_DATA_ROOT`, `HOCKEYVISION_VIDEO_ROOTS`, `DEEPHOCKEYVISION_MODELS`, `DEEPHOCKEYVISION_DEVICE` (`cuda`, `mps`, or `cpu`), and `DEEPHOCKEYVISION_HF_DATASET` (default `marcsto/deephockeyvision-games`).

---

## 2. Process & Submit a Game to Hugging Face

Community game bundles are uploaded as Hugging Face Dataset Pull Requests—no full dataset clone required. Only validated JSON and Parquet files (`~18–25 MB`) are ever uploaded; recordings, local paths, and source filenames stay strictly local.

> **Contributor responsibility & non-affiliation:** DeepHockeyVision is an independent open-source project unaffiliated with the NHL, NHLPA, or any broadcast network, and it does not download or distribute video. By submitting a bundle, you confirm that it was generated from a lawfully obtained local recording and grant use of the processed bundle under **CC BY 4.0**.

```bash
# 1. Check which games or teams need coverage
deephockeyvision hub catalog --repo marcsto/deephockeyvision-games --team MTL --season 2026

# 2. Run the full pipeline on your local recording (requires PaddlePaddle + `pip install -e ".[clock]"` when no clock DB exists)
deephockeyvision run --game-id 2026020058 --video /path/to/recording.mp4

# 3. Export the portable schema 0.6.0 bundle and validate locally
deephockeyvision export --game-id 2026020058 --out ./games
deephockeyvision validate ./games/2026020058/runs/<run_id>

# 4. Submit as a Hugging Face Dataset Pull Request (requires `hf auth login` or HF_TOKEN)
deephockeyvision hub submit --repo marcsto/deephockeyvision-games \
  --bundle ./games/2026020058/runs/<run_id> --contributor <your_handle>
```

### What happens after submission?

1. **Local preflight:** `hub submit` runs `validate` locally before uploading anything, checking schema types, SHA-256 digests, monotonic timestamps, rink bounds, and minimum camera coverage (`>= 50%`).
2. **Automated Stage-1 PR merge:** A GitHub Actions workflow checks open PRs on a 15-minute schedule. It validates the submitted files as data without executing contributor code or loading pickles. Valid runs enter `catalog.json` as `unverified` and can be downloaded with `--allow-unverified`.
3. **Asynchronous Stage-2 verification:** Reference accuracy checks run asynchronously and publish neutral aggregate scores to `verification.json`, upgrading passing runs to `verified` and crediting your Hugging Face handle on the [Dataset Explorer](https://www.deephockey.com/dataset/) leaderboard.

### Downloading games

```bash
# Download the preferred verified run and verify every file's SHA-256
# (the command prints the exact downloaded run directory path)
deephockeyvision hub download --repo marcsto/deephockeyvision-games --game-id 2026020058 --out ./games

# Include runs still awaiting Stage-2 verification
deephockeyvision hub download --repo marcsto/deephockeyvision-games --game-id 2026020058 --out ./games --allow-unverified

# Open in the browser viewer (pass --video only if you also have the matching recording)
deephockeyvision view --bundle ./games/2026020058/runs/20261229_v060
```

---

## 3. Rehearse the Community Dataset Workflow Locally

Use a directory outside the code checkout for an offline review workspace. These commands operate entirely on local files so you can test submission, review, and download flows without touching Hugging Face.

### Find and stage a game

Supply an optional schedule CSV with header `game_id,away,home` (e.g. `2026020352,MTL,CAR`) so the catalog can highlight missing games even before the first submission:

```bash
deephockeyvision dataset catalog --store ../review --schedule schedule.csv --team MTL --season 2026
deephockeyvision dataset submit --store ../review --game-id 2026020352
```

- Pass `--bundle <run_dir>` instead of `--game-id` to submit an existing export.
- Pass `--contributor <handle>` (or set `DEEPHOCKEYVISION_CONTRIBUTOR`) with a public handle of up to 64 letters, digits, underscores, and hyphens starting with a letter or digit. Downloads store self-declared credit in `<game_id>/credits/<run_id>.json`.

### Review a local submission

Copy the full `sha256` from the submission receipt or catalog. Inspect teams, coverage, model versions, and `manifest.json["warnings"]` (structural validation alone does not guarantee visual tracking quality):

```bash
deephockeyvision dataset review --store ../review --sha256 <digest>
deephockeyvision dataset review --store ../review --sha256 <digest> --accept --reason "Checked coverage and teams"
```

Use `--reject --reason "..."` to decline a submission. The first accepted run becomes the default; pass `--prefer` when accepting a newer run to promote it as the new default while keeping earlier accepted runs addressable by `run_id`.

### Explore an accepted local game

```bash
deephockeyvision dataset catalog --store ../review --status available --json
deephockeyvision dataset download --store ../review --game-id 2026020352 --out ../games
deephockeyvision view --bundle <run_dir>
```

---

## 4. Join NHL Shifts and Play-by-Play Locally

After exporting or downloading a bundle, you can enrich it locally with official NHL shift charts and play-by-play events. Point `--bundle` at the directory containing `manifest.json` and choose a fresh `--out` directory outside the immutable bundle:

```bash
deephockeyvision nhl --bundle ./games/2026020058/runs/20261229_v060 --out ./joined/2026020058
```

The command fetches both NHL feeds for that `game_id`, saves the raw responses locally (never inside the contributed bundle), and writes:

| File | Contents |
| --- | --- |
| `shifts.parquet` | One row per NHL shift with a local `shift_id` and start/end seconds within the period. |
| `players_with_shifts.parquet` | All `players.parquet` rows joined with a nullable `shift_id` (requires a unique match on `player_id`, `period`, and `game_time_sec` inside a shift). |
| `plays.parquet` | NHL play-by-play events with on-ice player IDs, event details, and video alignment. Covered shots join by NHL `event_id`; other plays match a nearby clock sample within `0.5 s` in the same period. |
| `join.json` | Bundle and feed checksums, feed sources, and match counts. |

To reproduce a join offline or recover from an unavailable NHL endpoint, pass previously saved JSON files with `--shifts shifts.json` and/or `--play-by-play play_by_play.json`.

---

## 5. Provenance & Recording Metadata

In every bundle's `manifest.json`:

- `schema_version` identifies the bundle format (`0.6.0`) and `exporter` records the software digest.
- `stages` tracks `identity`, `camera`, `tracks`, `puck`, `entity_puck`, and `products` independently, along with Python/dependency versions and Git revision when available.
- `components` lists every model name, version, and SHA-256 weight digest. Re-exporting an older run preserves its original processing provenance and never stamps current versions onto old outputs.
- `input` automatically records frame rate, processing dimensions, sampling stride, and (when available) the trimmed recording's byte size and SHA-256. No contributor needs to enter broadcaster metadata; local filenames, paths, and video files are excluded by design.
