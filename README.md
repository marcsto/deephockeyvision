<div align="center">

# DeepHockeyVision

**Open-source NHL optical tracking from broadcast video — on-ice player positions, player identities, 2D/3D puck trajectories, passes, shot context, and possession.**

[![License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Weights: Apache-2.0](https://img.shields.io/badge/Weights-Apache--2.0-blue.svg)](docs/models.md)
[![Dataset: CC BY 4.0](https://img.shields.io/badge/Dataset-CC%20BY%204.0-green.svg)](https://huggingface.co/datasets/marcsto/deephockeyvision-games)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Bundle Schema 0.6.0](https://img.shields.io/badge/Bundle%20Schema-0.6.0-0ea5e9.svg)](src/deephockeyvision/bundle/SCHEMA.md)

[Benchmarks & Metrics](https://www.deephockey.com/metrics/) ·
[Interactive Dataset Explorer](https://www.deephockey.com/dataset/) ·
[3D Play Replay Studio](https://www.deephockey.com/replay/) ·
[Hugging Face Dataset](https://huggingface.co/datasets/marcsto/deephockeyvision-games) ·
[Model Suite](docs/models.md) ·
[Data Schema](src/deephockeyvision/bundle/SCHEMA.md)

</div>

---

## Showcase

<!--
  HOW TO EMBED THE LAUNCH VIDEO ON GITHUB:
  1. Open any Issue or PR comment box on GitHub.
  2. Drag and drop the <10 MB web copy (deephockeyvision_launch_showcase_github.mp4) into the editor.
  3. Paste the generated https://github.com/user-attachments/assets/<uuid> URL on its own line below.
  GitHub automatically renders a native inline HTML5 video player.
-->

*45-second walkthrough of the full pipeline — broadcast video → camera solve & 3D rink wireframe → player GroundPoint & identity → hidden-puck belief & 3D airborne trajectory → pure video-free tactical data.*

- Explore interactive 3D reconstructions built directly from these Parquet bundles in the **[DeepHockey 3D Replay Studio](https://www.deephockey.com/replay/)**.
- Browse the initial 77-game seed (30 NHL teams) and stream 2D game replays in the **[DeepHockey Dataset Explorer](https://www.deephockey.com/dataset/)**.

---

## Accuracy at a Glance

Every stage is benchmarked against held-out tracking reference data and audited across full-game NHL broadcasts. See interactive charts, six-month evolution, stage-by-stage breakdowns, and methodology at **[deephockey.com/metrics](https://www.deephockey.com/metrics/)**.

| Metric | Current Performance | What It Means on the Ice |
| --- | --- | --- |
| **Player Ice Position** | **6.0 in** median error (`7.1 in` full games · `12.8 in` p90) | Within ~half a skate blade of true `(x, y)` ice coordinates |
| **Player Identification** | **96.8%** named (`0.0%` median wrong names · `99.4%` team) | Nearly every visible skater matched to the exact NHL roster ID |
| **30 Hz Tracked Puck** | **70.7%** within 2 ft (`89.6%` precision · `0.37%` >10 ft errors) | High-precision 3D & temporal puck tracking; abstains rather than hallucinating |
| **Continuous 10 Hz Puck** | **89.4%** within 6 ft (`96.4%` full games · `86.0%` hidden-only) | Follows the play within one stick-length even through scrums & board occlusions |
| **Possession & Ownership** | **85.1%** right-call (`90.4%` full games · `98.9%` control precision) | Accurately separates controlled carries, loose battles, and turnovers |
| **Passes & Shot Setups** | **83.1%** Pre-Shot Pass F1 · **76.1%** All-Play Pass F1 | Pinpoints passer, receiver, and release spot within ~1 ft median error |

---

## Two Ways to Get Started

### 1. Use the Open Dataset (No GPU, No Video Needed)

Download verified, video-free NHL game bundles (`~18–25 MB` each, Parquet + JSON, CC BY 4.0) from [`marcsto/deephockeyvision-games`](https://huggingface.co/datasets/marcsto/deephockeyvision-games):

```bash
git clone https://github.com/marcsto/deephockeyvision.git
cd deephockeyvision
pip install -e .

# Browse available games by team or season
deephockeyvision hub catalog --repo marcsto/deephockeyvision-games --team MTL --season 2026

# Download one verified game run (verifies every file's SHA-256 and prints the run directory)
deephockeyvision hub download --repo marcsto/deephockeyvision-games --game-id 2026020058 --out ./games

# Open the interactive browser rink viewer (no video required)
deephockeyvision view --bundle ./games/2026020058/runs/20261229_v060
```

Or query Parquet tables directly in Python without installing the full pipeline:

```python
from pathlib import Path
import pyarrow.parquet as pq

run = Path("games/2026020058/runs/20261229_v060")
shots = pq.read_table(run / "shots.parquet", filters=[("has_pre_shot_pass", "=", True)])
print(shots.select(["shooter_id", "passer_id", "pass_origin_x_ft", "pass_origin_y_ft", "is_goal"]))
```

### 2. Process a Local Broadcast Recording (GPU)

Requirements: **Python 3.11+**, an accelerator build of **PyTorch** (CUDA on Windows/Linux NVIDIA GPUs, or Apple Silicon MPS — an M5 Pro processes a full game in ~4.5 hours), **`ffmpeg`** on `PATH`, and **PaddlePaddle + the `clock` extra** when processing raw video without an existing clock database.

```bash
git clone https://github.com/marcsto/deephockeyvision.git
cd deephockeyvision
pip install -e .            # core inference pipeline & viewer (install GPU PyTorch first if needed)
pip install -e ".[clock]"   # required for raw-video clock OCR (install PaddlePaddle first)

deephockeyvision models --download # download and SHA-256 verify all model weights (~441 MB)
deephockeyvision check             # verify device, ffmpeg, models, and a synthetic pass
```

Run the complete six-stage pipeline on a recorded NHL broadcast, export a portable bundle, and optionally contribute it back to the community dataset:

```bash
# Single-command full run (runs clock OCR automatically if needed)
deephockeyvision run --game-id <NHL_GAME_ID> --video <recording.mp4>

# Inspect stage status, export portable bundle, validate, and view with broadcast overlay
deephockeyvision status --game-id <NHL_GAME_ID>
deephockeyvision export --game-id <NHL_GAME_ID> --out ./games
deephockeyvision validate ./games/<NHL_GAME_ID>/runs/<run_id>
deephockeyvision view --bundle ./games/<NHL_GAME_ID>/runs/<run_id> --video <recording.mp4>

# Submit the video-free Parquet bundle as a Hugging Face Dataset Pull Request
deephockeyvision hub submit --repo marcsto/deephockeyvision-games \
  --bundle ./games/<NHL_GAME_ID>/runs/<run_id> --contributor <your_handle>
```

> **Configuration:** Model weights live in `~/DeepHockeyVision/models` (override with `DEEPHOCKEYVISION_MODELS`). Stage outputs and recording roots can be set in `deephockeyvision.settings.json` (`data_root`, `video_roots`) or via `HOCKEYVISION_DATA_ROOT` / `HOCKEYVISION_VIDEO_ROOTS`. See [`docs/contributing-games.md`](docs/contributing-games.md) for full setup, local rehearsal, and NHL shift/play-by-play joining.

---

## How the Pipeline Works

For every segment of live broadcast play, DeepHockeyVision runs a modular six-stage vision and spatio-temporal inference stack:

```mermaid
flowchart LR
  V["Broadcast Video"] --> CLK["Clock OCR<br/>(PP-OCRv5)"]
  V --> DET["Person Detector<br/>(RT-DETRv2-R50)"]
  V --> CAM["Camera & Rink<br/>(DHV-Camera)"]
  DET --> ID["Role, ID & Numbers<br/>(HomeAwayRef · Players · Numbers)"]
  DET & CAM --> XY["On-Ice XY<br/>(DHV-GroundPoint)"]
  V & CAM --> PUCK["Puck & Hidden Scene<br/>(DHV-Puck · PuckScene)"]
  XY & ID & PUCK & V --> EP["3D Puck, Ownership & Passes<br/>(DHV-EntityPuck)"]
  EP & CLK --> OUT["Zones, Shots & Bundle<br/>(DHV-Analytics → Schema 0.6.0)"]
```

### Model Suite (~441 MB Total)

All nine custom `DeepHockeyVision-*` model packs load with safe `weights_only=True` PyTorch checkpoints or pickle-free `.npz` + JSON tree ensembles. See **[`docs/models.md`](docs/models.md)** for architectures, inputs/outputs, ensemble details, hardware notes, and SHA-256 verification.

| Model | Version | Architecture | Role in the Pipeline |
| --- | --- | --- | --- |
| **DeepHockeyVision-Camera** | `1.1.0` | HRNet-W18 + pose head + analytical bundle solver | Segments 7 rink markings across all 32 NHL arenas and solves continuous 3D camera pose & homographies. |
| **DeepHockeyVision-HomeAwayRef** | `1.0.0` | ConvNeXt-Nano | Classifies each person box as dark jersey, light jersey, official, or off-ice before tracking. |
| **DeepHockeyVision-GroundPoint** | `1.1.0` | ConvNeXt-Atto + 14 3D pinhole scalars | Refines the exact on-ice point beneath a skater's body for parallax-free rink `(x, y)` projection. |
| **DeepHockeyVision-Players** | `1.0.0` | ConvNeXt-Tiny (`1,316` players + `player_numbers.json`) | Crop-based player identity and team appearance embeddings fused with NHL rosters & shift charts. |
| **DeepHockeyVision-Numbers** | `1.1.0` | ConvNeXt-Tiny split-digit reader | Color-invariant sweater-number reader that keeps identity accurate on rookies and traded players. |
| **DeepHockeyVision-Puck** | `1.0.0` | 3-frame temporal FCN + calibrated scores | Detects visible pucks across broadcast frames for 30 Hz multi-hypothesis puck tracking. |
| **DeepHockeyVision-PuckScene** | `1.0.0` | Scene occlusion prior network | Predicts where a hidden or occluded puck most likely is from full-frame player context. |
| **DeepHockeyVision-EntityPuck** | `7.4.0` | Hockey-tuned 5-ch DINOv2-S + Space-Time Transformer + 3D/Pass/Shot/TO heads | Jointly refines continuous 2D/3D puck trajectories (`z_ft`), 10 Hz ownership & control, all-play passes, pre-shot passes, and turnovers. |
| **DeepHockeyVision-Analytics** | `1.0.0` | Pickle-free GBDT ensembles (`.npz`) | Possession gap-filling, 5v5 zone-entry typing (carry vs. dump), and inferred-puck selection. |

**Third-party models (fetched automatically on first run, not redistributed):** `RT-DETRv2-R50` (`PekingU/rtdetr_v2_r50vd`, Apache-2.0) for person detection, `DINOv2-Small-Reg4` (`timm`, Apache-2.0) as the vision backbone architecture, and optional `PaddleOCR PP-OCRv5` (Apache-2.0) for broadcast clock reading.

> **Note on game IDs & reproducibility:** Roster, shift-chart, and play-by-play inputs come from public NHL game feeds, so a standard run takes `--game-id <NHL_GAME_ID>` (an experimental game-ID-free mode is planned). Two runs on different machines agree closely but are not bit-identical due to GPU arithmetic and OS video-decoder color-matrix differences (BT.601 on Windows vs. BT.709 on Linux); compare model changes on one machine.

---

## Portable Game Bundles (Schema `0.6.0`)

`deephockeyvision export` writes a self-contained, video-free bundle (`~18–25 MB` per game) consisting of **4 JSON metadata files** (`manifest.json`, `roster.json`, `segments.json`, `metrics.json`) and **9 Zstd-compressed Parquet tables**. Dense tables (`players`, `puck`, `ownership`) use **one row group per segment** so web and Python consumers can stream single segments over HTTP Range requests.

| Table | Rate / Granularity | Key Contents |
| --- | --- | --- |
| `players.parquet` & `tracks.parquet` | ~15 Hz · 1 row/track | On-ice `(x_ft, y_ft)`, speed, uncertainty, pixel boxes, team side, NHL `player_id`, name, sweater number, and identity confidence. |
| `puck.parquet` | Mixed (30 Hz + 10 Hz fills) | 2D/3D puck `(x_ft, y_ft, z_ft)` separated cleanly by `state` (`tracked`, `coasted`, `inferred`). Inferred estimates never overwrite tracked positions. |
| `ownership.parquet` | 10 Hz | Decoded puck owner and stricter puck controller, their probabilities, and turnover probability. |
| `passes.parquet` | 1 row/pass | All-play decoded completed passes: passer, receiver, origin/destination, speed, and tactical flags (`crosses_royal_road`, `to_slot`, `is_breakout`). |
| `shots.parquet` | 1 row/shot attempt | All NHL shot attempts with tracking vs. PBP coords, pre-shot pass geometry (`lateral_dy_ft`, `is_one_timer`), defensive density, and goalie positioning. |
| `events.parquet`, `camera.parquet`, `clock.parquet` | Per event / ~15 Hz / OCR ticks | Zone entries & exits with blue-line `(x_ft, y_ft)`, turnovers, possession runs, 3D camera pose & homographies, and broadcast clock sync. |

- **Complete field-by-field data dictionary:** [`src/deephockeyvision/bundle/SCHEMA.md`](src/deephockeyvision/bundle/SCHEMA.md)
- **Coordinate system:** Feet from center ice on NHL play-by-play axes (`x_ft ∈ [-100, 100]`, blue lines at `±25`, goal lines at `±89`; `y_ft ∈ [-42.5, 42.5]`; `z_ft ≥ 0` above ice). Check `roster.json["periods"]` (`home_attacks` / `away_attacks`) before attack-normalizing.
- **Initial dataset seed notes:** Launch coverage includes **77 games across 30 NHL teams** (36 from 2025–26, 41 from 2026–27; Calgary and Seattle are not yet included). 3D puck height (`z_ft`) is populated on newer runs (**32/77** seed games) and `null` on earlier runs; check `manifest.json["warnings"]` for non-blocking historical provenance notices.
- **Pass caveat:** `passes.parquet` (all-play) and `shots.parquet` (`has_pre_shot_pass`) are decoded by independent heads—do not add them together when counting total passes.
- **Local NHL shift & play-by-play join:** Run `deephockeyvision nhl --bundle <run_dir> --out <joined_dir>` to produce `shifts.parquet`, `players_with_shifts.parquet`, and `plays.parquet` locally without altering the immutable bundle.

---

## Documentation Map

- **[`docs/models.md`](docs/models.md)** — Detailed architecture, inputs/outputs, ensemble structure, and verification guide for every model.
- **[`docs/contributing-games.md`](docs/contributing-games.md)** — Configuring `deephockeyvision.settings.json`, submitting to Hugging Face, rehearsing the local dataset workflow, and running local NHL shift/PBP joins.
- **[`src/deephockeyvision/bundle/SCHEMA.md`](src/deephockeyvision/bundle/SCHEMA.md)** — Complete column-by-column schema `0.6.0` reference.
- **[`AGENTS.md`](AGENTS.md)** — Concise repository and data-convention guide for AI coding & research agents.
- **[DeepHockey.com/metrics](https://www.deephockey.com/metrics/)** — Full interactive accuracy dashboard, historical progress, and evaluation methodology.

---

## Attribution & Citation

If you use DeepHockeyVision or data from the community game dataset in a paper,
article, visualization, social media post, or project, please credit
**Marc Stogaitis at [DeepHockey.com](https://www.deephockey.com)** (for example:
`Tracking data via DeepHockeyVision — Marc Stogaitis at DeepHockey.com`).

This is a polite community request alongside the licenses below, not an
additional legal restriction. GitHub also provides a **Cite this repository**
button in the sidebar via [`CITATION.cff`](CITATION.cff):

```bibtex
@software{deephockeyvision_2026,
  title     = {DeepHockeyVision: Open-Source NHL Optical Tracking from Broadcast Video},
  author    = {Marc Stogaitis, DeepHockey.com},
  year      = {2026},
  url       = {https://github.com/marcsto/deephockeyvision},
  license   = {Apache-2.0}
}
```

## License

- **Code:** Apache License 2.0 (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).
- **Model weights:** Apache License 2.0 (distributed via Hugging Face and GitHub Releases; see [`docs/models.md`](docs/models.md) and [`NOTICE`](NOTICE)).
- **Community game bundles:** Creative Commons Attribution 4.0 International (**CC BY 4.0**).

## Disclaimer

- **Non-affiliation:** DeepHockeyVision is an independent open-source project and is not affiliated with, endorsed by, or sponsored by the National Hockey League (NHL), the NHL Players' Association (NHLPA), or any broadcast network. All team names, player names, and marks belong to their respective rights holders.
- **User responsibility:** DeepHockeyVision does not download, record, or distribute broadcast video. Users are solely responsible for supplying lawfully obtained video recordings and complying with applicable laws and terms of use when running the pipeline or contributing processed game bundles.
