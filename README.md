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
[Hugging Face Dataset](https://huggingface.co/datasets/marcsto/deephockeyvision-games) ·
[Model Weights](https://huggingface.co/marcsto/deephockeyvision-models) ·
[Model Suite](docs/models.md) ·
[Data Schema](src/deephockeyvision/bundle/SCHEMA.md) ·
[X / Twitter (@marcsto)](https://x.com/marcsto)

</div>

![Broadcast Video to Structured On-Ice (x, y) Tracking Data](docs/images/demo_video_to_rink.jpg)

---

## What is DeepHockeyVision?

Public hockey analytics has historically been limited to box scores and NHL **play-by-play (PBP)** logs—discrete snapshots recorded only when a shot, hit, penalty, or faceoff happens. Those logs can tell you *who* took a shot and roughly *where* they stood, but everything that created the chance is invisible: how the play entered the zone, where the players and goalie were positioned, who controlled the puck and for how long, whether a cross-ice pass forced the goalie to slide, and how tightly defenders closed down the lane.

**DeepHockeyVision** bridges that gap using computer vision on standard broadcast video. By analyzing video frames directly, the inference pipeline estimates on-ice coordinates for visible players and the puck, matches players to the roster when possible, and derives hockey stats and events (player- and team-level possession time, passes, pre-shot setups, zone entries/exits, and turnovers) in video-free Parquet files.

**A community effort:** Processing an entire NHL season on a single machine takes thousands of GPU hours, so DeepHockeyVision is built around a **shared open community dataset** ([`marcsto/deephockeyvision-games`](https://huggingface.co/datasets/marcsto/deephockeyvision-games), **CC BY 4.0**). Anyone with a GPU (or Apple Silicon Mac) and local NHL recordings can run the pipeline and contribute validated, video-free game bundles—working together to build open full-season tracking data for researchers, analysts, and fans.

---

## Showcase

[![Play 45s Pipeline Demo](docs/images/demo_showcase_poster.jpg)](https://www.deephockey.com/articles/images/deephockeyvision/deephockeyvision-launch-showcase.mp4)

*45-second walkthrough of the full pipeline — broadcast video → camera solve & 3D rink wireframe → player GroundPoint & identity → hidden-puck belief & 3D airborne trajectory → pure video-free tactical data.*

[Read the launch announcement](https://www.deephockey.com/articles/open-sourcing-deephockeyvision.html) · [Browse game reports](https://www.deephockey.com/games/) · [Compare teams](https://www.deephockey.com/teams/)

- Browse the initial **77-game seed (30 NHL teams)** and explore game stats in the **[DeepHockey Dataset Explorer](https://www.deephockey.com/dataset/)**.

---

## Accuracy at a Glance

Every stage is benchmarked against held-out tracking reference data and audited across full-game NHL broadcasts. See interactive charts, six-month evolution, stage-by-stage breakdowns, and methodology at **[deephockey.com/metrics](https://www.deephockey.com/metrics/)**.

*(In the table below, **p90** is the 90th-percentile error—meaning 90% of frames are at or below that error—and **F1 score** is the harmonic mean of precision and recall.)*

| Metric | Current Performance | What It Means on the Ice |
| --- | --- | --- |
| **Player Ice Position** | **6.0 in** median error (`7.1 in` full games · `12.8 in` p90) | Within ~half a skate blade of true `(x, y)` ice coordinates |
| **Player Identification** | **96.8%** named (`0.0%` median wrong names · `99.4%` team) | Most visible skaters receive a roster identity. Some remain unidentified. |
| **30 Hz Tracked Puck** | **70.7%** within 2 ft (`89.6%` precision · `0.37%` >10 ft errors) | The tracker can leave gaps when the puck disappears from view. |
| **Continuous 10 Hz Puck** | **89.4%** within 6 ft (`96.4%` full games · `86.0%` hidden-only) | Follows the play within one stick-length even when the puck isn't visible (like through scrums & board occlusions) |
| **Possession & Ownership** | **85.1%** right-call (`90.4%` full games · `98.9%` control precision) | Accurately separates controlled carries, loose battles, and turnovers |
| **Passes & Shot Setups** | **83.1%** Pre-Shot Pass F1 score · **76.1%** All-Play Pass F1 score | Pinpoints passer, receiver, and release spot within ~1 ft median error |

---

## Two Ways to Get Started

### 1. Use the Open Dataset (No GPU, No Video Needed)

Download verified, video-free NHL game bundles (`~18–25 MB` each, Parquet + JSON, CC BY 4.0) from [`marcsto/deephockeyvision-games`](https://huggingface.co/datasets/marcsto/deephockeyvision-games) using our **command-line interface (CLI)**:

```bash
git clone https://github.com/marcsto/deephockeyvision.git
cd deephockeyvision
pip install -e .

# Browse available games by team or season
deephockeyvision hub catalog --repo marcsto/deephockeyvision-games --team MTL --season 2026

# Download one verified game run (verifies every file's SHA-256 checksum and prints the run directory)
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

Requirements: **Python 3.11+**, an accelerator build of **PyTorch** (**CUDA** on Windows/Linux NVIDIA GPUs, or **MPS** on Apple Silicon Macs—an M5 Pro processes a full game in ~4.5 hours), **`ffmpeg`** on `PATH`, and **PaddlePaddle + the `clock` extra** for broadcast game-clock **optical character recognition (OCR)**.

> **Recommended recording settings:** For best tracking accuracy, capture the standard elevated NHL broadcast feed in **fullscreen `16:9` at `1920×1080` (or `1280×720`), `59.94/60 fps` progressive Constant Frame Rate (CFR) H.264**, with an unobstructed scorebug covering all periods. See **[Recommended Recording Settings](docs/contributing-games.md#1-recommended-recording-settings)** before recording (`deephockeyvision run` and `clock` also run a fast `ffprobe` preflight warning automatically).

> **Why is `.[clock]` a separate install target?** Clock OCR *is* required whenever you process a raw broadcast recording without an existing clock database (`game_data.db`). It is kept as a separate extra because (1) users who only download and analyze the open dataset never need it, and (2) `paddleocr` depends on PaddlePaddle—a separate deep-learning framework whose wheel depends on your OS and CUDA version and must be installed alongside PyTorch using PaddlePaddle's own instructions.

```bash
git clone https://github.com/marcsto/deephockeyvision.git
cd deephockeyvision
pip install -e .            # core inference pipeline & viewer (install GPU PyTorch first if needed)
pip install -e ".[clock]"   # required for raw-video clock OCR (install PaddlePaddle first)

deephockeyvision models --download # download and SHA-256 verify all model weights (~441 MB)
deephockeyvision check             # verify device, ffmpeg, models, and a synthetic pass
```

Run the complete pipeline on a recorded NHL broadcast, export a portable bundle, and optionally contribute it back to the community dataset as a Hugging Face **Pull Request (PR)**:

```bash
# Single-command full run (runs clock OCR automatically if no clock DB exists)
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

At a high level, turning a TV broadcast into hockey tracking data happens in four conceptual steps:

1. **Locate the camera on the rink:** First, we figure out where the broadcast camera sits in the arena and where it is pointing (its pan, tilt, roll, and zoom) on every frame. Having this exact 3D camera reference is what lets us convert any 2D pixel in the video into real-world `(x, y)` feet on the NHL ice surface.
2. **Find, place, and identify every player:** Next, we detect every person in the frame, filter out referees, coaches, and crowd, find the exact ice-contact spot beneath each leaning skater's skates, and determine both their team and exact NHL roster identity.
3. **Track the puck—even when it disappears:** Because a 3-inch puck constantly hides behind boards, sticks, and scrums, we combine a visual puck detector, a whole-scene occlusion model, and a spatio-temporal model that watches every skater's body language and stick motion to reconstruct continuous 2D/3D puck trajectories.
4. **Compute hockey events:** Finally, we turn frame-by-frame player and puck trajectories into hockey-meaningful outputs—who owns or controls the puck, completed passes, pre-shot setups, turnovers, and zone entries/exits.

**What are segments?** Before running vision models, the clock reader splits a full recording into **segments**—contiguous stretches of live broadcast play between whistles (from a faceoff drop until the next stoppage, typically 10–90 seconds; a full NHL game has roughly 55–70 segments). Commercials, intermissions, and stoppage delays are skipped automatically, and close-up replays/cutaways inside a segment are masked out by a camera trust guard.

```mermaid
flowchart LR
  V["Broadcast Video"] --> CLK["Clock OCR<br/>(Splits game into segments)"]
  V --> CAM["1. Camera & Rink<br/>(DHV-Camera)"]
  V --> DET["2. Person Detector<br/>(RT-DETRv2-R50)"]
  DET & CAM --> PL["2. Role, Position & ID<br/>(HomeAwayRef · GroundPoint · Players · Numbers)"]
  V & CAM --> PK["3. Visible & Hidden Puck<br/>(DHV-Puck · PuckScene)"]
  PL & PK & V --> EP["3. Joint 3D Puck, Possession & Passes<br/>(DHV-EntityPuck)"]
  EP & CLK --> OUT["4. Zone Events & Bundle<br/>(DHV-Analytics → Schema 0.6.0)"]
```

---

## Model Suite (~441 MB Total)

All nine custom `DeepHockeyVision-*` model packs load safely with PyTorch `weights_only=True` or pickle-free `.npz` + JSON tree ensembles (and stay under `5 GB` peak **GPU memory (VRAM)** per stage). Full architecture specs, versions, and SHA-256 verification live in **[`docs/models.md`](docs/models.md)** and on Hugging Face at **[`marcsto/deephockeyvision-models`](https://huggingface.co/marcsto/deephockeyvision-models)**.

### 1. Camera & Rink Registration

Before we can measure where a skater or puck is on the ice, we need to know where the broadcast camera is looking on every frame.

![DeepHockeyVision-Camera: HRNet-W18 rink-marking segmentation masks and solved 2D camera field-of-view frustum](docs/images/demo_camera.jpg)
*Real pipeline output: `DeepHockeyVision-Camera` segments rink markings directly on the broadcast frame (blue lines, circles, faceoff dots, crease, yellow kickplate) to solve the 3D camera pose and field-of-view frustum (bottom right).*

| Model | Goal | Inputs | Outputs |
| --- | --- | --- | --- |
| **DeepHockeyVision-Camera** (`1.1.0`, HRNet-W18) | Figure out where the broadcast camera is located and pointing so pixels map to rink feet. | Broadcast video frame + per-arena mount priors | 7 rink-marking masks (lines, circles, dots, creases, boards) + coarse camera pose refined into exact 3D pose and rink-to-image homography |

### 2. Player Detection, Ice Position & Identification

Once we know the camera geometry, we find every person on screen, correct for camera-angle lean so their ice position is accurate, and identify who they are. **Why do we use two separate identity models (`Players` and `Numbers`)?** `DeepHockeyVision-Players` learns how 1,316 established NHL skaters look (skating posture, gear, face/visor, jersey) so it can recognize them even when their sweater number is turned away—while `DeepHockeyVision-Numbers` reads jersey digits (`00–99`) in a jersey-color-invariant way so rookies, call-ups, and recently traded players are still named accurately when combined with NHL shift charts.

![DeepHockeyVision Player Tracking, GroundPoint rings, and Dual Identification on Cole Caufield and Nick Suzuki](docs/images/demo_players.jpg)
*Real pipeline output (`SJS @ MTL`): `GroundPoint` on-ice contact rings, skate trails, team separation (`HomeAwayRef`), and dual-model skater identification (`Players` + `Numbers` + NHL shift charts) locking onto Cole Caufield `#13` and Nick Suzuki `#14`.*

| Model | Goal | Inputs | Outputs |
| --- | --- | --- | --- |
| **RT-DETRv2-R50** *(3rd party, Apache-2.0)* | Find every person visible in the video frame. | Broadcast video frame | Bounding boxes `(x1, y1, x2, y2)` for every detected person |
| **DeepHockeyVision-HomeAwayRef** (`1.0.0`, ConvNeXt-Nano) | Separate dark-jersey skaters, light-jersey skaters, referees, and off-ice people (bench/coaches/crowd). | Cropped person image | 4-class role probabilities (`home`/dark, `away`/light, `ref`, `not_on_ice`) |
| **DeepHockeyVision-GroundPoint** (`1.1.0`, ConvNeXt-Atto) | Fix bounding-box parallax error by finding the exact ice spot under a leaning skater's center of mass. | Skater crop + 14 3D camera-geometry scalars | Refined image contact point `(u, v)` projected onto ice `(x_ft, y_ft)` |
| **DeepHockeyVision-Players** (`1.0.0`, ConvNeXt-Tiny) | Recognize known NHL skaters by appearance and gear even when numbers are obscured. | Skater crops along a tracklet | 256-dim appearance embedding, roster identity logits, and team-color scores |
| **DeepHockeyVision-Numbers** (`1.1.0`, ConvNeXt-Tiny) | Read jersey numbers (`00–99`) reliably on rookies, call-ups, and traded players regardless of jersey color. | Skater crops along a tracklet | Per-tracklet jersey-number probabilities fused with `Players` and NHL shift charts |

### 3. Puck Tracking, Hidden-Puck Inference & 3D Trajectory

A 3-inch black puck moving at 90 mph disappears behind boards, skates, and scrums constantly—so no single detector can track it alone. **Why are there three puck models?**
- **`DeepHockeyVision-Puck`** looks closely at 3 consecutive frames to spot the *actual visible disc* when it's out in the open (and abstains when it isn't visible).
- **`DeepHockeyVision-PuckScene`** zooms out to the *entire frame* when the puck is hidden, using where skaters are converging and looking to estimate a spatial probability map of where the puck probably is.
- **`DeepHockeyVision-EntityPuck`** is the joint spatio-temporal brain: it takes *all* tracked players, a hockey-tuned visual motion encoder watching sticks and body lean, plus the clues from `Puck` and `PuckScene` over time to solve continuous **3D puck height (`z_ft`)**, **10 Hz puck ownership/control**, **completed passes**, **pre-shot pass setups**, and **turnovers**.

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/demo_puckscene.jpg" alt="DeepHockeyVision-PuckScene occlusion belief heatmap" />
      <br />
      <sub><strong>PuckScene:</strong> Estimates a probability belief cloud along the boards when the puck is hidden in a scrum.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/demo_entitypuck_3d.jpg" alt="DeepHockeyVision-EntityPuck 3D airborne trajectory" />
      <br />
      <sub><strong>EntityPuck (PuckTrajNet3D):</strong> Recovers single-camera 3D airborne puck height (<code>z_ft</code>), passes, and ownership.</sub>
    </td>
  </tr>
</table>

| Model | Goal | Inputs | Outputs |
| --- | --- | --- | --- |
| **DeepHockeyVision-Puck** (`1.0.0`, 3-frame **fully convolutional network (FCN)**) | Spot the visible puck frame-by-frame without hallucinating when it is hidden. | 3 consecutive broadcast frames + camera homography | Calibrated puck heatmaps driving a 30 Hz visual puck tracker (`tracked` / `coasted`) |
| **DeepHockeyVision-PuckScene** (`1.0.0`, scene occlusion network) | Estimate where an occluded puck is hiding during board battles and scrums. | Full broadcast frame + camera homography | Spatial belief map over the ice surface (`inferred` location prior) |
| **DeepHockeyVision-EntityPuck** (`7.4.0`, 5-ch DINOv2-Small + Space-Time Transformer + 5 specialist heads) | Combine all players, stick/body motion, and puck clues over time into continuous 3D puck trajectories and play events. | Player tracks, skater motion crops, `Puck` tracks, `PuckScene` belief maps | 3D puck `(x_ft, y_ft, z_ft)`, 10 Hz owner & controller probabilities, all-play passes, pre-shot passes, and turnovers |

### 4. Game Clock & Higher-Level Hockey Analytics

![DeepHockeyVision Full Pipeline Telemetry: Possession, Passes, Zone Entries, 2D Radar, and 3D Puck Altitude](docs/images/demo_analytics.jpg)
*Real pipeline output: combining frame-level tracks and clock sync into live possession, passes, controlled zone entries, shot context, 2D rink radar, and 3D puck altitude.*

| Model | Goal | Inputs | Outputs |
| --- | --- | --- | --- |
| **PaddleOCR PP-OCRv5** *(3rd party, Apache-2.0, `.[clock]` extra)* | Read the broadcast scorebug clock to split the game into live-play segments and align video time to game time. | Broadcast video frames | `(period, game_time_sec, period_clock_remaining_sec)` in `game_data.db` & `clock.parquet` |
| **DeepHockeyVision-Analytics** (`1.0.0`, pickle-free **gradient-boosted decision trees (GBDT)**) | Turn raw possession and trajectories into clean hockey events and zone statistics. | 10 Hz ownership, player & puck tracks | Possession gap-filling, 5v5 zone-entry typing (controlled carry vs. dump-in), and inferred-puck gating |

**Third-party models (downloaded automatically on first run, not redistributed):** `RT-DETRv2-R50` (`PekingU/rtdetr_v2_r50vd`, Apache-2.0), `DINOv2-Small-Reg4` (`timm`, Apache-2.0, backbone architecture for `EntityPuck`), and `PaddleOCR PP-OCRv5` (Apache-2.0, via the `.[clock]` extra).

> **Note on reproducibility:** Two runs on different machines agree closely but are not bit-identical due to GPU arithmetic and OS video-decoder color-matrix differences (BT.601 on Windows vs. BT.709 on Linux); evaluate model changes on a single machine.

---

## Portable Game Bundles (Schema `0.6.0`)

`deephockeyvision export` writes a self-contained, video-free bundle (`~18–25 MB` per game) consisting of **4 JSON metadata files** (`manifest.json`, `roster.json`, `segments.json`, `metrics.json`) and **9 Zstd-compressed Parquet tables**. Dense tables (`players`, `puck`, `ownership`) use **one Parquet row group per live-play segment**, letting web apps and Python scripts stream a single segment over HTTP Range requests without downloading the entire game.

| Table | Rate / Granularity | Key Contents |
| --- | --- | --- |
| `players.parquet` & `tracks.parquet` | ~15 Hz · 1 row/track | On-ice `(x_ft, y_ft)`, speed, uncertainty, pixel boxes, team side, NHL `player_id`, name, sweater number, and identity confidence. |
| `puck.parquet` | Mixed (30 Hz + 10 Hz fills) | 2D/3D puck `(x_ft, y_ft, z_ft)` separated cleanly by `state` (`tracked`, `coasted`, `inferred`). Inferred estimates never overwrite tracked positions. |
| `ownership.parquet` | 10 Hz | Decoded puck owner and stricter puck controller, their probabilities, and turnover probability. |
| `passes.parquet` | 1 row/pass | All-play decoded completed passes: passer, receiver, origin/destination in Defensive (`D`), Neutral (`N`), and Offensive (`O`) zones, speed, and tactical flags (`crosses_royal_road`, `to_slot`, `is_breakout`). |
| `shots.parquet` | 1 row/shot attempt | All NHL shot attempts with optical-tracking vs. play-by-play (PBP) coords, pre-shot pass geometry (`lateral_dy_ft`, `is_one_timer`), defensive density, and goalie positioning. |
| `events.parquet`, `camera.parquet`, `clock.parquet` | Per event / ~15 Hz / OCR ticks | Zone entries & exits with blue-line `(x_ft, y_ft)`, turnovers, possession runs, 3D camera pose & homographies, and broadcast clock sync. |

- **Complete field-by-field data dictionary:** [`src/deephockeyvision/bundle/SCHEMA.md`](src/deephockeyvision/bundle/SCHEMA.md)
- **Coordinate system:** Feet from center ice on NHL play-by-play axes (`x_ft ∈ [-100, 100]`, blue lines at `±25`, goal lines at `±89`; `y_ft ∈ [-42.5, 42.5]`; `z_ft ≥ 0` above ice). Check `roster.json["periods"]` (`home_attacks` / `away_attacks`) before attack-normalizing.
- **Initial dataset seed notes:** Launch coverage includes **77 games across 30 NHL teams** (36 from 2025–26, 41 from 2026–27; Calgary and Seattle are not yet included). 76 games passed verification. Game `2026020075` is marked `partial` because there were no goals before the shootout to evaluate. 3D puck height (`z_ft`) is populated on newer runs (**32/77** seed games) and `null` on earlier runs; check `manifest.json["warnings"]` for non-blocking historical provenance notices.
- **Pass caveat:** `passes.parquet` (all-play) and `shots.parquet` (`has_pre_shot_pass`) are decoded by independent heads—do not add them together when counting total passes.
- **Local NHL shift & play-by-play join:** Run `deephockeyvision nhl --bundle <run_dir> --out <joined_dir>` to produce `shifts.parquet`, `players_with_shifts.parquet`, and `plays.parquet` locally without altering the immutable bundle.

---

## Roadmap & Looking Ahead

- **Growing the open NHL dataset:** Community contributions to expand coverage across all 32 NHL teams and full seasons.
- **Continued accuracy & speed improvements:** Ongoing model and pipeline work to make full-game inference faster on consumer GPUs and Apple Silicon Macs while pushing accuracy further on skater tracking, occluded puck tracking, 3D trajectories, passes, and game events.
- **Non-NHL game support (planned):** Today's pipeline uses public NHL roster, shift-chart, and play-by-play feeds (`--game-id <NHL_GAME_ID>`). We plan to add a game-ID-free mode so junior, college, European, and youth/rec hockey broadcasts can be tracked without NHL feeds.
- **Interactive 3D play replays (planned):** Future web visualization tools built directly on top of the open Parquet bundles and 3D puck trajectories.

---

## Documentation Map

- **[`docs/models.md`](docs/models.md)** — Detailed architecture, goals, inputs/outputs, ensemble structure, and verification guide for every model.
- **[`docs/contributing-games.md`](docs/contributing-games.md)** — Recommended recording settings, configuring `deephockeyvision.settings.json`, submitting Pull Requests to Hugging Face, rehearsing the local dataset workflow, and running local NHL shift/play-by-play joins.
- **[`src/deephockeyvision/bundle/SCHEMA.md`](src/deephockeyvision/bundle/SCHEMA.md)** — Complete column-by-column schema `0.6.0` reference.
- **[`AGENTS.md`](AGENTS.md)** — Concise repository and data-convention guide for AI coding & research agents.
- **[DeepHockey.com/metrics](https://www.deephockey.com/metrics/)** — Full interactive accuracy dashboard, historical progress, and evaluation methodology.

---

## Attribution & Citation

If you use DeepHockeyVision or data from the community game dataset in a paper,
article, visualization, social media post, or project, please credit
**Marc Stogaitis at [DeepHockey.com](https://www.deephockey.com)** (for example:
`Tracking data via DeepHockeyVision — Marc Stogaitis at DeepHockey.com`).
You can also follow project updates and hockey tracking breakdowns on X / Twitter at **[@marcsto](https://x.com/marcsto)**.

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
