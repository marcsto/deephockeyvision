# DeepHockeyVision Model Suite

DeepHockeyVision combines **9 custom-trained model packs (~441 MB total across 33 files + 2 per-arena camera calibration files)** with **3 permissive third-party models** to turn standard NHL broadcast video into frame-level optical tracking, player identities, 2D/3D puck trajectories, passes, shot context, and possession.

> **Live benchmarks & evolution:** See interactive accuracy charts and stage-by-stage metrics at **[deephockey.com/metrics](https://www.deephockey.com/metrics/)**.
>
> **Integrity & safety:** Every PyTorch checkpoint loads strictly with `weights_only=True` (`model_io.load_checkpoint`), every tree ensemble ships in pickle-free `.npz` + JSON format, and `deephockeyvision models --verify` checks every file against its pinned SHA-256 checksum in [`src/deephockeyvision/model_registry.py`](../src/deephockeyvision/model_registry.py).

---

## How the Models Fit Together

![Broadcast Video to Structured On-Ice (x, y) Tracking Data](images/demo_video_to_rink.jpg)
*End-to-end translation of a single broadcast frame into structured rink `(x_ft, y_ft)` coordinates: named skaters with jersey numbers, goalie, officials (`REF`), tracked puck, and camera field of view.*

Each game recording is first split into **segments**—contiguous stretches of live play between whistles (from a faceoff drop until the next stoppage, typically 10–90 seconds; ~55–70 segments per NHL game). For every segment, the pipeline runs in four logical groups:

1. **Camera & Rink Registration** locates where the broadcast camera sits and where it is pointing so every video pixel maps to real-world `(x, y)` feet on the ice.
2. **Player Detection, Ice Position & Identification** finds every person on screen, filters out officials and off-ice people, corrects bounding-box parallax lean to the true skate-on-ice contact point, and matches each skater to the NHL roster.
3. **Puck Tracking, Hidden-Puck Inference & 3D Trajectory** combines a visible-disc detector, a whole-scene occlusion model, and a joint spatio-temporal model to reconstruct continuous 2D/3D puck motion, possession, passes, and turnovers.
4. **Game Clock & Analytics** aligns video timestamps to official game clock time and classifies higher-level hockey events like controlled zone entries vs. dump-ins.

```mermaid
flowchart TB
  subgraph S1["Stage 1 · Detection & Clock"]
    V["Broadcast Video"] --> DET["RT-DETRv2-R50 (3rd party)<br/>Exact-frame person boxes"]
    V --> CLK["PP-OCRv5 (3rd party, .[clock] extra)<br/>Broadcast scorebug clock → live-play segments"]
  end

  subgraph S2["Stage 2 · Camera & Rink Registration"]
    V --> CAM["DeepHockeyVision-Camera 1.1.0<br/>HRNet-W18 (7 rink features + pose head)"]
    CAM --> SOLV["Analytical Bundle Solver + P1 Smoother<br/>32-arena priors + non-broadcast trust guard"]
  end

  subgraph S3["Stage 3 · Players, GroundPoint & Identity"]
    DET --> HAR["DeepHockeyVision-HomeAwayRef 1.0.0<br/>Dark / Light / Official / Off-ice"]
    DET & SOLV --> GP["DeepHockeyVision-GroundPoint 1.1.0<br/>3D pinhole ice-contact point"]
    DET --> PL["DeepHockeyVision-Players 1.0.0<br/>Appearance & gear identity"]
    DET --> NUM["DeepHockeyVision-Numbers 1.1.0<br/>Color-invariant jersey digits"]
    HAR & GP & PL & NUM --> TRK["Physical Tracking + Shift-Chart Assignment"]
  end

  subgraph S4["Stage 4 · Visible & Hidden Puck Clues"]
    V & SOLV --> PK["DeepHockeyVision-Puck 1.0.0<br/>3-frame visible puck detector + 30 Hz tracker"]
    V & SOLV --> PS["DeepHockeyVision-PuckScene 1.0.0<br/>Full-scene hidden-puck belief map"]
  end

  subgraph S5["Stage 5 · Joint Spatio-Temporal EntityPuck"]
    TRK & PK & PS & V --> EP["DeepHockeyVision-EntityPuck 7.4.0<br/>5-ch DINOv2-S · Space-Time Transformer · PuckTrajNet3D<br/>Control/Turnover · Pre-Shot Pass · All-Play Pass · Turnover Refiners"]
  end

  subgraph S6["Stage 6 · Game Analytics & Bundle Export"]
    EP & TRK & CLK --> AN["DeepHockeyVision-Analytics 1.0.0<br/>Possession gap-fill · Zone-entry typing · Prior selector"]
    AN --> BDL["Portable Schema 0.6.0 Bundle<br/>(4 JSON + 9 Zstd Parquet tables)"]
  end
```

---

## Released Custom Models by Group (`DeepHockeyVision-*`)

### Group 1 · Camera & Rink Registration

![Camera and Rink Registration](images/stage_camera.svg)

![Real pipeline output: HRNet-W18 rink segmentation masks and solved camera frustum](images/demo_camera.jpg)

| Model | Version & Size | Goal | Inputs | Outputs |
| --- | --- | --- | --- | --- |
| `DeepHockeyVision-Camera` | `1.1.0` · `47.9 MB` (HRNet-W18) | Locate where the broadcast camera sits and where it is pointing so pixels convert cleanly to rink coordinates. | Broadcast frame + per-arena camera-mount priors | 7 rink-feature masks + 3-degree-of-freedom pose prior refined into exact 3D camera pose and rink-to-image homography |

### Group 2 · Player Detection, Ice Position & Identification

**Why two identity models (`Players` and `Numbers`)?** `DeepHockeyVision-Players` recognizes 1,316 established NHL skaters from body/skating appearance and gear even when their back is hidden, while `DeepHockeyVision-Numbers` reads sweater digits (`00–99`) in a jersey-color-invariant way so rookies, call-ups, and recently traded players still get identified accurately alongside NHL shift charts.

![Player Detection, GroundPoint Projection, and Dual Identification](images/stage_players.svg)

![Real pipeline output: GroundPoint rings, team separation, and dual identity lock](images/demo_players.jpg)

| Model | Version & Size | Goal | Inputs | Outputs |
| --- | --- | --- | --- | --- |
| `DeepHockeyVision-HomeAwayRef` | `1.0.0` · `59.9 MB` (ConvNeXt-Nano) | Filter out officials, coaches, and crowd and separate the two teams before tracking. | Cropped person box | 4-class role (`home`/dark, `away`/light, `ref`, `not_on_ice`) |
| `DeepHockeyVision-GroundPoint` | `1.1.0` · `13.9 MB` (ConvNeXt-Atto) | Eliminate bounding-box lean/parallax error by pinpointing the exact ice spot under each skater. | Skater crop + 14 3D pinhole camera scalars | Exact on-ice contact pixel `(u, v)` projected to rink `(x_ft, y_ft)` |
| `DeepHockeyVision-Players` | `1.0.0` · `57.0 MB` (ConvNeXt-Tiny) | Identify known skaters by appearance and gear even when jersey digits are occluded. | Skater crops along a tracklet + `player_numbers.json` | 256-dim identity embedding, roster ID logits, and team-color scores |
| `DeepHockeyVision-Numbers` | `1.1.0` · `55.7 MB` (ConvNeXt-Tiny) | Read jersey numbers (`00–99`) reliably on rookies, call-ups, and traded players. | Skater crops along a tracklet | Color-invariant split-digit probabilities (`00–99`) |

### Group 3 · Puck Tracking, Hidden-Puck Inference & 3D Trajectory

**Why three puck models (`Puck`, `PuckScene`, and `EntityPuck`)?** Because a 3-inch puck disappears constantly in broadcast hockey:
- **`DeepHockeyVision-Puck`** looks closely at 3 consecutive frames to spot the *visible* disc (and abstains when it's hidden or off-screen).
- **`DeepHockeyVision-PuckScene`** looks at the *entire frame* when the puck is hidden, using player gaze and convergence around boards/scrums to produce a spatial probability map.
- **`DeepHockeyVision-EntityPuck`** fuses all skaters, stick/body motion crops, visible `Puck` tracks, and `PuckScene` heatmaps across time to predict continuous **3D puck height (`z_ft`)**, **10 Hz puck ownership/control**, **completed passes**, **pre-shot pass setups**, and **turnovers**.

![The 3-Model Puck Stack: Puck vs PuckScene vs EntityPuck](images/stage_puck.svg)

<table>
  <tr>
    <td width="50%" align="center">
      <img src="images/demo_puckscene.jpg" alt="PuckScene occlusion belief map" />
      <br />
      <sub><strong>PuckScene:</strong> Occlusion belief cloud when the puck disappears along the boards.</sub>
    </td>
    <td width="50%" align="center">
      <img src="images/demo_entitypuck_3d.jpg" alt="EntityPuck 3D airborne puck trajectory" />
      <br />
      <sub><strong>EntityPuck:</strong> Monocular 3D airborne puck trajectory (<code>z_ft</code>), passes, and ownership.</sub>
    </td>
  </tr>
</table>

| Model | Version & Size | Goal | Inputs | Outputs |
| --- | --- | --- | --- | --- |
| `DeepHockeyVision-Puck` | `1.0.0` · `7.9 MB` (3-frame **fully convolutional network (FCN)**) | Spot the actual visible puck without hallucinating when it is occluded or off-screen. | 3 consecutive frames + camera homography | Calibrated puck heatmaps feeding a 30 Hz multi-hypothesis tracker |
| `DeepHockeyVision-PuckScene` | `1.0.0` · `35.8 MB` (scene prior network) | Guess where an occluded puck is located during board battles and scrums. | Full broadcast frame + camera homography | Spatial belief map over the ice surface |
| `DeepHockeyVision-EntityPuck` | `7.4.0` · `162.0 MB` (5-ch DINOv2-Small + Space-Time Transformer + 5 heads) | Jointly solve continuous 3D puck trajectories, possession, passes, and turnovers over time. | All skater tracks, skater motion crops, `Puck` tracks, `PuckScene` belief maps | 3D puck `(x_ft, y_ft, z_ft)`, 10 Hz owner/controller, all-play passes, pre-shot passes, turnovers |

### Group 4 · Lightweight Game Analytics

![Real pipeline output: live possession, detected events, 2D rink radar, and 3D puck altitude](images/demo_analytics.jpg)

| Model | Version & Size | Goal | Inputs | Outputs |
| --- | --- | --- | --- | --- |
| `DeepHockeyVision-Analytics` | `1.0.0` · `0.9 MB` (pickle-free **gradient-boosted decision trees (GBDT)**, `.npz`) | Turn frame-level ownership and trajectories into clean possession runs and zone-entry types. | 10 Hz ownership, player & puck features | Possession gap-fills, 5v5 zone-entry typing (controlled carry vs. dump-in), inferred-puck admission gating |

---

## Deep Dive by Stage

### 1. Camera & Rink Registration — `DeepHockeyVision-Camera` (`1.1.0`)

- **Files:** `rink/hrnet_w18_v3_multiseason.pt` (`47.9 MB`) + per-arena camera-mount priors (`rink/arena_centers/arena_centers_*.json`).
- **How it works:** An HRNet-W18 multi-scale network predicts **7 rink feature masks** (blue lines, center red line, goal lines, circles, creases, boards/yellow kickplate, faceoff dots) plus a **coarse camera-pose prior** `(tx, ty, fov)` (target center and field of view). A fast pure-NumPy analytical bundle solver refines exact 3D camera pose `(camera_x/y/z, pan, tilt, roll, fov)` locked to a shared arena mount center across the game, followed by temporal smoothing and a non-broadcast trust guard that masks replays and close-up cutaways.
- **Why multi-season distillation matters:** `1.1.0` was distilled across all 32 NHL arenas with pan-stratified neutral-zone coverage, horizontal mirror augmentation, and viewport-crop normalization for bordered broadcasts—cutting cold-solve fallbacks by over 70% on unseen games.

### 2. Role & Team Appearance — `DeepHockeyVision-HomeAwayRef` (`1.0.0`)

- **Files:** `identity/npclf_v1.pt` (`59.9 MB`).
- **How it works:** A ConvNeXt-Nano classifier runs on every detected person crop *before* physical tracking to label dark-jersey skaters, light-jersey skaters, officials, and off-ice people (coaches, bench, crowd).
- **Jersey polarity handling:** Because broadcasts vary when home teams wear white or both teams wear colored jerseys, game-level team-mode calibration pools jersey votes against sweater numbers and the NHL shift chart—automatically handling normal, reversed, and color-vs-color matchups.

### 3. On-Ice Ground Projection — `DeepHockeyVision-GroundPoint` (`1.1.0`)

- **Files:** `playerxy/v003.pt` (`13.9 MB`).
- **How it works:** Simply projecting the bottom-center of a 2D bounding box onto the ice introduces large parallax errors when players lean, skate near the boards, or are partially occluded. `GroundPoint` feeds each skater crop together with **14 flip-consistent 3D pinhole camera geometry scalars** (derived analytically from the frame's homography) into a ConvNeXt-Atto network that predicts the exact ice point beneath the player's center of mass.
- **Headline accuracy:** `6.0 in` median error (`7.1 in` across 63 full games; `12.8 in` 90th-percentile error (`p90`))—roughly half a skate blade.

### 4. Player Identification — `DeepHockeyVision-Players` (`1.0.0`) & `DeepHockeyVision-Numbers` (`1.1.0`)

- **Files:**
  - `identity/convnext_tiny_v6_frozen/best.pt` (`57.0 MB`) + `player_numbers.json` (`0.02 MB`)
  - `identity/number_reader_v2/best.pt` (`55.7 MB`)
- **Why they ship as a set:** `DeepHockeyVision-Players` (ConvNeXt-Tiny, `256`-dim embedding over `1,316` skaters) learns player appearance and builds strong tracklet evidence, while `DeepHockeyVision-Numbers` (ConvNeXt-Tiny split-digit reader trained across 3 seasons with jersey-color-invariance augmentation) reads sweater numbers directly on rookies, call-ups, and traded players. `player_numbers.json` records which sweater number each player wore during training so the identity solver knows when to defer to the digit reader + NHL shift chart rather than stale appearance priors.
- **Headline accuracy:** `96.8%` of visible skater frames correctly named across full games, with `0.0%` median wrong names (abstains cleanly when evidence is ambiguous).

### 5. Base Puck Detection & Scene Prior — `DeepHockeyVision-Puck` (`1.0.0`) & `DeepHockeyVision-PuckScene` (`1.0.0`)

- **Files:** `puck/puck_net_v012.pt` (`7.9 MB`) and `puck/occlusion_prior_v2b.pt` (`35.8 MB`).
- **How they work:**
  - **`DeepHockeyVision-Puck`** is a lightweight 3-frame temporal FCN with calibrated score mapping that detects the 3-inch puck across consecutive frames to feed a 30 Hz multi-hypothesis tracker.
  - **`DeepHockeyVision-PuckScene`** looks at the entire scene to estimate a spatial belief map of where a hidden or occluded puck most likely is (behind boards, inside scrums, or blocked by skates).
  - Tracked/coasted detections and hidden-puck inferences are kept strictly separate in `puck.parquet` (`state = "tracked" | "coasted" | "inferred"`).

### 6. Spatio-Temporal 3D Puck, Ownership & Events — `DeepHockeyVision-EntityPuck` (`7.4.0`)

- **Files:** 17 files totaling `162.0 MB` (2-seed ensembles for each neural stage + provenance manifests):
  - **Visual Motion Backbone (`hockey_dinov2s_motion_merged.pt`, `87.1 MB`):** A 5-channel micro-temporal DINOv2-Small backbone fine-tuned on hockey skater crops to encode stick position, blade orientation, body lean, and local puck motion.
  - **Entity-Puck Space-Time Transformer (`entity_puck_p6_v001_s{1,2}.pt`, `35.6 MB` + kinematics fallback `entity_puck_p1_v001_s{1,2}.pt`, `20.6 MB`):** 4-layer, 6-head space-time transformer (`d_model=192`) with a multi-scale `34×80` 2D+Time spatial grid head and bidirectional `GridToEntityFeedback` that jointly reasons over every skater, visual motion cue, and tracker hypothesis.
  - **Monocular 3D Airborne Trajectory Refiner (`traj3d_v001_s{1,2}.pt`, `13.2 MB`):** Uniform 30 Hz `PuckTrajNet3D` that lifts airborne pucks along camera rays (`z_ft`) using physical trajectory constraints while recovering brief silent stretches (`70.7%` within 2 ft at 30 Hz, `89.6%` precision, `0.37%` >10 ft errors).
  - **Control & Turnover Head (`ctrl_to_v001_s{1,2}.pt`, `1.6 MB`):** Multi-scale temporal head driving 10 Hz probability-mass possession decoding (`85.1%` right-call; `90.4%` on full games; `98.9%` control precision).
  - **Detached Event Refiners:**
    - `pre_shot_v001_s{1,2}.pt` (`2.0 MB`) — shot-anchored causal `PreShotPassRefiner` (`83.1%` Pre-Shot Pass F1 score; `86.1%` one-timer origin within 6 ft).
    - `all_pass_v002_s{1,2}.pt` (`1.2 MB`) — 30 Hz physics-and-control `AllPassRefiner` (`76.1%` All-Play Pass F1 score; `82.4%` precision).
    - `to_refiner_v001_s{1,2}.pt` (`0.8 MB`) — dedicated `TurnoverRefiner` for crisp giveaway/takeaway timing.

### 7. Lightweight Game Analytics — `DeepHockeyVision-Analytics` (`1.0.0`)

- **Files:** 8 compact `.npz` + JSON files (`0.9 MB` total): `gapfill_v001`, `gapfill_v002`, `entry_typing_v002`, and `prior_selector_v1`.
- **How they work:** Pure NumPy/SciPy pickle-free gradient-boosted decision trees (GBDT) that handle possession gap-filling, 5v5 zone-entry classification (controlled carry vs. dump-in), and inferred-puck admission gating.

---

## Third-Party Models

These third-party models are downloaded automatically from their upstream hosts on first run and are **not redistributed** in this repository (see [`NOTICE`](../NOTICE)):

| Model | Role | Upstream Source | License |
| --- | --- | --- | --- |
| **RT-DETRv2-R50** | Exact-frame person detector (shared across Stage 1 & Stage 2) | `PekingU/rtdetr_v2_r50vd` via Hugging Face `transformers` | Apache-2.0 |
| **DINOv2-Small-Reg4** | Vision backbone architecture for `EntityPuck` | `timm/vit_small_patch14_reg4_dinov2.lvd142m` | Apache-2.0 |
| **PaddleOCR PP-OCRv5** | Broadcast game-clock optical character recognition (OCR), required for raw video without an existing clock DB (`pip install -e ".[clock]"`) | `paddleocr==3.3.2` (`PP-OCRv5_server_det` + `en_PP-OCRv5_mobile_rec`) | Apache-2.0 |

---

## Verification, Versioning & Hardware Notes

- **Inspect & verify installed weights:**
  ```bash
  deephockeyvision models --download
  deephockeyvision models --verify
  deephockeyvision check
  ```
- **Model location:** Defaults to `~/DeepHockeyVision/models` (or `<data_root>/models`). Override with `DEEPHOCKEYVISION_MODELS=/path/to/models`.
- **Versioning contract:** Major versions indicate a new method generation or breaking output format; minor versions indicate new weights or compatible accuracy improvements; patch versions preserve outputs. Newly exported bundles record per-stage versions and SHA-256 weight digests in `manifest.json` (some earlier seed games in the community dataset have partial historical provenance or `null` 3D `z_ft` heights, surfaced in `manifest.json["warnings"]`).
- **Hardware & determinism:** Tested on Windows and Linux NVIDIA GPUs (CUDA, typically `<5 GB` peak GPU memory (VRAM) per stage) and Apple Silicon Macs (MPS). Small numerical differences exist across GPU architectures and OS video decoders (BT.601 on Windows vs. BT.709 on Linux), so run A/B model comparisons on a single machine.

---

## License & Disclaimer

- **License:** All nine custom `DeepHockeyVision-*` model packs, pickle-free `.npz` tree ensembles, and per-arena camera calibration priors are licensed under the **Apache License 2.0** (see [`LICENSE`](../LICENSE) and [`NOTICE`](../NOTICE)).
- **Non-affiliation:** DeepHockeyVision is an independent open-source project and is not affiliated with, endorsed by, or sponsored by the National Hockey League (NHL), the NHL Players' Association (NHLPA), or any broadcast network. All team names, player names, and marks belong to their respective rights holders.
- **User responsibility:** DeepHockeyVision does not download, record, or distribute broadcast video. Users are solely responsible for supplying lawfully obtained video recordings and complying with applicable laws and terms of use when running these models or sharing outputs.
