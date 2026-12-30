# DeepHockeyVision Model Suite

DeepHockeyVision combines **9 custom-trained model packs (~441 MB total across 33 files + per-arena camera calibrations)** with **3 permissive third-party models** to turn standard NHL broadcast video into frame-level optical tracking, player identities, 2D/3D puck trajectories, passes, shot context, and possession.

> **Live benchmarks & evolution:** See interactive accuracy charts and stage-by-stage metrics at **[deephockey.com/metrics](https://www.deephockey.com/metrics/)**.
>
> **Integrity & safety:** Every PyTorch checkpoint loads strictly with `weights_only=True` (`model_io.load_checkpoint`), every tree ensemble ships in pickle-free `.npz` + JSON format, and `deephockeyvision models --verify` checks every file against its pinned SHA-256 in [`src/deephockeyvision/model_registry.py`](../src/deephockeyvision/model_registry.py).

---

## Architecture Overview

```mermaid
flowchart TB
  subgraph S1["Stage 1 · Detection & Clock"]
    V["Broadcast Video"] --> DET["RT-DETRv2-R50 (3rd party)<br/>Exact-frame person boxes"]
    V --> CLK["PP-OCRv5 (3rd party, optional)<br/>Broadcast scorebug clock"]
  end

  subgraph S2["Stage 2 · Camera & Rink Registration"]
    V --> CAM["DeepHockeyVision-Camera 1.1.0<br/>HRNet-W18 (7 rink features + pose head)"]
    CAM --> SOLV["Analytical Bundle Solver + P1 Smoother<br/>32-arena priors + non-broadcast trust guard"]
  end

  subgraph S3["Stage 3 · Players, GroundPoint & Identity"]
    DET --> HAR["DeepHockeyVision-HomeAwayRef 1.0.0<br/>Dark / Light / Official / Off-ice"]
    DET & SOLV --> GP["DeepHockeyVision-GroundPoint 1.1.0<br/>3D pinhole ice-contact point"]
    DET --> PL["DeepHockeyVision-Players 1.0.0<br/>Crop identity + appearance"]
    DET --> NUM["DeepHockeyVision-Numbers 1.1.0<br/>Color-invariant jersey digits"]
    HAR & GP & PL & NUM --> TRK["Physical Tracking + Shift-Chart Assignment"]
  end

  subgraph S4["Stage 4 · Puck Detection & Hidden-Puck Scene"]
    V & SOLV --> PK["DeepHockeyVision-Puck 1.0.0<br/>3-frame calibrated detector + 30 Hz tracker"]
    V & SOLV --> PS["DeepHockeyVision-PuckScene 1.0.0<br/>Full-scene occlusion belief map"]
  end

  subgraph S5["Stage 5 · Joint Spatio-Temporal EntityPuck"]
    TRK & PK & PS & V --> EP["DeepHockeyVision-EntityPuck 7.4.0<br/>5-ch DINOv2-S · Space-Time Transformer · PuckTrajNet3D<br/>Control/TO · Pre-Shot Pass · All-Play Pass · Turnover Refiners"]
  end

  subgraph S6["Stage 6 · Game Analytics & Bundle Export"]
    EP & TRK & CLK --> AN["DeepHockeyVision-Analytics 1.0.0<br/>Possession gap-fill · Zone-entry typing · Prior selector"]
    AN --> BDL["Portable Schema 0.6.0 Bundle<br/>(4 JSON + 9 Zstd Parquet tables)"]
  end
```

---

## Released Custom Models (`DeepHockeyVision-*`)

| Model | Version | Size | Backbone / Architecture | Primary Output |
| --- | --- | --- | --- | --- |
| `DeepHockeyVision-Camera` | `1.1.0` | `47.9 MB` | HRNet-W18 (7-ch seg + 3-DoF pose head) | Rink-line masks + coarse pose prior for 3D camera bundle solver |
| `DeepHockeyVision-HomeAwayRef` | `1.0.0` | `59.9 MB` | ConvNeXt-Nano | 4-class person role (`home`/dark, `away`/light, `ref`, `not_on_ice`) |
| `DeepHockeyVision-GroundPoint` | `1.1.0` | `13.9 MB` | ConvNeXt-Atto + 14 3D pinhole scalars | Parallax-free on-ice image contact point `(u, v)` per skater |
| `DeepHockeyVision-Players` | `1.0.0` | `57.0 MB` | ConvNeXt-Tiny (`256`-d embedding) + `player_numbers.json` | Roster-calibrated player ID & team-color logits |
| `DeepHockeyVision-Numbers` | `1.1.0` | `55.7 MB` | ConvNeXt-Tiny split-digit head | Color-invariant sweater numbers (`00–99`) across multi-frame tracklets |
| `DeepHockeyVision-Puck` | `1.0.0` | `7.9 MB` | 3-frame temporal FCN (`base_ch=32`) + calibration | Calibrated puck heatmaps for 30 Hz multi-hypothesis tracking |
| `DeepHockeyVision-PuckScene` | `1.0.0` | `35.8 MB` | Full-scene occlusion prior network | Spatial probability map of where a hidden puck likely sits |
| `DeepHockeyVision-EntityPuck` | `7.4.0` | `162.0 MB` | 5-ch motion DINOv2-S + Space-Time Transformer + 5 specialist heads | 3D puck `(x, y, z)`, 10 Hz ownership/control, passes, pre-shot setups, turnovers |
| `DeepHockeyVision-Analytics` | `1.0.0` | `0.9 MB` | Pickle-free GBDT ensembles (`.npz`) | Possession gap-filling, 5v5 zone-entry typing, inferred-puck gating |

---

## Deep Dive by Stage

### 1. Camera & Rink Registration — `DeepHockeyVision-Camera` (`1.1.0`)

- **Files:** `rink/hrnet_w18_v3_multiseason.pt` (`47.9 MB`) + per-arena camera-mount priors (`rink/arena_centers/arena_centers_*.json`).
- **How it works:** An HRNet-W18 multi-scale network predicts **7 rink feature masks** (blue lines, center red line, goal lines, circles, creases, boards/yellow kickplate, faceoff dots) plus a **coarse camera-pose prior** `(tx, ty, fov)`. A fast pure-NumPy analytical bundle solver refines exact 3D camera pose `(camera_x/y/z, pan, tilt, roll, fov)` locked to a shared arena mount center across the game, followed by temporal smoothing and a non-broadcast trust guard that masks replays and close-up cutaways.
- **Why multi-season distillation matters:** `1.1.0` was distilled across all 32 NHL arenas with pan-stratified neutral-zone coverage, horizontal mirror augmentation, and viewport-crop normalization for bordered broadcasts—cutting cold-solve fallbacks by over 70% on unseen games.

### 2. Role & Team Appearance — `DeepHockeyVision-HomeAwayRef` (`1.0.0`)

- **Files:** `identity/npclf_v1.pt` (`59.9 MB`).
- **How it works:** A ConvNeXt-Nano classifier runs on every detected person crop *before* physical tracking to label dark-jersey skaters, light-jersey skaters, officials, and off-ice people (coaches, bench, crowd).
- **Jersey polarity handling:** Because broadcasts vary when home teams wear white or both teams wear colored jerseys, game-level team-mode calibration pools jersey votes against sweater numbers and the NHL shift chart—automatically handling normal, reversed, and color-vs-color matchups.

### 3. On-Ice Ground Projection — `DeepHockeyVision-GroundPoint` (`1.1.0`)

- **Files:** `playerxy/v003.pt` (`13.9 MB`).
- **How it works:** Simply projecting the bottom-center of a 2D bounding box onto the ice introduces large parallax errors when players lean, skate near the boards, or are partially occluded. `GroundPoint` feeds each skater crop together with **14 flip-consistent 3D pinhole camera geometry scalars** (derived analytically from the frame's homography) into a ConvNeXt-Atto network that predicts the exact ice point beneath the player's center of mass.
- **Headline accuracy:** `6.0 in` median error (`7.1 in` across 63 full games; `12.8 in` p90)—roughly half a skate blade.

### 4. Player Identification — `DeepHockeyVision-Players` (`1.0.0`) & `DeepHockeyVision-Numbers` (`1.1.0`)

- **Files:**
  - `identity/convnext_tiny_v6_frozen/best.pt` (`57.0 MB`) + `player_numbers.json` (`0.02 MB`)
  - `identity/number_reader_v2/best.pt` (`55.7 MB`)
- **Why they ship as a set:** `DeepHockeyVision-Players` (ConvNeXt-Tiny, `256`-d embedding over `1,316` skaters) learns player appearance and builds strong tracklet evidence, while `DeepHockeyVision-Numbers` (ConvNeXt-Tiny split-digit reader trained across 3 seasons with jersey-color-invariance augmentation) reads sweater numbers directly on rookies, call-ups, and traded players. `player_numbers.json` records which sweater number each player wore during training so the identity solver knows when to defer to the digit reader + NHL shift chart rather than stale appearance priors.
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
    - `pre_shot_v001_s{1,2}.pt` (`2.0 MB`) — shot-anchored causal `PreShotPassRefiner` (`83.1%` Pre-Shot Pass F1; `86.1%` one-timer origin within 6 ft).
    - `all_pass_v002_s{1,2}.pt` (`1.2 MB`) — 30 Hz physics-and-control `AllPassRefiner` (`76.1%` All-Play Pass F1; `82.4%` precision).
    - `to_refiner_v001_s{1,2}.pt` (`0.8 MB`) — dedicated `TurnoverRefiner` for crisp giveaway/takeaway timing.

### 7. Lightweight Game Analytics — `DeepHockeyVision-Analytics` (`1.0.0`)

- **Files:** 8 compact `.npz` + JSON files (`0.9 MB` total): `gapfill_v001`, `gapfill_v002`, `entry_typing_v002`, and `prior_selector_v1`.
- **How they work:** Pure NumPy/SciPy pickle-free gradient-boosted tree ensembles that handle possession gap-filling, 5v5 zone-entry classification (controlled carry vs. dump-in), and inferred-puck admission gating.

---

## Third-Party Models

These third-party models are downloaded automatically from their upstream hosts on first run and are **not redistributed** in this repository (see [`NOTICE`](../NOTICE)):

| Model | Role | Upstream Source | License |
| --- | --- | --- | --- |
| **RT-DETRv2-R50** | Exact-frame person detector (shared across Stage 1 & Stage 2) | `PekingU/rtdetr_v2_r50vd` via Hugging Face `transformers` | Apache-2.0 |
| **DINOv2-Small-Reg4** | Vision backbone architecture for `EntityPuck` | `timm/vit_small_patch14_reg4_dinov2.lvd142m` | Apache-2.0 |
| **PaddleOCR PP-OCRv5** | Optional broadcast game-clock OCR (`pip install -e ".[clock]"`) | `paddleocr==3.3.2` (`PP-OCRv5_server_det` + `en_PP-OCRv5_mobile_rec`) | Apache-2.0 |

---

## Verification, Versioning & Hardware Notes

- **Inspect & verify installed weights:**
  ```bash
  deephockeyvision models --verify
  deephockeyvision check
  ```
- **Model location:** Defaults to `~/DeepHockeyVision/models` (or `<data_root>/models`). Override with `DEEPHOCKEYVISION_MODELS=/path/to/models`.
- **Versioning contract:** Major versions indicate a new method generation or breaking output format; minor versions indicate new weights or compatible accuracy improvements; patch versions preserve outputs. Newly exported bundles record per-stage versions and SHA-256 weight digests in `manifest.json` (some earlier seed games in the community dataset have partial historical provenance or `null` 3D `z_ft` heights, surfaced in `manifest.json["warnings"]`).
- **Hardware & determinism:** Tested on Windows and Linux NVIDIA GPUs (CUDA, typically `<5 GB` peak VRAM per stage) and Apple Silicon Macs (MPS). Small numerical differences exist across GPU architectures and OS video decoders (BT.601 on Windows vs. BT.709 on Linux), so run A/B model comparisons on a single machine.

---

## License & Disclaimer

- **License:** All nine custom `DeepHockeyVision-*` model packs, pickle-free `.npz` tree ensembles, and per-arena camera calibration priors are licensed under the **Apache License 2.0** (see [`LICENSE`](../LICENSE) and [`NOTICE`](../NOTICE)).
- **Non-affiliation:** DeepHockeyVision is an independent open-source project and is not affiliated with, endorsed by, or sponsored by the National Hockey League (NHL), the NHL Players' Association (NHLPA), or any broadcast network. All team names, player names, and marks belong to their respective rights holders.
- **User responsibility:** DeepHockeyVision does not download, record, or distribute broadcast video. Users are solely responsible for supplying lawfully obtained video recordings and complying with applicable laws and terms of use when running these models or sharing outputs.
