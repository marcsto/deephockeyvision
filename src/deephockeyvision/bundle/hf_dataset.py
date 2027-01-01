"""Hugging Face Datasets adapter for the community game catalog.

Handles single-game bundle submission (via Dataset Pull Requests), data-only
Stage-1 PR structural validation and auto-merge, catalog maintenance, and
single-game verified downloads without cloning the full repository.

All validation operates strictly on JSON and Parquet data (no pickle or
contributor code execution). Verification records live in a separate
``verification.json`` file merged into ``catalog.json``, so newly uploaded
games become browsable immediately as ``unverified`` and upgrade cleanly when
asynchronous quality checks complete.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from deephockeyvision.bundle import schema
from deephockeyvision.bundle.contribution import check_game_id, inspect_bundle

DEFAULT_REPO_ENV = "DEEPHOCKEYVISION_HF_DATASET"
DEFAULT_DATASET_REPO = "marcsto/deephockeyvision-games"
CODE_REPO_URL = "https://github.com/marcsto/deephockeyvision"
MODELS_REPO_URL = "https://huggingface.co/marcsto/deephockeyvision-models"
DATASET_BROWSER_URL = "https://www.deephockey.com/dataset/"
METRICS_URL = "https://www.deephockey.com/metrics/"
CATALOG_FILE = "catalog.json"
VERIFICATION_FILE = "verification.json"
SCHEMA_DOC_FILE = "SCHEMA.md"
CATALOG_VERSION = "1.0.0"
DATASET_LICENSE = "CC-BY-4.0"
DATASET_HOMEPAGE = "https://www.deephockey.com"
DATASET_ATTRIBUTION = "Tracking data via DeepHockeyVision — Marc Stogaitis at DeepHockey.com"
MIN_CAMERA_VALID_SHARE = 0.50

_RUN_PATH_RE = re.compile(r"^games/([0-9]{10})/runs/([A-Za-z0-9][A-Za-z0-9_-]{0,95})/([^/]+)$")
_GAME_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_DATASET_README = """---
pretty_name: DeepHockeyVision Community NHL Optical Tracking Dataset
license: cc-by-4.0
language:
  - en
task_categories:
  - other
tags:
  - hockey
  - nhl
  - sports-analytics
  - optical-tracking
  - computer-vision
  - parquet
---

# DeepHockeyVision Community Game Dataset

Portable NHL optical-tracking game bundles derived from broadcast video and exported by `deephockeyvision export` (schema `0.6.0`).

Each processed game includes frame-level player trajectories, identified NHL rosters and jersey numbers, 2D/3D puck trajectories, 10 Hz puck ownership and control predictions, decoded passes, shot-attempt context, broadcast camera homographies, and derived hockey events—packaged as Zstd-compressed Parquet tables and self-describing JSON metadata. **No raw broadcast video or private files are ever included.**

> **Complete field-by-field data dictionary:** See [`SCHEMA.md`](SCHEMA.md) for every column, Arrow type, unit, nullability rule, enum vocabulary, and JSON key across all 13 bundle files plus `catalog.json` and `verification.json`.
>
> **Links:** [Benchmarks & Metrics (DeepHockey.com)](https://www.deephockey.com/metrics/) · [Interactive Dataset Explorer](https://www.deephockey.com/dataset/) · [Code & Pipeline (GitHub)](https://github.com/marcsto/deephockeyvision) · [Model Weights (Hugging Face)](https://huggingface.co/marcsto/deephockeyvision-models) · [X / Twitter (@marcsto)](https://x.com/marcsto)

---

## Why This Dataset?

Traditional public hockey data only records discrete **play-by-play (PBP)** events (shots, hits, penalties, faceoffs)—leaving everything between events invisible. This dataset pairs open-source computer vision with a **community-driven effort** to build continuous, video-free NHL optical tracking across full seasons: anyone with a GPU (or Apple Silicon Mac) and local recordings can process games with DeepHockeyVision and contribute validated CC BY 4.0 Parquet bundles. Support for non-NHL games (junior, college, European, and youth/rec leagues) is also planned for future releases.

![Broadcast Video to Structured On-Ice (x, y) Tracking Data](https://huggingface.co/marcsto/deephockeyvision-models/resolve/main/assets/demo_video_to_rink.jpg)
*Example single-frame output stored in each Parquet bundle: raw broadcast play (left) translated into exact NHL rink `(x_ft, y_ft)` coordinates (right) with skaters, jersey numbers, goalie, officials (`REF`), tracked puck, and camera field of view (no video is ever stored in this dataset).*

---

## Tracking Accuracy at a Glance

See interactive charts, six-month evolution, stage-by-stage metrics, and evaluation methodology at **[deephockey.com/metrics](https://www.deephockey.com/metrics/)** (`p90` = 90th-percentile error; `F1 score` = harmonic mean of precision and recall):

| Metric | Current Performance | What It Means on the Ice |
| --- | --- | --- |
| **Player Ice Position** | **6.0 in** median error (`7.1 in` full games · `12.8 in` p90) | Within ~half a skate blade of true `(x, y)` ice coordinates |
| **Player Identification** | **96.8%** named (`0.0%` median wrong names · `99.4%` team) | Nearly every visible skater matched to the exact NHL roster ID |
| **30 Hz Tracked Puck** | **70.7%** within 2 ft (`89.6%` precision · `0.37%` >10 ft errors) | High-precision 3D & temporal puck tracking; abstains when the puck is off-screen or not visible rather than hallucinating |
| **Continuous 10 Hz Puck** | **89.4%** within 6 ft (`96.4%` full games · `86.0%` hidden-only) | Follows the play within one stick-length even when the puck isn't visible (like through scrums & board occlusions) |
| **Possession & Ownership** | **85.1%** right-call (`90.4%` full games · `98.9%` control precision) | Accurately separates controlled carries, loose battles, and turnovers |
| **Passes & Shot Setups** | **83.1%** Pre-Shot Pass F1 score · **76.1%** All-Play Pass F1 score | Pinpoints passer, receiver, and release spot within ~1 ft median error |

---

## Repository Layout

```text
README.md                            This dataset card
SCHEMA.md                            Full column-by-column data dictionary (schema 0.6.0)
catalog.json                         Searchable index of games, preferred runs, coverage, credits & verification
verification.json                    Stage-2 quality-verification metrics keyed by manifest SHA-256
games/<game_id>/runs/<run_id>/       Immutable per-game bundle (4 JSON + 9 Parquet files)
```

A game may have multiple runs under `games/<game_id>/runs/`. Use `catalog.json` to locate each game's `preferred_run` and `verification_status` (`verified`, `unverified`, `partial`, or `flagged`).

---

## What Each Bundle Contains

Each game is split into **segments**—contiguous stretches of live play between whistles (from a faceoff drop until the next stoppage, typically 10–90 seconds; ~55–70 segments per full NHL game). Each game run (`~18–25 MB`) contains **4 JSON files** and **9 Parquet tables**:

| File | Granularity / Rate | What It Contains |
| --- | --- | --- |
| `manifest.json` | 1 per run | Schema version, per-stage & model provenance, recording metadata (`fps`, `processing_frame_size`, `frame_stride`), coverage totals, `warnings`, and per-file SHA-256 digests. |
| `roster.json` | 1 per run | Team abbreviations, dressed players (NHL `player_id`, `name`, `sweater`, `position`, `is_goalie`), and period definitions with `home_attacks` / `away_attacks` (`+x` or `-x`). |
| `segments.json` | 1 entry per segment | Contiguous stretches of live play between whistles (`video_span_sec`, `game_clock_elapsed_span_sec`, `off_camera_spans_sec`) and per-segment coverage counts (~55–70 segments per full NHL game). |
| `metrics.json` | 1 per run | Pre-aggregated game summaries: `zone_time`, `possession` (team & per-player), `zone_entries` (5v5 carry vs. dump), and `zone_exits`. |
| `players.parquet` | ~15 Hz *(1 row group/seg)* | Per-track, per-frame ice coordinates (`x_ft`, `y_ft`), velocity/speed, `position_sd_ft`, flags (`interpolated`, `ambiguous`, `at_frame_edge`), and detector pixel boxes (`bbox_*`). Join `tracks.parquet` on `track_uid`. |
| `tracks.parquet` | 1 row per track | Track metadata (`track_uid`, `segment`, `start_frame`, `end_frame`, `role`, `team_side`, NHL `player_id`, `name`, `sweater`, `is_goalie`, `identity_confidence`/`coverage`/`purity`). |
| `puck.parquet` | Mixed *(1 row group/seg)* | Puck 2D/3D estimates (`x_ft`, `y_ft`, `z_ft` height above ice when available), velocity, and confidence separated by `state` (`tracked`, `coasted`, `inferred`). |
| `ownership.parquet` | 10 Hz *(1 row group/seg)* | Decoded puck owner (`owner_*`), stricter puck controller (`control_*`), probabilities, `turnover_prob`, `non_broadcast`, and `control_head` flag. |
| `passes.parquet` | 1 row per pass | All-play decoded completed passes: release/reception times, passer/receiver, origin/dest coords & Defensive (`D`), Neutral (`N`), and Offensive (`O`) zones, distance, flight time, `speed_mph`, `receiver_hold_s`, tactical flags (`crosses_royal_road`, `to_slot`, `is_breakout`, etc.), and `confidence`. |
| `shots.parquet` | 1 row per shot attempt | All NHL shot attempts (`goal`, `shot-on-goal`, `missed-shot`, `blocked-shot`) with optical-tracking vs. play-by-play (PBP) coords, pre-shot pass geometry (`lateral_dy_ft`, `hold_time_s`, `is_one_timer`, `release_speed_tier`), defensive context (`nearest_def_ft`, `defenders_in_shot_lane`, `n_att_in_oz`, `n_def_in_oz`), and goalie positioning (`goalie_depth_ft`, `goalie_slide_ft`, `goalie_lateral_off_ft`). |
| `camera.parquet` | ~15 Hz | Per-frame camera validity (`valid`, `valid_before_smoothing`, `interpolated`, `smoothed`), 3D camera pose (`fov_deg`, `roll_deg`, `camera_x/y/z_ft`, `target_x/y/ft`), and 3×3 `image <- rink_ft` homography (`h00`..`h22`). |
| `events.parquet` | 1 row per event | Unified log of `zone_entry`, `zone_exit`, `turnover`, `uncertain_transfer`, and `possession` runs (`video_end_sec` for durations, `kind`/`status` vocabularies, blue-line crossing coordinates & `crossing_source`). |
| `clock.parquet` | Variable (**optical character recognition (OCR)** ticks) | Broadcast scorebug OCR samples mapping `video_time_sec` to `(period, game_time_sec, period_clock_remaining_sec)`. |

Dense time-series tables (`players.parquet`, `puck.parquet`, `ownership.parquet`) are stored with **one Zstd-compressed row group per segment**, allowing clients to stream single segments over HTTP Range requests.

---

## Core Conventions & Important Caveats

- **Coordinate system (`nhl_feet_centre_v1`):** Feet from centre ice on NHL play-by-play axes (`x_ft ∈ [-100, 100]`, `+x` = right end of the main broadcast camera; `y_ft ∈ [-42.5, 42.5]`, `+y` = far boards; `z_ft >= 0` = height above ice). Blue lines are at `x = ±25`, goal lines at `x = ±89`. Coordinates are **not** attack-normalized—use `roster.json["periods"]` (`home_attacks` / `away_attacks`) to orient by period.
- **Time axes & nulls:** `video_time_sec` is exact recording time; `game_time_sec` is cumulative elapsed game time from opening face-off (`1200.0` at P2 start, `3600.0` at OT start) and is `null` (together with `period` and `period_clock_remaining_sec`) whenever the clock was unreadable. Missing values are always `null`, never `0`.
- **Sampling rates & joins:** `players.parquet` and `camera.parquet` run at frame stride (~15 Hz), `ownership.parquet` at 10 Hz, and `puck.parquet` combines tracker frames with inferred fills. Join `players ↔ tracks` on `track_uid`, join identified players to `roster.json` on `player_id`, and treat non-numeric `*_entity_id` values (e.g., `trk15_29`) strictly as segment-local anonymous track keys.
- **Do not double-count passes:** `passes.parquet` (all-play decoder) and `shots.parquet` (`has_pre_shot_pass`, shot-specific decoder) are decoded independently.
- **Tracked vs. inferred puck:** `puck.parquet` never overwrites visual observations with hidden-puck estimates—filter on `state` (`tracked`, `coasted`, `inferred`) for your use case.
- **Uncovered shots & cutaways:** `shots.parquet` includes uncovered NHL shot attempts (`covered = false`, `skip_reason`, `null` tracking fields). On non-broadcast cutaways/replays, `camera.parquet` has `valid = false` and `ownership.parquet` has `non_broadcast = true` with `null` predictions.

---

## Quickstart

### With the `deephockeyvision` CLI (recommended)

```bash
# Browse available games
deephockeyvision hub catalog --repo <org>/<dataset> --team MTL --season 2026

# Download one verified game run and verify all SHA-256 digests
deephockeyvision hub download --repo <org>/<dataset> --game-id 2026020058 --out ./games
```

Pass `--allow-unverified` to `download` if you also want runs still awaiting Stage-2 verification.

### Directly in Python (`huggingface_hub` + `pyarrow`, no pipeline install needed)

```python
import json
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO = "<org>/<dataset>"

catalog = json.load(open(hf_hub_download(REPO, "catalog.json", repo_type="dataset")))
game = catalog["games"]["2026020058"]
run_path = next(r["path"] for r in game["runs"] if r["run_id"] == game["preferred_run"])

shots_file = hf_hub_download(REPO, f"{run_path}/shots.parquet", repo_type="dataset")
shots = pq.read_table(shots_file, filters=[("has_pre_shot_pass", "=", True)])
print(shots.select(["event_id", "shooter_id", "passer_id", "lateral_dy_ft", "is_goal"]).to_pylist()[:5])
```

---

## Verification & Quality

Newly contributed runs pass automated Stage-1 structural validation (file integrity, schema types, monotonic timestamps, rink bounds, no local paths or media) and enter `catalog.json` as `unverified`. Asynchronous Stage-2 verification evaluates each run against reference goal sequences and records aggregate metrics in `verification.json` (`overall_accuracy_pct`, `player_pos_median_err_ft`, `player_pos_within_2ft_pct`, `player_id_accuracy_pct`, `puck_within_2ft_pct`, `puck_within_4ft_pct`, `timing_offset_sec`). Always inspect `manifest.json["warnings"]` and `verification.json` before combining runs across seasons or pipeline versions.

- **Initial seed coverage:** **77 games across 30 NHL teams** (36 from 2025–26, 41 from 2026–27; Calgary and Seattle are not yet included; 76 `verified`, 1 `partial` 0–0 shootout game `2026020075`).
- **3D puck heights & historical provenance:** `puck.parquet["z_ft"]` is populated on newer runs (**32/77** seed games) and `null` on earlier runs. Earlier seed runs may also carry non-blocking provenance notices in `manifest.json["warnings"]` (verification measures tracking accuracy and does not require complete legacy metadata).

---

## Attribution, License & Disclaimer

- **License:** This dataset is licensed under **CC-BY-4.0** (Creative Commons Attribution 4.0 International). The DeepHockeyVision inference code and model weights are licensed separately under **Apache-2.0**.
- **Attribution:** If you use this dataset in a paper, article, visualization, social media post, or project, please credit **Marc Stogaitis at [DeepHockey.com](https://www.deephockey.com)** (for example: `Tracking data via DeepHockeyVision — Marc Stogaitis at DeepHockey.com`). When featuring specific community-contributed games, you are also encouraged to credit the contributor handle listed in `catalog.json`.
- **Follow:** Follow project updates and hockey tracking breakdowns on X / Twitter at [@marcsto](https://x.com/marcsto).
- **Non-affiliation:** DeepHockeyVision is an independent open-source project and is not affiliated with, endorsed by, or sponsored by the National Hockey League (NHL), the NHL Players' Association (NHLPA), or any broadcast network. All team names, player names, and marks belong to their respective rights holders.
- **User & contributor responsibility:** This dataset contains only processed, video-free tracking outputs (Parquet and JSON)—never raw broadcast video. Contributors are solely responsible for ensuring that any submitted game bundle was generated from a lawfully obtained recording, and users are responsible for complying with applicable laws and terms of use when using this dataset.

```bibtex
@dataset{deephockeyvision_community_dataset,
  title     = {DeepHockeyVision Community NHL Optical Tracking Dataset},
  author    = {Marc Stogaitis, DeepHockey.com},
  year      = {2026},
  url       = {https://www.deephockey.com},
  license   = {CC-BY-4.0}
}
```
"""


def dataset_readme_text(repo_id: str = DEFAULT_DATASET_REPO) -> str:
    """Return the canonical Hugging Face dataset card (README.md) content."""
    target = repo_id.strip() if repo_id and repo_id.strip() else DEFAULT_DATASET_REPO
    return _DATASET_README.replace("<org>/<dataset>", target)


def schema_doc_text() -> str:
    """Return the canonical bundle schema data dictionary (SCHEMA.md) content."""
    return Path(__file__).with_name(SCHEMA_DOC_FILE).read_text(encoding="utf-8")


def _clean_game_date(value: str | None) -> str | None:
    if not value:
        return None
    text = str(value).strip()[:10]
    return text if _GAME_DATE_RE.fullmatch(text) else None


def _lookup_nhl_game_date(game_id: str) -> str | None:
    """Best-effort lookup of YYYY-MM-DD game date from the public NHL API."""
    try:
        import urllib.request

        req = urllib.request.Request(
            f"https://api-web.nhle.com/v1/gamecenter/{game_id}/play-by-play",
            headers={"User-Agent": "DeepHockeyVision/0.1"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status == 200:
                return _clean_game_date(json.loads(resp.read().decode("utf-8")).get("gameDate"))
    except Exception:
        return None
    return None


def _is_real_hf_client(api) -> bool:
    if api is None:
        return True
    try:
        from huggingface_hub import HfApi
        return isinstance(api, HfApi)
    except Exception:
        return False


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _season_label(game_id: str) -> str:
    year = int(game_id[:4])
    return f"{year}-{str(year + 1)[-2:]}"


def _hf_api(token: str | None = None, api=None):
    if api is not None:
        return api
    from huggingface_hub import HfApi

    return HfApi(token=token)


def _download_json(repo_id: str, filename: str, *, revision: str = "main",
                   token: str | None = None, api=None) -> dict | None:
    if api is not None and hasattr(api, "read_json"):
        return api.read_json(repo_id, filename, revision=revision)
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError

    try:
        local = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            revision=revision,
            token=token,
        )
    except (EntryNotFoundError, HfHubHTTPError) as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if isinstance(exc, EntryNotFoundError) or status == 404:
            return None
        raise
    return json.loads(Path(local).read_text(encoding="utf-8"))


def _empty_catalog(repo_id: str) -> dict:
    return {
        "catalog_version": CATALOG_VERSION,
        "repo_id": repo_id,
        "license": DATASET_LICENSE,
        "homepage": DATASET_HOMEPAGE,
        "attribution": DATASET_ATTRIBUTION,
        "updated_utc": _now_utc(),
        "games": {},
        "contributors": [],
    }


def _empty_verification(repo_id: str) -> dict:
    return {
        "verification_version": CATALOG_VERSION,
        "repo_id": repo_id,
        "updated_utc": _now_utc(),
        "runs": {},
    }


def _json_bytes(doc: dict) -> bytes:
    return (json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _check_structural_floors(receipt: dict, *, min_camera_valid_share: float = MIN_CAMERA_VALID_SHARE) -> None:
    cov = receipt.get("coverage") or {}
    cam_share = cov.get("camera_valid_share")
    if cam_share is None or float(cam_share) < min_camera_valid_share:
        pct = 0.0 if cam_share is None else 100.0 * float(cam_share)
        raise ValueError(
            f"camera_valid_share {pct:.1f}% is below the {100.0 * min_camera_valid_share:.0f}% minimum"
        )
    if int(cov.get("segments") or 0) < 1:
        raise ValueError("bundle must contain at least one processed segment")


def _check_catalog_conflicts(catalog_doc: dict | None, receipt: dict) -> None:
    game = (catalog_doc or {}).get("games", {}).get(receipt["game_id"])
    if not game:
        return
    if (game.get("away"), game.get("home")) != (receipt["away"], receipt["home"]):
        raise ValueError(
            f"teams {receipt['away']}@{receipt['home']} conflict with catalog {game.get('away')}@{game.get('home')}"
        )
    for existing in game.get("runs") or []:
        if str(existing.get("run_id", "")).lower() == receipt["run_id"].lower():
            raise ValueError(f"duplicate run_id {receipt['game_id']}/{receipt['run_id']}")
        if existing.get("payload_sha256") == receipt["payload_sha256"]:
            raise ValueError(f"duplicate payload of {receipt['game_id']}/{existing.get('run_id')}")


def _pick_preferred(runs: list[dict]) -> str | None:
    if not runs:
        return None
    rank = {"verified": 3, "unverified": 2, "partial": 1, "flagged": 0}
    best = max(
        runs,
        key=lambda r: (
            rank.get((r.get("verification") or {}).get("status") or "unverified", 1),
            str(r.get("schema_version") or ""),
            str(r.get("submitted_utc") or ""),
            str(r.get("run_id") or ""),
        ),
    )
    return best["run_id"]


def _recompute_summary(catalog_doc: dict, verification_doc: dict | None) -> dict:
    ver_runs = (verification_doc or {}).get("runs") or {}
    contrib_games: dict[str, set[str]] = defaultdict(set)
    contrib_verified: dict[str, set[str]] = defaultdict(set)
    contrib_runs: dict[str, int] = defaultdict(int)
    contrib_scores: dict[str, list[float]] = defaultdict(list)

    for gid, game in sorted(catalog_doc.get("games", {}).items()):
        runs = game.get("runs") or []
        for run in runs:
            vrec = ver_runs.get(run["sha256"])
            if vrec:
                run["verification"] = dict(vrec)
            elif not run.get("verification"):
                run["verification"] = {"status": "unverified"}
            handle = run.get("contributor")
            if handle:
                contrib_runs[handle] += 1
                contrib_games[handle].add(gid)
                v = run.get("verification") or {}
                if v.get("status") == "verified":
                    contrib_verified[handle].add(gid)
                    score = (v.get("metrics") or {}).get("overall_accuracy_pct")
                    if score is not None:
                        contrib_scores[handle].append(float(score))

        pref = _pick_preferred(runs)
        game["preferred_run"] = pref
        pref_run = next((r for r in runs if r["run_id"] == pref), None)
        game["verification_status"] = (
            (pref_run.get("verification") or {}).get("status", "unverified") if pref_run else "missing"
        )
        if pref_run:
            game["preferred_verification"] = pref_run.get("verification")
            game["preferred_coverage"] = pref_run.get("coverage")
            game["preferred_contributor"] = pref_run.get("contributor")
            game["preferred_schema"] = pref_run.get("schema_version")
            if pref_run.get("game_date"):
                game["game_date"] = pref_run["game_date"]
        if not game.get("game_date"):
            any_date = next((r.get("game_date") for r in runs if r.get("game_date")), None)
            if any_date:
                game["game_date"] = any_date

    contributors = []
    for handle in sorted(
        contrib_runs,
        key=lambda h: (-len(contrib_verified[h]), -len(contrib_games[h]), -contrib_runs[h], h.lower()),
    ):
        scores = contrib_scores[handle]
        contributors.append({
            "handle": handle,
            "verified_games": len(contrib_verified[handle]),
            "games": len(contrib_games[handle]),
            "runs": contrib_runs[handle],
            "avg_accuracy_pct": round(sum(scores) / len(scores), 1) if scores else None,
        })
    catalog_doc["license"] = DATASET_LICENSE
    catalog_doc["homepage"] = DATASET_HOMEPAGE
    catalog_doc["attribution"] = DATASET_ATTRIBUTION
    catalog_doc["contributors"] = contributors
    catalog_doc["updated_utc"] = _now_utc()
    return catalog_doc


def _catalog_run_entry(receipt: dict, *, contributor: str | None, pr_num: int | None = None,
                       submitted_utc: str | None = None, game_date: str | None = None,
                       verification: dict | None = None) -> dict:
    cov = receipt.get("coverage") or {}
    return {
        "run_id": receipt["run_id"],
        "path": f"games/{receipt['game_id']}/runs/{receipt['run_id']}",
        "sha256": receipt["sha256"],
        "payload_sha256": receipt["payload_sha256"],
        "schema_version": receipt["schema_version"],
        "bytes": receipt["bytes"],
        "contributor": contributor,
        "pr_num": pr_num,
        "submitted_utc": submitted_utc or _now_utc(),
        "game_date": game_date,
        "coverage": {
            "segments": cov.get("segments"),
            "camera_frames": cov.get("camera_frames"),
            "camera_valid_frames": cov.get("camera_valid_frames"),
            "camera_valid_share": cov.get("camera_valid_share"),
            "player_rows": cov.get("player_rows"),
            "tracks": cov.get("tracks"),
            "puck_tracked_frames": cov.get("puck_tracked_frames"),
            "puck_coasted_frames": cov.get("puck_coasted_frames"),
            "puck_inferred_frames": cov.get("puck_inferred_frames"),
            "puck_height_frames": cov.get("puck_height_frames"),
            "passes": cov.get("passes"),
            "shots": cov.get("shots"),
            "shots_covered": cov.get("shots_covered"),
            "pre_shot_passes": cov.get("pre_shot_passes"),
        },
        "warnings": receipt.get("warnings") or [],
        "verification": verification or {"status": "unverified"},
    }


def init_repo(repo_id: str, *, private: bool = True, token: str | None = None, api=None) -> dict:
    """Create the Hugging Face dataset repository (private by default) and seed catalog files."""
    client = _hf_api(token=token, api=api)
    url = client.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    existing = set(client.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    ops = []
    from huggingface_hub import CommitOperationAdd

    if "README.md" not in existing:
        ops.append(CommitOperationAdd("README.md", dataset_readme_text(repo_id).encode("utf-8")))
    if SCHEMA_DOC_FILE not in existing:
        ops.append(CommitOperationAdd(SCHEMA_DOC_FILE, schema_doc_text().encode("utf-8")))
    if CATALOG_FILE not in existing:
        ops.append(CommitOperationAdd(CATALOG_FILE, _json_bytes(_empty_catalog(repo_id))))
    if VERIFICATION_FILE not in existing:
        ops.append(CommitOperationAdd(VERIFICATION_FILE, _json_bytes(_empty_verification(repo_id))))
    if ops:
        client.create_commit(
            repo_id=repo_id,
            repo_type="dataset",
            operations=ops,
            commit_message="Initialize DeepHockeyVision dataset catalog",
        )
    return {"repo_id": repo_id, "url": str(url), "private": bool(private), "seeded_files": len(ops)}


def sync_docs(
    repo_id: str,
    *,
    refresh_catalog: bool = False,
    token: str | None = None,
    api=None,
) -> dict:
    """Publish the latest dataset card (README.md) and data dictionary (SCHEMA.md) to an HF repo."""
    client = _hf_api(token=token, api=api)
    from huggingface_hub import CommitOperationAdd

    ops = [
        CommitOperationAdd("README.md", dataset_readme_text(repo_id).encode("utf-8")),
        CommitOperationAdd(SCHEMA_DOC_FILE, schema_doc_text().encode("utf-8")),
    ]
    updated = ["README.md", SCHEMA_DOC_FILE]
    if refresh_catalog:
        cat = _download_json(repo_id, CATALOG_FILE, token=token, api=api) or _empty_catalog(repo_id)
        ver = _download_json(repo_id, VERIFICATION_FILE, token=token, api=api) or _empty_verification(repo_id)
        _recompute_summary(cat, ver)
        ops.append(CommitOperationAdd(CATALOG_FILE, _json_bytes(cat)))
        updated.append(CATALOG_FILE)

    client.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        operations=ops,
        commit_message="Update dataset card and schema documentation",
    )
    return {"repo_id": repo_id, "updated_files": updated}


def submit(
    repo_id: str,
    bundle: Path,
    *,
    contributor: str | None = None,
    min_camera_valid_share: float = MIN_CAMERA_VALID_SHARE,
    token: str | None = None,
    api=None,
) -> dict:
    """Validate a local bundle and upload it as a Hugging Face Dataset Pull Request."""
    bundle = Path(bundle)
    receipt = inspect_bundle(bundle)
    _check_structural_floors(receipt, min_camera_valid_share=min_camera_valid_share)

    client = _hf_api(token=token, api=api)
    cat = _download_json(repo_id, CATALOG_FILE, token=token, api=api)
    _check_catalog_conflicts(cat, receipt)

    allowed = sorted(schema.bundle_files(receipt["schema_version"]))
    path_in_repo = f"games/{receipt['game_id']}/runs/{receipt['run_id']}"
    who = contributor
    if not who:
        try:
            who = (client.whoami() or {}).get("name")
        except Exception:
            who = None

    cov = receipt.get("coverage") or {}
    cam_pct = 100.0 * float(cov.get("camera_valid_share") or 0.0)
    pr_title = f"Add {receipt['game_id']} ({receipt['away']} @ {receipt['home']}) run {receipt['run_id']}"
    pr_desc = (
        f"Automated bundle submission for NHL game `{receipt['game_id']}` ({receipt['away']} @ {receipt['home']}).\n\n"
        f"- **Run ID:** `{receipt['run_id']}`\n"
        f"- **Schema:** `{receipt['schema_version']}`\n"
        f"- **Manifest SHA-256:** `{receipt['sha256']}`\n"
        f"- **Size:** {receipt['bytes'] / (1024 * 1024):.1f} MB\n"
        f"- **Coverage:** {cov.get('segments')} segments, {cam_pct:.1f}% valid camera, "
        f"{cov.get('passes', 0)} passes, {cov.get('shots_covered', 0)}/{cov.get('shots', 0)} shots\n"
        f"- **License:** CC-BY-4.0 (contributor grants CC-BY-4.0 for this bundle)\n"
    )
    if who:
        pr_desc += f"- **Contributor:** `@{who}`\n"

    info = client.upload_folder(
        folder_path=str(bundle),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=allowed,
        commit_message=pr_title,
        commit_description=pr_desc,
        create_pr=True,
    )
    pr_url = getattr(info, "pr_url", None)
    pr_num = None
    if pr_url:
        m = re.search(r"/discussions/(\d+)$", str(pr_url))
        if m:
            pr_num = int(m.group(1))
    # Hugging Face may create upload PRs in "draft" state; publish immediately so Stage-1 can merge.
    if pr_num is not None and hasattr(client, "change_discussion_status"):
        try:
            details = client.get_discussion_details(repo_id=repo_id, discussion_num=pr_num, repo_type="dataset")
            if getattr(details, "status", None) == "draft":
                client.change_discussion_status(
                    repo_id=repo_id, discussion_num=pr_num, new_status="open", repo_type="dataset"
                )
        except Exception:
            pass
    return {
        "repo_id": repo_id,
        "path_in_repo": path_in_repo,
        "pr_url": pr_url,
        "pr_num": pr_num,
        "commit_url": getattr(info, "commit_url", None),
        "contributor": who,
        "receipt": receipt,
    }


def _pr_diff_paths(client, repo_id: str, pr_num: int, details=None) -> tuple[list[str], list[str]]:
    """Return (added_paths, modified_or_deleted_paths) for one PR against its exact base commit."""
    if details is None:
        details = client.get_discussion_details(repo_id=repo_id, discussion_num=pr_num, repo_type="dataset")

    # Prefer exact base-commit blob comparison (immune to concurrent PR merges on main).
    if hasattr(client, "list_repo_commits") and hasattr(client, "list_repo_tree"):
        pr_oids = {
            getattr(ev, "oid", None)
            for ev in (getattr(details, "events", None) or [])
            if getattr(ev, "type", None) == "commit"
        }
        pr_oids.discard(None)
        commits = list(client.list_repo_commits(repo_id=repo_id, repo_type="dataset", revision=f"refs/pr/{pr_num}"))
        base_oid = next((c.commit_id for c in commits if c.commit_id not in pr_oids), None)
        if base_oid is not None:
            def _tree_blobs(rev: str) -> dict[str, str | None]:
                return {
                    f.path: getattr(f, "blob_id", None)
                    for f in client.list_repo_tree(repo_id=repo_id, repo_type="dataset", revision=rev, recursive=True)
                    if hasattr(f, "size")
                }

            base_tree = _tree_blobs(base_oid)
            pr_tree = _tree_blobs(f"refs/pr/{pr_num}")
            added = sorted(set(pr_tree) - set(base_tree))
            deleted = sorted(set(base_tree) - set(pr_tree))
            modified = sorted(p for p in (set(pr_tree) & set(base_tree)) if pr_tree[p] != base_tree[p])
            return added, sorted(set(deleted) | set(modified))

    # Fallback for lightweight test mocks without commit-tree APIs
    main_files = set(client.list_repo_files(repo_id=repo_id, repo_type="dataset", revision="main"))
    pr_files = set(client.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=f"refs/pr/{pr_num}"))
    added = sorted(pr_files - main_files)
    deleted = sorted(main_files - pr_files)
    diff_text = getattr(details, "diff", None) or ""
    touched = set(added)
    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            touched.add(line[6:].strip())
        elif line.startswith("--- a/"):
            p = line[6:].strip()
            if p != "/dev/null" and p in main_files:
                deleted.append(p)
    return sorted(touched), sorted(set(deleted))


def validate_pr(
    repo_id: str,
    pr_num: int,
    *,
    auto_merge: bool = False,
    min_camera_valid_share: float = MIN_CAMERA_VALID_SHARE,
    comment: bool = True,
    token: str | None = None,
    api=None,
) -> dict:
    """Run Stage-1 data-only structural validation on an HF Dataset PR, optionally auto-merging."""
    client = _hf_api(token=token, api=api)
    details = client.get_discussion_details(repo_id=repo_id, discussion_num=pr_num, repo_type="dataset")
    author = getattr(details, "author", None)
    status = getattr(details, "status", None)
    if status and status not in ("open", "draft"):
        return {"repo_id": repo_id, "pr_num": pr_num, "status": status, "valid": False,
                "reason": f"PR #{pr_num} is {status}, not open"}

    problems: list[str] = []
    receipt: dict | None = None
    game_id: str | None = None
    run_id: str | None = None
    run_prefix: str | None = None

    try:
        touched, disallowed_mod = _pr_diff_paths(client, repo_id, pr_num, details=details)
        if disallowed_mod:
            problems.append(f"PR modifies or deletes existing files: {disallowed_mod[:5]}")
        if not touched:
            problems.append("PR adds no files")
        parsed_runs: set[tuple[str, str]] = set()
        filenames: set[str] = set()
        for rel in touched:
            m = _RUN_PATH_RE.match(rel)
            if not m:
                problems.append(f"disallowed path outside games/<game_id>/runs/<run_id>/: {rel}")
                continue
            parsed_runs.add((m.group(1), m.group(2)))
            filenames.add(m.group(3))
        if len(parsed_runs) != 1:
            problems.append(f"PR must contain exactly one game run, found {sorted(parsed_runs)}")
        elif not problems:
            game_id, run_id = next(iter(parsed_runs))
            run_prefix = f"games/{game_id}/runs/{run_id}"
            with TemporaryDirectory() as tmp:
                stage_root = Path(tmp)
                if api is not None and hasattr(api, "download_pr_files"):
                    api.download_pr_files(repo_id, pr_num, run_prefix, stage_root)
                else:
                    from huggingface_hub import snapshot_download

                    snapshot_download(
                        repo_id=repo_id,
                        repo_type="dataset",
                        revision=f"refs/pr/{pr_num}",
                        allow_patterns=[f"{run_prefix}/*"],
                        local_dir=str(stage_root),
                        token=token,
                    )
                staged_run = stage_root / run_prefix
                receipt = inspect_bundle(staged_run)
                if receipt["game_id"] != game_id or receipt["run_id"] != run_id:
                    problems.append(
                        f"manifest {receipt['game_id']}/{receipt['run_id']} does not match path {game_id}/{run_id}"
                    )
                _check_structural_floors(receipt, min_camera_valid_share=min_camera_valid_share)
                cat = _download_json(repo_id, CATALOG_FILE, token=token, api=api)
                _check_catalog_conflicts(cat, receipt)
    except Exception as exc:
        problems.append(str(exc))

    valid = not problems and receipt is not None
    merged = False
    if valid and auto_merge:
        if status == "draft" and hasattr(client, "change_discussion_status"):
            client.change_discussion_status(
                repo_id=repo_id, discussion_num=pr_num, new_status="open", repo_type="dataset"
            )
        client.merge_pull_request(
            repo_id=repo_id,
            discussion_num=pr_num,
            repo_type="dataset",
            comment="Stage-1 structural validation passed; auto-merged as unverified community run.",
        )
        merged = True
        _append_merged_run_to_catalog(
            repo_id,
            receipt,
            contributor=author,
            pr_num=pr_num,
            token=token,
            api=api,
        )

    if comment and not merged:
        if valid:
            cov = receipt.get("coverage") or {}
            body = (
                f"**Stage-1 Structural Validation: PASS**\n\n"
                f"- Game `{receipt['game_id']}` ({receipt['away']} @ {receipt['home']}), run `{receipt['run_id']}`\n"
                f"- Schema `{receipt['schema_version']}`, manifest SHA-256 `{receipt['sha256'][:16]}...`\n"
                f"- Coverage: {cov.get('segments')} segments, "
                f"{100.0 * float(cov.get('camera_valid_share') or 0.0):.1f}% valid camera\n"
                f"- Ready to merge as `unverified` (queued for Stage-2 quality verification)."
            )
        else:
            bullets = "\n".join(f"- {p}" for p in problems)
            body = f"**Stage-1 Structural Validation: FAIL**\n\n{bullets}\n"
        try:
            client.comment_discussion(repo_id=repo_id, discussion_num=pr_num, comment=body, repo_type="dataset")
        except Exception:
            pass

    return {
        "repo_id": repo_id,
        "pr_num": pr_num,
        "author": author,
        "valid": valid,
        "merged": merged,
        "problems": problems,
        "receipt": receipt,
    }


def _append_merged_run_to_catalog(
    repo_id: str,
    receipt: dict,
    *,
    contributor: str | None,
    pr_num: int | None,
    game_date: str | None = None,
    token: str | None = None,
    api=None,
) -> dict:
    client = _hf_api(token=token, api=api)
    cat = _download_json(repo_id, CATALOG_FILE, token=token, api=api) or _empty_catalog(repo_id)
    ver = _download_json(repo_id, VERIFICATION_FILE, token=token, api=api) or _empty_verification(repo_id)
    gid = receipt["game_id"]
    game = cat.setdefault("games", {}).setdefault(gid, {
        "game_id": gid,
        "season": _season_label(gid),
        "away": receipt["away"],
        "home": receipt["home"],
        "runs": [],
    })
    resolved_date = _clean_game_date(game_date) or _clean_game_date(game.get("game_date"))
    if resolved_date is None and _is_real_hf_client(api):
        resolved_date = _lookup_nhl_game_date(gid)
    if resolved_date:
        game["game_date"] = resolved_date
    runs = [r for r in (game.get("runs") or []) if r.get("run_id") != receipt["run_id"]]
    runs.append(_catalog_run_entry(receipt, contributor=contributor, pr_num=pr_num, game_date=resolved_date))
    game["runs"] = runs
    _recompute_summary(cat, ver)

    from huggingface_hub import CommitOperationAdd

    client.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        operations=[CommitOperationAdd(CATALOG_FILE, _json_bytes(cat))],
        commit_message=f"Update catalog for {gid}/{receipt['run_id']} (PR #{pr_num})",
    )
    return cat


def validate_open_prs(
    repo_id: str,
    *,
    auto_merge: bool = False,
    min_camera_valid_share: float = MIN_CAMERA_VALID_SHARE,
    token: str | None = None,
    api=None,
) -> list[dict]:
    """Validate (and optionally auto-merge) every open PR on the HF dataset."""
    client = _hf_api(token=token, api=api)
    results = []
    open_prs = sorted(
        client.get_repo_discussions(
            repo_id=repo_id,
            repo_type="dataset",
            discussion_type="pull_request",
            discussion_status="open",
        ),
        key=lambda d: int(d.num),
    )
    for disc in open_prs:
        results.append(
            validate_pr(
                repo_id,
                int(disc.num),
                auto_merge=auto_merge,
                min_camera_valid_share=min_camera_valid_share,
                token=token,
                api=api,
            )
        )
    return results


def publish_verification(
    repo_id: str,
    updates: dict[str, dict],
    *,
    token: str | None = None,
    api=None,
) -> dict:
    """Merge Stage-2 verification records (keyed by manifest SHA-256) into verification.json & catalog.json."""
    client = _hf_api(token=token, api=api)
    ver = _download_json(repo_id, VERIFICATION_FILE, token=token, api=api) or _empty_verification(repo_id)
    cat = _download_json(repo_id, CATALOG_FILE, token=token, api=api) or _empty_catalog(repo_id)
    runs_map = ver.setdefault("runs", {})
    for sha, record in updates.items():
        if not re.fullmatch(r"[0-9a-f]{64}", str(sha)):
            raise ValueError(f"invalid manifest sha256 key: {sha!r}")
        runs_map[sha] = dict(record)
    ver["updated_utc"] = _now_utc()
    _recompute_summary(cat, ver)

    from huggingface_hub import CommitOperationAdd

    client.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        operations=[
            CommitOperationAdd(VERIFICATION_FILE, _json_bytes(ver)),
            CommitOperationAdd(CATALOG_FILE, _json_bytes(cat)),
        ],
        commit_message=f"Update Stage-2 verification ({len(updates)} run(s))",
    )
    return {"updated": len(updates), "total_verified_records": len(runs_map)}


def fetch_catalog(
    repo_id: str,
    *,
    season: str | None = None,
    team: str | None = None,
    verification: str | None = None,
    token: str | None = None,
    api=None,
) -> list[dict]:
    """Fetch and filter games from catalog.json."""
    cat = _download_json(repo_id, CATALOG_FILE, token=token, api=api) or _empty_catalog(repo_id)
    out = []
    for gid, game in sorted((cat.get("games") or {}).items()):
        if season and not (gid.startswith(season) or game.get("season") == season):
            continue
        if team and team.upper() not in (game.get("away"), game.get("home")):
            continue
        if verification and game.get("verification_status") != verification:
            continue
        out.append(game)
    return out


def download(
    repo_id: str,
    game_id: str,
    out: Path,
    *,
    run_id: str | None = None,
    allow_unverified: bool = False,
    token: str | None = None,
    api=None,
) -> Path:
    """Download one game run from Hugging Face and verify its manifest digests."""
    check_game_id(game_id)
    cat = _download_json(repo_id, CATALOG_FILE, token=token, api=api)
    game = (cat or {}).get("games", {}).get(game_id)
    if not game or not game.get("runs"):
        raise ValueError(f"game {game_id} not found in {repo_id}")

    runs = game["runs"]
    if run_id:
        chosen = next((r for r in runs if r["run_id"] == run_id), None)
        if not chosen:
            raise ValueError(f"run {run_id} not found for game {game_id}")
    else:
        pref = game.get("preferred_run")
        chosen = next((r for r in runs if r["run_id"] == pref), runs[-1])
        vstatus = (chosen.get("verification") or {}).get("status", "unverified")
        if vstatus != "verified" and not allow_unverified:
            raise ValueError(
                f"game {game_id}/{chosen['run_id']} is '{vstatus}' (not yet verified); "
                "pass --allow-unverified to download it anyway"
            )

    run_prefix = chosen["path"]
    out = Path(out)
    dest = out / game_id / "runs" / chosen["run_id"]
    if dest.exists():
        raise ValueError(f"destination already exists: {dest}")
    out.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=out) as tmp:
        stage_root = Path(tmp)
        if api is not None and hasattr(api, "download_run_files"):
            api.download_run_files(repo_id, run_prefix, stage_root)
        else:
            from huggingface_hub import snapshot_download

            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                revision="main",
                allow_patterns=[f"{run_prefix}/*"],
                local_dir=str(stage_root),
                token=token,
            )
        staged = stage_root / run_prefix
        receipt = inspect_bundle(staged)
        if receipt["sha256"] != chosen["sha256"]:
            raise ValueError("downloaded bundle manifest SHA-256 differs from catalog")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staged), str(dest))
    return dest


def _resolve_repo(value: str | None) -> str:
    return value or os.environ.get(DEFAULT_REPO_ENV) or DEFAULT_DATASET_REPO


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hugging Face community game dataset CLI.")
    sub = parser.add_subparsers(dest="action", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--repo", default=None, help=f"HF dataset repo id (or set {DEFAULT_REPO_ENV})")
    common.add_argument("--token", default=None, help="Optional HF token (defaults to cached login / HF_TOKEN)")

    p_init = sub.add_parser("init", parents=[common], help="Create HF dataset repo and seed catalog files")
    p_init.add_argument("--public", action="store_true", help="Create as public (default: private)")

    p_docs = sub.add_parser("sync-docs", parents=[common], help="Publish updated README.md and SCHEMA.md to an HF repo")
    p_docs.add_argument("--refresh-catalog", action="store_true",
                        help="Also refresh top-level catalog.json metadata (license, homepage, attribution)")

    p_sub = sub.add_parser("submit", parents=[common], help="Validate and submit a bundle as an HF Dataset PR")
    p_sub.add_argument("--bundle", type=Path, required=True, help="Exported run directory containing manifest.json")
    p_sub.add_argument("--contributor", default=None, help="Optional contributor handle")

    p_val = sub.add_parser("validate-pr", parents=[common], help="Run Stage-1 structural validation on one PR")
    p_val.add_argument("--pr", type=int, required=True, help="HF pull request number")
    p_val.add_argument("--auto-merge", action="store_true", help="Auto-merge into main and update catalog.json")
    p_val.add_argument("--no-comment", action="store_true", help="Skip posting a PR comment")

    p_open = sub.add_parser("validate-open", parents=[common], help="Validate all open PRs on the dataset")
    p_open.add_argument("--auto-merge", action="store_true", help="Auto-merge valid PRs and update catalog.json")

    p_cat = sub.add_parser("catalog", parents=[common], help="List games in the HF dataset catalog")
    p_cat.add_argument("--season", default=None)
    p_cat.add_argument("--team", default=None)
    p_cat.add_argument("--verification", choices=["verified", "unverified", "partial", "flagged"], default=None)
    p_cat.add_argument("--json", action="store_true")

    p_dl = sub.add_parser("download", parents=[common], help="Download one game run and verify digests")
    p_dl.add_argument("--game-id", required=True, type=check_game_id)
    p_dl.add_argument("--run-id", default=None)
    p_dl.add_argument("--out", required=True, type=Path)
    p_dl.add_argument("--allow-unverified", action="store_true")

    args = parser.parse_args(argv)
    try:
        repo = _resolve_repo(args.repo)
        if args.action == "init":
            result = init_repo(repo, private=not args.public, token=args.token)
        elif args.action == "sync-docs":
            result = sync_docs(repo, refresh_catalog=args.refresh_catalog, token=args.token)
        elif args.action == "submit":
            result = submit(repo, args.bundle, contributor=args.contributor, token=args.token)
        elif args.action == "validate-pr":
            result = validate_pr(repo, args.pr, auto_merge=args.auto_merge,
                                 comment=not args.no_comment, token=args.token)
        elif args.action == "validate-open":
            result = validate_open_prs(repo, auto_merge=args.auto_merge, token=args.token)
        elif args.action == "catalog":
            result = fetch_catalog(repo, season=args.season, team=args.team,
                                   verification=args.verification, token=args.token)
            if not args.json:
                print(f"{'GAME':<12}{'MATCHUP':<10}{'STATUS':<12}{'PREFERRED RUN':<20}{'CONTRIBUTOR'}")
                for g in result:
                    print(
                        f"{g['game_id']:<12}{g['away']}@{g['home']:<6}"
                        f"{g.get('verification_status', '-'):<12}"
                        f"{(g.get('preferred_run') or '-'):<20}"
                        f"{g.get('preferred_contributor') or '-'}"
                    )
                return 0
        elif args.action == "download":
            path = download(repo, args.game_id, args.out, run_id=args.run_id,
                            allow_unverified=args.allow_unverified, token=args.token)
            result = {"downloaded": str(path)}
        else:
            raise ValueError(f"unknown action {args.action!r}")
    except (OSError, ValueError) as exc:
        print(f"[hub] ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    if args.action == "validate-pr" and not result.get("valid"):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
