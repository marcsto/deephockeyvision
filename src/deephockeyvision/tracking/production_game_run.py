"""The full-game orchestrator (one command per NHL game).

Runs the six hand-sequenced stages for a game id, in order, fail-closed,
resumable, one at a time (the AGENTS.md one-heavy-GPU-job rule):

    0 preconditions   video + game_data.db + NHL inputs + play-by-play
    1 identity        identity.game_pipeline      (~30 min GPU, resumes)
    2 camera          rink.game_batch (+auto smooth)  (~55 min GPU, resumes)
    3 tracks          tracking.game_tracks        (~18 min GPU, all-or-nothing;
                                                   a --rejoin refresh ~4-7 min)
    4 puck            tracking.game_puck          (GPU, resumes; a full v002
                                                   rerun measured 41-62 min)
    5 entity_puck     puck_entity.game_products   (GPU, single-pass visual
                                                   possession + shots +
                                                   retracked puck)
    6 products        metrics.zone_time + metrics.puck_entries --typing +
                      metrics.puck_exits + metrics.game_report (CPU, ~15 s)

Design rules, inherited from `production_goal_run` and AGENTS.md:

* **Stateless status**: every stage is judged from its own artifacts'
  contracts and ROW COUNTS (a zero-row summary is not done), never from a
  side ledger. `--status` prints the table and runs nothing.
* **Fail-closed**: after each executed stage the same completeness check
  re-runs; a stage that exits 0 but fails its check aborts the run.
* **`--season-start` is always passed explicitly** to every stage:
  `t_config.DEFAULT_SEASON_START` is 2024 and two stages would silently
  write into the wrong season tree without it.
* **Stale is not complete (2026-09-04).** A stage whose artifacts are whole
  but come from a retired generation of the stack -- or predate an upstream
  stage's current output -- reports ``STALE``, and ``--run`` refreshes it
  with the cheapest form of its command:

  - identity: every segment must carry one coherent approved crop net
    and digit reader pair (see tracking.stage_versions), plus the current
    evidence-split rule (``evidence_split_rule``; unstamped = "midpoint");
    any other checkpoint,
    a missing provenance, or a mixed-generation resume -> rerun with
    ``--overwrite`` (a plain resume KEEPS existing segments). Before this
    check the three games processed under ``convnext_tiny_v4_frozen`` sat in
    the season tables as COMPLETE after v5 was promoted.
  - tracks: the join must postdate the identity segments -> ``--rejoin``.
  - puck: ``game_puck_active_play_v001`` -> rerun (the run fingerprint
    carries the contract, so every segment regenerates and gains the
    prior_inferred sidecars). ``--stages products`` alone still accepts v001
    via ``--accept-contract``.
  - entity_puck: must carry the current possession/shots contracts and visual
    EntityPuck model digest and postdate tracks + puck -> re-emit.
  - products: zone_time, entries, exits, and bundle must carry current
    contracts (with entries/exits stamped by the current EntityPuck digest)
    and postdate tracks + puck + entity_puck; the bundle must postdate all
    five products -> re-emit.

* A run log (`production_game_run_log.jsonl`) is appended in the game dir.
* A caller with an already-indexed recording can supply `--video` and
  `--game-db` together. The pair is pinned to the output directory on first
  execution and reused by the stages, metrics, and later runs.

Usage::

    python -m deephockeyvision.tracking.production_game_run --game-id 2025030312 --status
    python -m deephockeyvision.tracking.production_game_run --game-id 2025030312 --run
    python -m deephockeyvision.tracking.production_game_run --game-id 2025030312 --run --stages entity_puck,products
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath

from deephockeyvision import settings
from deephockeyvision.tracking import stage_history
from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.alignment.temporal.data_models import write_json
from deephockeyvision.fetching.nhl_game_inputs import fetch_game_inputs
from deephockeyvision.identity import config as i_config
from deephockeyvision.metrics.gamedata import (identity_game_dir, pinned_recording_inputs,
                                          season_start_from_game_id)
from deephockeyvision.video.recording_preflight import SKIP_PREFLIGHT_ENV, emit_recording_warnings
from deephockeyvision.video.trimmed_recording import matches_trim, trim_reference

def video_roots(environ=os.environ) -> tuple[Path, ...]:
    """Where recordings are looked up, in order (deephockeyvision.settings:
    HOCKEYVISION_VIDEO_ROOTS, folders joined with the OS path separator, else
    the settings file's ``video_roots``)."""
    return tuple(Path(p) for p in settings.get("video_roots", environ))


VIDEO_ROOTS = video_roots()
VIDEO_EXTS = (".m3u8", ".mkv", ".mp4")
CURRENT_PUCK_CONTRACTS = ("game_puck_active_play_v002",)
ACCEPTED_PUCK_CONTRACTS = ("game_puck_active_play_v002",
                           "game_puck_active_play_v001")
ENTRY_CONTRACT = "puck_zone_entries_v003"
EXIT_CONTRACT = "puck_zone_exits_v003"
POSSESSION_CONTRACT = "game_possession_v015"
GAME_SHOTS_CONTRACT = "game_shots_v008"
GAME_PASSES_CONTRACT = "game_passes_v003"
BUNDLE_CONTRACT = "game_bundle_v012"
ACCEPTED_BUNDLE_CONTRACTS = (BUNDLE_CONTRACT,)
BUNDLE_PRODUCTS = ("zone_time", "entries", "exits", "possession", "shots", "passes")
STAGES = ("identity", "camera", "tracks", "puck", "entity_puck", "products")
STAGE_ALIASES = {"metrics": "products"}
# Camera-stage concurrency (execution only: the per-segment warm-start chains
# stay intact, so the output does not depend on it). The defaults are sized for
# a 16-core CPU with an RTX 5090; a smaller machine passes --camera-workers /
# --camera-evidence-actors (e.g. 6 / 1 on a 4-core CPU with a GTX 1080 Ti).
CAMERA_WORKERS = 10
CAMERA_EVIDENCE_ACTORS = 2


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _newest(paths) -> float | None:
    times = [t for t in (_mtime(Path(p)) for p in paths) if t is not None]
    return max(times) if times else None


def _oldest(paths) -> float | None:
    times = [t for t in (_mtime(Path(p)) for p in paths) if t is not None]
    return min(times) if times else None


def _checkpoint_run(checkpoint) -> str | None:
    """Run-directory name of a crop-net checkpoint path (.../runs/<run>/best.pt)."""
    if not checkpoint:
        return None
    return PureWindowsPath(str(checkpoint)).parent.name or None


def find_video_inputs(game_id: str) -> tuple[Path | None, Path | None]:
    """(video, game_db) from the recording roots; None when absent."""
    for root in VIDEO_ROOTS:
        d = root / game_id
        if not d.exists():
            continue
        db = d / "game_data.db"
        vids = [p for ext in VIDEO_EXTS for p in d.glob(f"*{ext}")]
        if not vids:
            continue
        m3u8 = [p for p in vids if p.suffix == ".m3u8"]
        video = m3u8[0] if m3u8 else max(vids, key=lambda p: p.stat().st_size)
        return video, (db if db.exists() else None)
    return None, None


# ---------------------------------------------------------- stage checks
# each returns (state, note): state in {"COMPLETE", "MISSING", "INCOMPLETE", "STALE"}
# STALE = whole, but from a retired generation or older than an upstream
# stage's output; --run refreshes it (see the module docstring).


CLOCK_MIN_ROWS = 1000          # ~1 row per clock second; a regulation game is ~3,600
CLOCK_REQUIRED_PERIODS = (1, 2, 3)


def _sqlite_readonly_uri(db: Path) -> str:
    """Build a read-only SQLite RFC 8089 URI safe for local and Windows UNC paths.

    ``Path.as_uri()`` emits ``file://HOST/share/...`` for Windows UNC paths, which
    SQLite's URI parser rejects (``invalid uri authority: HOST``). SQLite requires
    an empty authority followed by the UNC path (``file:////HOST/share/...``), with
    percent-encoding for reserved URI characters (``#``, ``?``, ``%``, spaces).
    """
    from urllib.parse import quote

    try:
        resolved = db.resolve()
    except OSError:
        resolved = db
    raw = str(resolved)
    # Normalize Windows extended-length prefixes (\\?\UNC\host\share or \\?\<drive>:\...)
    if raw.startswith("\\\\?\\UNC\\"):
        raw = "\\\\" + raw[8:]
    elif raw.startswith("\\\\?\\"):
        raw = raw[4:]
    if raw.startswith("\\\\") or raw.startswith("//"):
        unc_fwd = "//" + raw.replace("\\", "/").lstrip("/")
        return "file://" + quote(unc_fwd, safe="/") + "?mode=ro"
    fwd = raw.replace("\\", "/")
    if not fwd.startswith("/"):
        fwd = "/" + fwd
    return "file://" + quote(fwd, safe="/:") + "?mode=ro"


def check_clock_db(db: Path) -> tuple[bool, str]:
    """Is ``game_data.db`` actually clock-extracted? The identity stage segments
    the game from ``clock_sync`` (videoTimestamp -> period + clock); a db with
    only the play-by-play tables (a recording whose clock was never read) or a partial extraction would fail or
    silently under-segment the game. Fail closed: rows and regulation periods."""
    import sqlite3
    try:
        with closing(sqlite3.connect(_sqlite_readonly_uri(db), uri=True)) as con:
            has = con.execute("select 1 from sqlite_master where type='table' and name='clock_sync'").fetchone()
            if not has:
                return False, ("game_data.db has no clock_sync table -- recording never "
                               "clock-extracted (python -m deephockeyvision clock <video> --db game_data.db)")
            per = dict(con.execute("select period, count(*) from clock_sync group by period").fetchall())
    except sqlite3.Error as exc:
        return False, f"game_data.db unreadable: {exc}"
    rows = sum(per.values())
    missing = [p for p in CLOCK_REQUIRED_PERIODS if not per.get(p)]
    if rows < CLOCK_MIN_ROWS or missing:
        return False, (f"clock_sync partial: {rows} rows, periods {sorted(per)} "
                       f"(missing {missing}) -- re-run the clock extraction")
    return True, f"clock_sync {rows} rows over periods {sorted(per)}"


def check_preconditions(game_id: str, season: int, base: str,
                        inputs: tuple[Path, Path] | None = None) -> tuple[str, str]:
    video, db = inputs or find_video_inputs(game_id)
    notes = []
    clock_ok = True
    video_ok = video is not None and (inputs is None or video.is_file())
    if not video_ok:
        notes.append(f"recording missing: {video}" if inputs else "no recording found under the video roots")
    if db is None:
        notes.append("no game_data.db (read the clock first: python -m deephockeyvision clock)")
    else:
        clock_ok, clock_note = check_clock_db(db)
        if not clock_ok:
            notes.append(clock_note)
    fs = t_config.fullseason_dir(season, base)
    for name in ("shifts", "boxscores", "play_by_play"):
        if not (fs / name / f"{game_id}.json").exists():
            notes.append(f"missing {name}/{game_id}.json"
                         + ("" if name == "play_by_play"
                            else " (run fetching.nhl_game_inputs)"))
    if notes:
        blocking = not video_ok or db is None or not clock_ok
        return ("MISSING" if blocking else "INCOMPLETE"), "; ".join(notes)
    feed = _read(fs / "play_by_play" / f"{game_id}.json")
    if feed is None:
        return "MISSING", f"unreadable NHL play-by-play for {game_id}"
    if feed.get("gameState") in {"FINAL", "OFF"}:
        import sqlite3
        from deephockeyvision.identity.game_pipeline import validated_segments
        try:
            validated_segments(db, game_id, feed)
        except (sqlite3.Error, ValueError, TypeError) as exc:
            return "MISSING", f"clock validation failed: {exc}"
    return "COMPLETE", f"video={video.name}; {clock_note}"


def prepare_nhl_inputs(game_id: str, season: int, base: str, play_by_play: Path) -> None:
    feed = json.loads(play_by_play.read_text(encoding="utf-8-sig"))
    if (str(feed.get("id")) != game_id or feed.get("gameState") not in ("FINAL", "OFF")
            or not feed.get("plays")):
        raise ValueError(f"Expected the final play-by-play for {game_id}: {play_by_play}")

    # Reuse already-downloaded season inputs. Refresh an empty or invalid NHL
    # response on a retry, before spending GPU time on this game.
    shift_path = i_config.shifts_path(game_id, season, base)
    box_path = i_config.boxscore_path(game_id, season, base)
    shipped = play_by_play.with_name("shift-chart.json")
    if shipped.is_file():
        chart = _read(shipped)
        rows = chart.get("data") if isinstance(chart, dict) else None
        if not isinstance(rows, list) or not rows or any(
                not isinstance(row, dict) or str(row.get("gameId")) != game_id for row in rows):
            raise ValueError(f"Invalid saved shift chart for {game_id}: {shipped}")
        if _read(shift_path) != chart:
            write_json(shift_path, chart)

    missing = []
    if not (_read(shift_path) or {}).get("data"):
        missing.append("shifts")
    if str((_read(box_path) or {}).get("id")) != game_id:
        missing.append("boxscore")
    if missing:
        # A boxscore refresh must never overwrite a working shift chart with an
        # empty response from the NHL's historical shift endpoint.
        fetch_game_inputs(game_id, season, base, overwrite=True, feeds=missing)
        if not (_read(shift_path) or {}).get("data") or str((_read(box_path) or {}).get("id")) != game_id:
            raise ValueError(f"NHL shift chart or boxscore incomplete for {game_id}")

    feed_path = t_config.fullseason_dir(season, base) / "play_by_play" / f"{game_id}.json"
    if _read(feed_path) != feed:
        write_json(feed_path, feed)


def check_identity(game_dir: Path, production_run: str | None = None) -> tuple[str, str]:
    production_run = production_run or i_config.PRODUCTION_IDENTITY_RUN
    segs = sorted((game_dir / "segments").glob("seg_*.json"))
    # Generation check FIRST, over whatever segments exist: a resume keeps every
    # segment on disk, so a partial artifact on a retired crop net must not be
    # resumed into (it would silently mix generations).
    runs = Counter(_checkpoint_run(((_read(p) or {}).get("provenance") or {})
                                   .get("checkpoint")) or "no-provenance"
                   for p in segs)
    readers = Counter(_checkpoint_run(((_read(p) or {}).get("provenance") or {}).get("number_reader")) or "none"
                      for p in segs)
    target = (production_run, i_config.PRODUCTION_NUMBER_READER_RUN)
    actual = (next(iter(runs), None), next(iter(readers), None))
    version = stage_history.comparison(game_dir, "identity", actual, target)
    usable = len(runs) == len(readers) == 1 and version.usable
    stale = {r: n for r, n in runs.items() if r != production_run}
    if stale and not usable:
        desc = ", ".join(f"{r} x{n}" for r, n in sorted(stale.items()))
        return "STALE", (f"{sum(stale.values())}/{len(segs)} segments on a retired "
                         f"crop net ({desc}); production is {production_run} "
                         "-- rerun identity with --overwrite")
    if segs and not usable and actual == target and len(runs) == len(readers) == 1:
        return "STALE", f"incompatible identity version {version.note} -- rerun identity with --overwrite"
    if segs and not usable:
        return "STALE", (f"identity segments without the production digit reader "
                         f"({', '.join(f'{r} x{n}' for r, n in sorted(readers.items()))}); production is "
                         f"{i_config.PRODUCTION_NUMBER_READER_RUN} -- rerun identity with --overwrite")
    from deephockeyvision.identity import evidence_split
    # Segments from before 2026-11-21 carry no stamp: they ran the "midpoint" rule.
    rules = Counter(((_read(p) or {}).get("provenance") or {}).get("evidence_split_rule") or "midpoint"
                    for p in segs)
    if segs and set(rules) != {evidence_split.BOUNDARY_RULE}:
        return "STALE", (f"identity segments on a retired evidence-split rule "
                         f"({', '.join(f'{r} x{n}' for r, n in sorted(rules.items()))}); production is "
                         f"{evidence_split.BOUNDARY_RULE} -- rerun identity with --overwrite")
    from deephockeyvision.identity import team_mode
    # Segments from before 2026-11-23 carry no stamp: they ran the team-mode rule
    # "off". Only "votes" changes identity output ("join" changes the join only,
    # which check_tracks stamps), so identity compares the identity part.
    modes = Counter(team_mode.identity_rule(((_read(p) or {}).get("provenance") or {}).get("team_mode_rule") or "off")
                    for p in segs)
    if segs and set(modes) != {team_mode.identity_rule()}:
        return "STALE", (f"identity segments on another team-mode rule "
                         f"({', '.join(f'{r} x{n}' for r, n in sorted(modes.items()))}); production is "
                         f"{team_mode.TEAM_MODE_RULE} -- rerun identity with --overwrite")
    from deephockeyvision.detection.person_detector import model_reference
    if any(((_read(p) or {}).get("provenance") or {}).get("person_detector") != model_reference() for p in segs):
        return "STALE", "person detector changed; rebuild identity and shared detections"
    summary = _read(game_dir / "summary.json")
    if version.status == "COMPATIBLE" and (
        not summary or len(segs) != int(summary.get("segments") or 0)
        or not (summary.get("players_identified") or 0) > 0
    ):
        return "STALE", "incomplete older identity generation -- rerun identity with --overwrite"
    if summary is None:
        return "MISSING", "no summary.json"
    n = len(segs)
    want = int(summary.get("segments") or 0)
    if want <= 0 or n != want:
        return "INCOMPLETE", f"segments on disk {n} vs summary {want}"
    if not (summary.get("players_identified") or 0) > 0:
        return "INCOMPLETE", "players_identified == 0 (silent-empty rule)"
    from deephockeyvision.rink.provenance import is_valid_stamp
    from deephockeyvision.detection.shared_cache import video_reference
    try:
        pinned = pinned_recording_inputs(game_dir)
        source = pinned[0] if pinned else summary.get("video")
        source_ref = video_reference(source) if source else None
    except (OSError, ValueError):
        return "STALE", "shared detections source video is unavailable"
    for segment in segs:
        index = segment.stem.removeprefix("seg_")
        matches = list((game_dir / "detections").glob(f"*_seg{index}.json"))
        cached = _read(matches[0]) if len(matches) == 1 else None
        expected = ((_read(segment) or {}).get("provenance") or {}).get("detections_fingerprint")
        if (not cached or not is_valid_stamp(cached) or not cached.get("frames")
                or cached.get("detector") != model_reference()
                or cached.get("fingerprint") != expected
                or (source_ref is not None and cached.get("video") != source_ref)):
            return "STALE", "shared detections missing or changed; rebuild identity"
    return "COMPLETE", (f"{want} segments, {summary['players_identified']} "
                        f"players, {summary.get('covered_min', '?')} min covered "
                        f"[{actual[0]} / {actual[1]}] {version.status} {version.note}")


def _xy_model(season: int, base) -> Path:
    """The one production player-XY checkpoint (same resolver as goal clips)."""
    from deephockeyvision.playerxy.config import production_xy_checkpoint
    return production_xy_checkpoint(season, base)


def _sha256_file(path: Path) -> str | None:
    import hashlib
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def check_camera(game_dir: Path, game_id: str) -> tuple[str, str]:
    n_seg = len(list((game_dir / "segments").glob("seg_*.json")))
    smoothed = sorted((game_dir / "camera_smoothed").glob(f"{game_id}_seg*.json"))
    if not smoothed:
        return "MISSING", "no camera_smoothed cohort"
    from deephockeyvision.detection.person_detector import model_reference
    from deephockeyvision.model_registry import original_sha256
    from deephockeyvision.playerxy.config import PLAYERXY_V002_SHA256
    from deephockeyvision.rink.feature_seg import CAMERA_V2_SOLVERPOSE_SHA256, production_checkpoint
    from deephockeyvision.rink.provenance import CAMERA_SMOOTHER_CONTRACT
    from deephockeyvision.tracking.camera_trust import trust_payload_valid
    version = stage_history.comparison(game_dir, "camera")
    if not version.usable:
        return "STALE", f"incompatible camera version {version.note}; rebuild camera"
    season = season_start_from_game_id(game_id)
    # A release copy of the model stands for its original (same weights), so a
    # camera made on another machine with either file is current here.
    xy_sha = original_sha256(_sha256_file(_xy_model(season, t_config.DEFAULT_BASE_DIRECTORY)))
    fseg_sha = original_sha256(_sha256_file(production_checkpoint(season, t_config.DEFAULT_BASE_DIRECTORY)))
    xy_shas: set[str | None] = set()
    fseg_shas: set[str | None] = set()
    for source in smoothed:
        camera_payload = _read(source) or {}
        cam_prov = camera_payload.get("camera_provenance") or {}
        settings = cam_prov.get("settings", {})
        if settings.get("yolo_model") != model_reference():
            return "STALE", "person detector changed; rebuild camera"
        seg_xy = original_sha256((settings.get("xy_model") or {}).get("sha256"))
        xy_shas.add(seg_xy)
        if xy_sha and seg_xy != xy_sha:
            if not (version.status == "COMPATIBLE" and version.recorded == "1.0.0" and seg_xy == PLAYERXY_V002_SHA256):
                return "STALE", "player-XY model changed; re-enrich and re-smooth camera"
        has_fseg = "feature_seg" in cam_prov
        seg_fseg = original_sha256((cam_prov.get("feature_seg") or {}).get("sha256")) if has_fseg else None
        fseg_shas.add(seg_fseg)
        if has_fseg and fseg_sha and seg_fseg != fseg_sha:
            if not (
                version.status == "COMPATIBLE"
                and version.recorded in ("1.0.0", "1.1.0")
                and seg_fseg == CAMERA_V2_SOLVERPOSE_SHA256
            ):
                return "STALE", "feature-seg camera model changed; rebuild camera"
        smoother = (camera_payload.get("camera_smooth") or {}).get("provenance") or {}
        if smoother.get("contract") != CAMERA_SMOOTHER_CONTRACT:
            return "STALE", f"camera smoother contract {smoother.get('contract')}; re-smooth camera"
        if not trust_payload_valid(camera_payload):
            return "STALE", "camera_smoothed lacks camera_trust_v001; re-smooth camera"
        segment_id = source.stem.rsplit("_seg", 1)[-1]
        identity_provenance = ((_read(game_dir / "segments" / f"seg_{segment_id}.json") or {})
                               .get("provenance") or {})
        receipt = identity_provenance.get("detections_fingerprint")
        if not receipt or camera_payload.get("person_detection_cache_fingerprint") != receipt:
            return "STALE", "camera and identity shared detections differ; rebuild camera"
    if len(xy_shas) > 1:
        return "STALE", "mixed player-XY generations across camera segments; rebuild camera"
    if len(fseg_shas) > 1:
        return "STALE", "mixed feature-seg generations across camera segments; rebuild camera"
    used_compat_v002 = bool(xy_sha and xy_shas == {PLAYERXY_V002_SHA256} and xy_sha != PLAYERXY_V002_SHA256)
    used_compat_v2_fseg = bool(
        fseg_sha and fseg_shas == {CAMERA_V2_SOLVERPOSE_SHA256} and fseg_sha != CAMERA_V2_SOLVERPOSE_SHA256
    )
    used_compat_older_cam = used_compat_v002 or used_compat_v2_fseg
    if n_seg and len(smoothed) != n_seg:
        if used_compat_older_cam:
            return "STALE", "incomplete older camera generation; rebuild camera"
        return "INCOMPLETE", f"{len(smoothed)} smoothed vs {n_seg} segments"
    payload = _read(smoothed[0]) or {}
    prov = ((payload.get("camera_smooth") or {}).get("provenance") or {})
    if not prov.get("game_lock"):
        if used_compat_older_cam:
            return "STALE", "incomplete older camera generation; rebuild camera"
        return "INCOMPLETE", "smoothed cohort lacks the game lock"
    members = prov.get("game_lock_members") or []
    if n_seg and len(members) != n_seg:
        if used_compat_older_cam:
            return "STALE", "incomplete older camera generation; rebuild camera"
        return "INCOMPLETE", f"game_lock_members {len(members)} vs {n_seg}"
    if not payload.get("frames"):
        if used_compat_older_cam:
            return "STALE", "incomplete older camera generation; rebuild camera"
        return "INCOMPLETE", "first smoothed payload has zero frames"
    return "COMPLETE", f"{len(smoothed)} game-locked smoothed payloads"


def _raw_camera_current(game_dir: Path, game_id: str, season: int, base: str) -> bool:
    """True when raw ``camera/*.json`` matches the current detector, XY, and segmenter weights."""
    n_seg = len(list((game_dir / "segments").glob("seg_*.json")))
    raw_files = sorted((game_dir / "camera").glob(f"{game_id}_seg*.json"))
    if not raw_files or (n_seg and len(raw_files) != n_seg):
        return False
    from deephockeyvision.detection.person_detector import model_reference
    from deephockeyvision.model_registry import original_sha256
    from deephockeyvision.rink.feature_seg import production_checkpoint
    from deephockeyvision.rink.provenance import is_valid_stamp

    xy_sha = original_sha256(_sha256_file(_xy_model(season, base)))
    fseg_sha = original_sha256(_sha256_file(production_checkpoint(season, base)))
    det_ref = model_reference()
    for source in raw_files:
        payload = _read(source) or {}
        prov = payload.get("camera_provenance")
        if not is_valid_stamp(prov):
            return False
        settings = prov.get("settings") or {}
        if settings.get("yolo_model") != det_ref:
            return False
        if xy_sha and original_sha256((settings.get("xy_model") or {}).get("sha256")) != xy_sha:
            return False
        if fseg_sha and original_sha256((prov.get("feature_seg") or {}).get("sha256")) != fseg_sha:
            return False
        segment_id = source.stem.rsplit("_seg", 1)[-1]
        identity_provenance = ((_read(game_dir / "segments" / f"seg_{segment_id}.json") or {})
                               .get("provenance") or {})
        receipt = identity_provenance.get("detections_fingerprint")
        if receipt and payload.get("person_detection_cache_fingerprint") != receipt:
            return False
        if not payload.get("frames"):
            return False
    return True


def _physical_tracks_current(game_dir: Path) -> bool:
    """A changed camera/detector requires association again, not just a rejoin."""
    from deephockeyvision.rink.provenance import camera_output_fingerprint
    for camera_path in (game_dir / "camera_smoothed").glob("*_seg*.json"):
        camera = _read(camera_path) or {}
        tracks = _read(game_dir / "tracks" / f"{camera_path.stem}.tracks.json") or {}
        fingerprint = camera_output_fingerprint(camera)
        if not fingerprint or tracks.get("camera_fingerprint") != fingerprint:
            return False
    return True


def check_tracks(game_dir: Path) -> tuple[str, str]:
    summary_path = game_dir / "tracks" / "game_tracks_summary.json"
    summary = _read(summary_path)
    if summary is None:
        return "MISSING", "no game_tracks_summary.json"
    n_seg = len(list((game_dir / "segments").glob("seg_*.json")))
    got = len(summary.get("segments") or [])
    if n_seg and got != n_seg:
        return "INCOMPLETE", f"summary covers {got}/{n_seg} segments"
    if not (summary.get("total_tracks") or 0) > 0 \
            or not (summary.get("total_identified") or 0) > 0:
        return "INCOMPLETE", "zero tracks/identified (silent-empty rule)"
    if not _physical_tracks_current(game_dir):
        return "STALE", "camera/detector generation changed; rebuild physical tracks and identities"
    # the join reads segments/seg_*.json: a newer identity artifact means the
    # tracks still carry the previous crop net's names
    seg_newest = _newest((game_dir / "segments").glob("seg_*.json"))
    joined = _mtime(summary_path)
    if seg_newest is not None and joined is not None and joined < seg_newest:
        return "STALE", ("identity segments are newer than the join -- "
                         "rerun tracks with --rejoin")
    from deephockeyvision.identity import team_mode
    # joins before 2026-11-23 carry no stamp (rule "off": no blind verdict)
    joined_rule = summary.get("team_mode_rule") or "off"
    if joined_rule != team_mode.TEAM_MODE_RULE:
        return "STALE", (f"tracks joined under team-mode rule {joined_rule}; production is "
                         f"{team_mode.TEAM_MODE_RULE} -- rerun tracks with --rejoin")
    note = (f"{summary['total_tracks']} tracks / "
            f"{summary['total_identified']} identified")
    # summaries written by a --rejoin before 2026-09-04 carry no camera fields
    if "camera_input_mode" in summary \
            and summary["camera_input_mode"] != "game_smoothed_reused":
        note += f" [camera_input_mode={summary['camera_input_mode']}]"
    if summary.get("rejoined_utc"):
        note += f" (rejoined {summary['rejoined_utc'][:10]})"
    return "COMPLETE", note


def check_puck(game_dir: Path) -> tuple[str, str]:
    summary = _read(game_dir / "puck" / "game_puck_summary.json")
    if summary is None:
        return "MISSING", "no game_puck_summary.json"
    contract = summary.get("contract")
    if contract not in ACCEPTED_PUCK_CONTRACTS:
        return "INCOMPLETE", f"unknown contract {contract}"
    if not summary.get("complete"):
        return "INCOMPLETE", "summary says incomplete"
    if contract not in CURRENT_PUCK_CONTRACTS:
        return "STALE", (f"older generation {contract} -- rerun stage puck "
                         f"(upgrades to {CURRENT_PUCK_CONTRACTS[0]} + prior_inferred "
                         "sidecars; metrics alone would run with --accept-contract)")
    from deephockeyvision.tracking import puck_registry
    if not stage_history.comparison(game_dir, "puck", (summary.get("checkpoint_sha256"),),
                                    (puck_registry.PRODUCTION_PUCK_SHA256,)).usable:
        return "STALE", (f"puck detector {summary.get('puck_version')} is not production "
                         f"{puck_registry.PRODUCTION_PUCK_VERSION}; rebuild puck")
    from dataclasses import asdict
    current_cfg = asdict(puck_registry.production_tracker_config())
    stored_cfg = summary.get("tracker_config") or {}
    drift = sorted(k for k, v in stored_cfg.items() if k in current_cfg and current_cfg[k] != v)
    if drift:
        return "STALE", f"puck tracker settings changed ({', '.join(drift[:3])}); rebuild puck"
    if not any((game_dir / "occupancy_inferred").glob("*.maps.npz")):
        return "STALE", "no occupancy maps (possession reads them); rebuild puck"
    camera_time = _newest((game_dir / "camera_smoothed").glob("*_seg*.json"))
    puck_time = _mtime(game_dir / "puck" / "game_puck_summary.json")
    if camera_time is not None and puck_time is not None and camera_time > puck_time:
        return "STALE", "camera/detector generation is newer than puck; rebuild puck"
    return "COMPLETE", f"contract {contract}"


def _verified_entity_sha(game_dir, po, target_sha):
    """All consumers must match the same accepted possession generation."""
    from deephockeyvision import model_registry

    meta = (po or {}).get("entity_puck") or {}
    actual = (meta.get("model_sha256"), meta.get("turnover_refiner_version"), meta.get("turnover_refiner_sha256"))
    target = (target_sha, model_registry.TURNOVER_VERSION, model_registry.turnover_sha256())
    if stage_history.comparison(game_dir, "entity_puck", actual, target).usable:
        return actual[0]
    return None


def check_entity_puck(game_dir: Path) -> tuple[str, str]:
    """Stage 5: single-pass visual EntityPuck (possession + shots + retracked puck)."""
    from deephockeyvision.puck_entity.runtime import production_model_sha256

    mdir = game_dir / "metrics"
    po_path, sh_path = mdir / "game_possession.json", mdir / "game_shots.json"
    po, sh = _read(po_path), _read(sh_path)
    ep_sha = _verified_entity_sha(game_dir, po, production_model_sha256())
    if po is None and sh is None:
        return "MISSING", "no game_possession / game_shots"
    problems = []
    stale_reasons = []
    if po is None:
        problems.append("possession missing")
    elif po.get("contract") != POSSESSION_CONTRACT:
        stale_reasons.append(f"possession contract {po.get('contract')}")
    elif not ((po.get("inputs") or {}).get("segments_decoded") or 0) > 0 \
            or not ((po.get("coverage") or {}).get("observed_controlled_s") or 0) > 0 \
            or not po.get("players"):
        problems.append("possession decoded nothing (silent-empty rule)")
    elif not (po.get("entity_puck") or {}).get("used") \
            or not (po.get("entity_puck") or {}).get("visual") \
            or not ep_sha or not po["entity_puck"].get("turnover_refiner"):
        stale_reasons.append("possession entity_puck model or turnover refiner missing or changed")
    if sh is None:
        problems.append("shots missing")
    elif sh.get("contract") != GAME_SHOTS_CONTRACT:
        stale_reasons.append(f"shots contract {sh.get('contract')}")
    elif not (sh.get("provenance") or {}).get("visual") \
            or (sh.get("provenance") or {}).get("model_sha256") != ep_sha:
        stale_reasons.append("shots entity_puck model changed")
    elif not ((sh.get("summary") or {}).get("n_shots_covered") or 0) > 0 \
            or not sh.get("shots"):
        problems.append("shots covered zero plays (silent-empty rule)")
    if problems:
        return "INCOMPLETE", "; ".join(problems)
    if stale_reasons:
        return "STALE", "; ".join(stale_reasons) + " -- re-emit entity_puck"
    upstream = _newest([game_dir / "tracks" / "game_tracks_summary.json",
                        game_dir / "puck" / "game_puck_summary.json"])
    own = _oldest([po_path, sh_path])
    if upstream is not None and own is not None and own < upstream:
        return "STALE", "tracks/puck are newer than possession/shots -- re-emit entity_puck"
    cov = po.get("coverage") or {}
    sh_sum = sh.get("summary") or {}
    return "COMPLETE", (
        f"possession {float(cov.get('observed_controlled_s') or 0) / 60:.1f} min observed "
        f"control (no-call {float(cov.get('no_call_share') or 0):.0%}), "
        f"shots {int(sh_sum.get('n_shots_covered') or 0)}/{int(sh_sum.get('n_shots_total') or sh_sum.get('n_shots_pbp') or 0)} "
        f"({int(sh_sum.get('n_with_pass') or sh_sum.get('n_pre_shot_passes') or 0)} passes)")


def check_metrics(game_dir: Path) -> tuple[str, str]:
    """Check zone entries and exits against the current EntityPuck-backed contracts."""
    from deephockeyvision.puck_entity.runtime import production_model_sha256

    mdir = game_dir / "metrics"
    ep_sha = production_model_sha256()
    source = _read(mdir / "game_possession.json")
    if source and source.get("entity_puck"):
        ep_sha = _verified_entity_sha(game_dir, source, ep_sha)
        if not ep_sha:
            return "STALE", "products use a retired entity_puck generation"
    ent_path, ex_path = mdir / "puck_zone_entries.json", mdir / "puck_zone_exits.json"
    ent, ex = _read(ent_path), _read(ex_path)
    if ent is None and ex is None:
        return "MISSING", "no puck_zone_entries / puck_zone_exits"
    problems = []
    stale_reasons = []
    if ent is None:
        problems.append("entries missing")
    elif ent.get("contract") != ENTRY_CONTRACT:
        stale_reasons.append(f"entries contract {ent.get('contract')}")
    elif ((ent.get("source") or {}).get("entity_puck") or {}).get("model_sha256") != ep_sha:
        stale_reasons.append("entries entity_puck model changed")
    if ex is None:
        problems.append("exits missing")
    elif ex.get("contract") != EXIT_CONTRACT:
        stale_reasons.append(f"exits contract {ex.get('contract')}")
    elif ((ex.get("source") or {}).get("entity_puck") or {}).get("model_sha256") != ep_sha:
        stale_reasons.append("exits entity_puck model changed")
    if problems:
        return "INCOMPLETE", "; ".join(problems)
    if stale_reasons:
        return "STALE", "; ".join(stale_reasons) + " -- re-emit metrics"
    upstream = _newest([game_dir / "tracks" / "game_tracks_summary.json",
                        game_dir / "puck" / "game_puck_summary.json",
                        mdir / "game_possession.json"])
    own = _oldest([ent_path, ex_path])
    if upstream is not None and own is not None and own < upstream:
        return "STALE", "tracks/puck/entity_puck are newer than entries/exits -- re-emit metrics"
    return "COMPLETE", (f"{ent.get('n_entries_5v5', '?')} entries / "
                        f"{ex.get('n_exits_5v5', '?')} exits at 5v5")


def check_products(game_dir: Path) -> tuple[str, str]:
    """Stage 6: zone_time + EntityPuck-backed entries/exits/passes + the game bundle."""
    from deephockeyvision.puck_entity.runtime import production_model_sha256

    mdir = game_dir / "metrics"
    ep_sha = production_model_sha256()
    source = _read(mdir / "game_possession.json")
    if source and source.get("entity_puck"):
        ep_sha = _verified_entity_sha(game_dir, source, ep_sha)
        if not ep_sha:
            return "STALE", "products use a retired entity_puck generation"
    zt_path, ent_path, ex_path, pa_path, bu_path = (
        mdir / "zone_time.json",
        mdir / "puck_zone_entries.json",
        mdir / "puck_zone_exits.json",
        mdir / "game_passes.json",
        mdir / "game_bundle.json",
    )
    zt, ent, ex, pa, bu = (
        _read(zt_path), _read(ent_path), _read(ex_path), _read(pa_path), _read(bu_path),
    )
    if zt is None and ent is None and ex is None and pa is None and bu is None:
        return "MISSING", "no zone_time / puck_zone_entries / puck_zone_exits / game_passes / game_bundle"
    problems = []
    stale_reasons = []
    if zt is None:
        problems.append("zone_time missing")
    elif zt.get("metric") != "zone_time" or not (zt.get("n_samples") or 0) > 0 \
            or not (zt.get("observed_sec") or 0) > 0:
        problems.append("zone_time has no samples (silent-empty rule)")
    if ent is None:
        problems.append("entries missing")
    elif ent.get("contract") != ENTRY_CONTRACT:
        stale_reasons.append(f"entries contract {ent.get('contract')}")
    elif ((ent.get("source") or {}).get("entity_puck") or {}).get("model_sha256") != ep_sha:
        stale_reasons.append("entries entity_puck model changed")
    if ex is None:
        problems.append("exits missing")
    elif ex.get("contract") != EXIT_CONTRACT:
        stale_reasons.append(f"exits contract {ex.get('contract')}")
    elif ((ex.get("source") or {}).get("entity_puck") or {}).get("model_sha256") != ep_sha:
        stale_reasons.append("exits entity_puck model changed")
    if pa is None:
        problems.append("passes missing")
    elif pa.get("contract") != GAME_PASSES_CONTRACT:
        stale_reasons.append(f"passes contract {pa.get('contract')}")
    elif (pa.get("provenance") or {}).get("model_sha256") != ep_sha:
        stale_reasons.append("passes entity_puck model changed")
    elif not ((pa.get("summary") or {}).get("n_passes") or 0) > 0 or not pa.get("passes"):
        problems.append("passes decoded nothing (silent-empty rule)")
    if bu is None:
        problems.append("bundle missing")
    elif bu.get("contract") not in ACCEPTED_BUNDLE_CONTRACTS:
        stale_reasons.append(f"bundle contract {bu.get('contract')}")
    else:
        avail = ((bu.get("deep") or {}).get("available") or {})
        absent = [k for k in BUNDLE_PRODUCTS if not avail.get(k)]
        if absent:
            problems.append("bundle lacks " + "/".join(absent))
        if not bu.get("plays"):
            problems.append("bundle has zero plays (silent-empty rule)")
    if problems:
        return "INCOMPLETE", "; ".join(problems)
    if stale_reasons:
        return "STALE", "; ".join(stale_reasons) + " -- re-emit products"
    upstream = _newest([game_dir / "tracks" / "game_tracks_summary.json",
                        game_dir / "puck" / "game_puck_summary.json",
                        mdir / "game_possession.json",
                        mdir / "game_shots.json"])
    own = _oldest([zt_path, ent_path, ex_path, pa_path])
    if upstream is not None and own is not None and own < upstream:
        return "STALE", ("tracks/puck/entity_puck are newer than zone_time/entries/exits/passes "
                         "-- re-emit products")
    bundle_inputs = _newest([zt_path, ent_path, ex_path, pa_path])
    if upstream is not None and bundle_inputs is not None:
        bundle_inputs = max(bundle_inputs, upstream)
    bundle_m = _mtime(bu_path)
    if bundle_m is not None and bundle_inputs is not None and bundle_m < bundle_inputs:
        return "STALE", "bundle predates its inputs -- re-emit products"
    pa_n = int((pa.get("summary") or {}).get("n_passes") or 0)
    return "COMPLETE", (
        f"{ent.get('n_entries_5v5', '?')} entries / {ex.get('n_exits_5v5', '?')} exits at 5v5, "
        f"{pa_n} passes, "
        f"zone time {float(zt.get('coverage_frac') or 0):.0%} of clock, "
        f"bundle {len(bu.get('plays') or [])} plays")


# ---------------------------------------------------------- stage commands


def stage_commands(stage: str, game_id: str, season: int, game_dir: Path,
                   base: str, state: str | None = None,
                   inputs: tuple[Path, Path] | None = None,
                   camera_workers: int = CAMERA_WORKERS,
                   camera_evidence_actors: int = CAMERA_EVIDENCE_ACTORS) -> list[list[str]]:
    """Commands for a stage; ``state`` (from ``stage_state``) picks the refresh
    form when the stage is STALE."""
    py = sys.executable
    location = ["--season-start", str(season), "--base-directory", base]
    video_arg = ["--video", str(inputs[0])] if inputs else []
    if stage == "identity":
        video, db = inputs or find_video_inputs(game_id)
        if video is None or db is None:
            raise SystemExit(f"[game_run] {game_id}: recording/game_db not found")
        cmd = [py, "-m", "deephockeyvision.identity.game_pipeline",
               "--video", str(video), "--game-db", str(db),
               "--game-id", game_id] + location
        if state == "STALE":
            cmd.append("--overwrite")   # a resume would keep the retired segments
        return [cmd]
    if stage == "camera":
        if state == "STALE" and _raw_camera_current(game_dir, game_id, season, base):
            smooth_video = list(video_arg)
            if not smooth_video:
                pinned = pinned_recording_inputs(game_dir)
                if pinned and pinned[0].is_file():
                    smooth_video = ["--video", str(pinned[0])]
                else:
                    found_video, _ = find_video_inputs(game_id)
                    if found_video and found_video.is_file():
                        smooth_video = ["--video", str(found_video)]
            return [[py, "-m", "deephockeyvision.tracking.smooth_clips",
                     "--batch-dir", str(game_dir / "camera"),
                     "--out-dir", str(game_dir / "camera_smoothed"),
                     "--all", "--camera-trust"] + location + smooth_video]
        cmd = [py, "-m", "deephockeyvision.rink.game_batch",
               "--game", game_id,
               "--stride", "4", "--xy-model", str(_xy_model(season, base)),
               "--workers", str(camera_workers),
               "--evidence-actors", str(camera_evidence_actors),
               "--detections-dir", str(game_dir / "detections")] + location + video_arg
        if state in ("INCOMPLETE", "STALE"):
            # Camera fingerprints include the checkpoint path. If the same
            # promoted weights are still at the original path, use it to
            # resume the existing game mount and frames.
            from deephockeyvision.rink.feature_seg import production_checkpoint
            for path in sorted((game_dir / "camera").glob(f"{game_id}_seg*.json")):
                previous = ((_read(path) or {}).get("camera_provenance") or {}).get("feature_seg") or {}
                stored_path = previous.get("path")
                if not stored_path or not (candidate := Path(stored_path)).is_file():
                    continue
                active = production_checkpoint(season, base)
                if candidate == active or _sha256_file(candidate) == previous.get("sha256") == _sha256_file(active):
                    cmd += ["--model", str(candidate)]
                break
        return [cmd]
    if stage == "tracks":
        cmd = [py, "-m", "deephockeyvision.tracking.game_tracks",
               "--game", game_id] + location + video_arg
        if state == "STALE" and _physical_tracks_current(game_dir):
            cmd.append("--rejoin")      # identity join only, over current physical tracks
        return [cmd]
    if stage == "puck":
        # a STALE (v001) artifact needs no --force: the run fingerprint carries
        # the contract, so every segment is regenerated
        return [[py, "-m", "deephockeyvision.tracking.game_puck",
                 "--game", game_id] + location + video_arg]
    common = ["--game-id", game_id] + location
    if stage == "entity_puck":
        return [[py, "-m", "deephockeyvision.puck_entity.game_products"] + common + video_arg]
    if stage in ("metrics", "products"):
        summary = _read(game_dir / "puck" / "game_puck_summary.json") or {}
        contract = summary.get("contract")
        accept = ([] if (not contract or contract in CURRENT_PUCK_CONTRACTS)
                  else ["--accept-contract", str(contract)])
        entries_exits = [
            [py, "-m", "deephockeyvision.metrics.puck_entries", "--typing"] + common + accept,
            [py, "-m", "deephockeyvision.metrics.puck_exits"] + common + accept,
        ]
        if stage == "metrics":
            return entries_exits
        return [[py, "-m", "deephockeyvision.metrics.zone_time"] + common,
                *entries_exits,
                [py, "-m", "deephockeyvision.metrics.game_passes"] + common,
                [py, "-m", "deephockeyvision.metrics.game_report"] + common]
    raise ValueError(stage)


def stage_state(stage: str, game_id: str, season: int, game_dir: Path,
                base: str, inputs: tuple[Path, Path] | None = None) -> tuple[str, str]:
    state, note = _check_stage(stage, game_id, season, game_dir, base, inputs)
    if stage in ("camera", "tracks", "products") and state == "COMPLETE":
        version = stage_history.comparison(game_dir, stage)
        if not version.usable:
            return "STALE", f"incompatible {stage} version {version.note}"
        if version.status == "COMPATIBLE":
            note += f" (compatible {version.note})"
    return state, note


def _check_stage(stage: str, game_id: str, season: int, game_dir: Path,
                base: str, inputs: tuple[Path, Path] | None = None) -> tuple[str, str]:
    if stage == "identity":
        state, note = check_identity(game_dir)
        if state in {"COMPLETE", "INCOMPLETE", "MISSING"} and (game_dir / "segments").is_dir():
            _, db = inputs or find_video_inputs(game_id)
            if db and db.is_file():
                from deephockeyvision.identity.game_pipeline import goal_game_times, layout_changed, load_segments
                goals = goal_game_times(game_id, season, base)
                expected = load_segments(db, goal_times=goals)
                if layout_changed(game_dir, expected):
                    return "STALE", "clock plan changed; rebuild identity and downstream products"
                if state == "COMPLETE" and any(not (game_dir / "segments" / f"seg_{s.index:04d}.json").is_file()
                                               for s in expected):
                    return "INCOMPLETE", "clock plan has unprocessed play or short goal segments"
        return state, note
    if stage == "camera":
        return check_camera(game_dir, game_id)
    if stage == "tracks":
        return check_tracks(game_dir)
    if stage == "puck":
        return check_puck(game_dir)
    if stage == "entity_puck":
        return check_entity_puck(game_dir)
    if stage == "metrics":
        return check_metrics(game_dir)
    if stage == "products":
        return check_products(game_dir)
    raise ValueError(stage)


def status_table(game_id: str, season: int, game_dir: Path, base: str,
                 inputs: tuple[Path, Path] | None = None) -> list[tuple]:
    rows = [("preconditions", *check_preconditions(game_id, season, base, inputs))]
    for stage in STAGES:
        rows.append((stage, *stage_state(stage, game_id, season, game_dir, base, inputs)))
    return rows


def _log(game_dir: Path, record: dict) -> None:
    game_dir.mkdir(parents=True, exist_ok=True)
    with (game_dir / "production_game_run_log.jsonl").open(
            "a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **record}) + "\n")


def _run_stage(cmd: list[str]) -> tuple[int, str]:
    """Stream the child and retain a bounded diagnostic even with no console."""
    tail = ""
    stream = sys.stdout
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "PYTHONIOENCODING": "utf-8",
        SKIP_PREFLIGHT_ENV: "1",
    }
    with subprocess.Popen(cmd, cwd=Path(__file__).resolve().parents[3], env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace") as child:
        assert child.stdout is not None
        for part in iter(lambda: child.stdout.readline(8192), ""):
            tail = (tail + part)[-32768:]
            if stream is not None:
                try:
                    stream.write(part)
                    stream.flush()
                except (OSError, ValueError):
                    # Keep draining after a detached supervisor loses its log handle.
                    stream = None
        return child.wait(), tail


def clock_ocr_available() -> bool:
    """Is the optional PaddleOCR clock-reading backend importable here?"""
    import importlib.util

    return importlib.util.find_spec("paddleocr") is not None


def _auto_clock_pinned(game_dir: Path) -> bool:
    receipt = _read(game_dir / "production_inputs.json")
    return bool(receipt and receipt.get("auto_clock"))


def clock_command(video: Path, db: Path, game_id: str) -> list[str]:
    """Command that extracts the broadcast game clock into ``db``."""
    return [sys.executable, "-m", "deephockeyvision.clock.runner", str(video), "--db", str(db), "--game-id", game_id]


def _preflight_models(download_models: bool) -> int:
    from deephockeyvision import model_registry

    problems = model_registry.verify()
    if not problems:
        return 0
    if download_models or model_registry.resolve_release_base_url():
        try:
            fetched = model_registry.download()
            print(f"[game_run] models: downloaded {len(fetched)} file(s)")
        except Exception as exc:  # noqa: BLE001
            print(f"[game_run] models: download failed -- {exc}")
            return 2
        problems = model_registry.verify()
        if not problems:
            return 0
    preview = "; ".join(problems[:4])
    extra = f" (+{len(problems) - 4} more)" if len(problems) > 4 else ""
    print(f"[game_run] models: MISSING/INVALID ({preview}{extra}) -- "
          f"run 'deephockeyvision models --download --base-url <url>' or set {model_registry.MODELS_DIR_ENV}")
    return 2


def run(game_id: str, season: int, game_dir: Path, base: str,
        stages: list[str], dry_run: bool, inputs: tuple[Path, Path] | None = None,
        archive_video: Path | None = None, camera_workers: int = CAMERA_WORKERS,
        camera_evidence_actors: int = CAMERA_EVIDENCE_ACTORS, refresh_id: str | None = None,
        reuse_from: Path | None = None, *, auto_clock: bool = False,
        download_models: bool = False) -> int:
    video_for_preflight = inputs[0] if inputs is not None else find_video_inputs(game_id)[0]
    if video_for_preflight is not None and video_for_preflight.is_file():
        emit_recording_warnings(video_for_preflight, prefix="[game_run]")
    if stages and not dry_run:
        if _preflight_models(download_models) != 0:
            return 2
    if auto_clock and inputs is not None:
        video, db = inputs
        if video.is_file() and (not db.is_file() or not check_clock_db(db)[0]):
            cmd = clock_command(video, db, game_id)
            printable = " ".join(cmd[2:])
            print(f"[game_run] clock: RUN {printable}")
            if not dry_run:
                if not clock_ocr_available():
                    print("[game_run] clock: PaddleOCR is not installed. Install PaddlePaddle and "
                          "'pip install -e \".[clock]\"', or supply an existing --game-db.")
                    return 2
                if not pinned_recording_inputs(game_dir):
                    receipt = {"video": str(video), "game_db": str(db), "auto_clock": True}
                    if archive_video:
                        receipt.update(archive_video=str(archive_video), trim=trim_reference(video))
                    write_json(game_dir / "production_inputs.json", receipt)
                t0 = time.monotonic()
                exit_code, tail = _run_stage(cmd)
                dt = round(time.monotonic() - t0, 1)
                _log(game_dir, {"stage": "clock", "cmd": printable, "exit_code": exit_code, "seconds": dt,
                                **({"error_tail": tail} if exit_code else {})})
                if exit_code != 0:
                    print(f"[game_run] clock: FAILED (exit {exit_code}) after {dt}s -- stopping")
                    return 1
                clock_ok, clock_note = check_clock_db(db)
                if not clock_ok:
                    print(f"[game_run] clock: exited 0 but {clock_note} -- stopping")
                    _log(game_dir, {"stage": "clock", "post_check": "MISSING", "note": clock_note})
                    return 1
                print(f"[game_run] clock: COMPLETE -- {clock_note}")
    pre_state, pre_note = check_preconditions(game_id, season, base, inputs)
    print(f"[game_run] preconditions: {pre_state} -- {pre_note}")
    if pre_state == "INCOMPLETE" and not dry_run:
        # the recording and its clock are in place; only NHL files are missing: fetch them
        from deephockeyvision.fetching.nhl_game_inputs import fetch_play_by_play
        download = game_dir / "nhl_play_by_play_download.json"
        fetch_play_by_play(game_id, download)
        prepare_nhl_inputs(game_id, season, base, download)
        pre_state, pre_note = check_preconditions(game_id, season, base, inputs)
        print(f"[game_run] preconditions after fetching the NHL files: {pre_state} -- {pre_note}")
    dry_auto_clock = dry_run and auto_clock and inputs is not None and inputs[0].is_file()
    if (pre_state == "MISSING" or (inputs is not None and pre_state != "COMPLETE")) and not dry_auto_clock:
        return 2
    if refresh_id:
        if pre_state != "COMPLETE" or not stages or stages != stage_history.refresh_stages(stages):
            print("[game_run] invalid or incomplete incremental plan")
            return 2
        # The dashboard uses cheap headers. Verify every reused dependency
        # before changing the first output. Never silently expand a small job.
        for upstream in STAGES:
            if upstream not in stages:
                status, note = stage_state(upstream, game_id, season, game_dir, base, inputs)
                if status != "COMPLETE":
                    print(f"[game_run] replan required: {upstream} {status} {note}")
                    return 2
    if inputs and not dry_run and not pinned_recording_inputs(game_dir):
        video, db = inputs
        receipt = {"video": str(video), "game_db": str(db)}
        if auto_clock:
            receipt["auto_clock"] = True
        if archive_video:
            receipt.update(archive_video=str(archive_video), trim=trim_reference(video))
        write_json(game_dir / "production_inputs.json", receipt)
    for stage in stages:
        state, note = stage_state(stage, game_id, season, game_dir, base, inputs)
        replace_generation = stage_history.requires_replacement(game_dir, stage)
        if (state == "COMPLETE" and not replace_generation
                and (not refresh_id or stage_history.refreshed(game_dir, stage, refresh_id))):
            print(f"[game_run] {stage}: already COMPLETE ({note}) -- skipping")
            continue
        print(f"[game_run] {stage}: {state} -- {note}")
        # Same-contract research changes require real recomputation. A rejoin
        # only updates names. Smoothing can reuse verified raw poses.
        command_state = state
        force_stage = bool(refresh_id) or replace_generation
        if force_stage:
            command_state = "MISSING" if stage == "tracks" else "STALE"
            if stage == "camera" and replace_generation:
                command_state = "INCOMPLETE"  # a major change needs new raw poses too
        cmds = stage_commands(stage, game_id, season, game_dir, base, state=command_state, inputs=inputs,
                              camera_workers=camera_workers,
                              camera_evidence_actors=camera_evidence_actors)
        if reuse_from is not None and stage in {"identity", "puck"}:
            cmds[0].extend(["--reuse-detections-from", str(reuse_from)])
        if force_stage and stage == "puck":
            cmds[0].append("--force")
        if force_stage and stage == "camera" and "deephockeyvision.rink.game_batch" in cmds[0]:
            cmds[0].append("--overwrite")
        if not dry_run:
            history = stage_history.begin(game_dir, stage, cmds, refresh_id=refresh_id)
        for cmd in cmds:
            printable = " ".join(cmd[2:])
            verb = "REFRESH" if refresh_id or state == "STALE" else "RUN"
            print(f"[game_run] {stage}: {verb} {printable}")
            if dry_run:
                continue
            t0 = time.monotonic()
            exit_code, tail = _run_stage(cmd)
            dt = round(time.monotonic() - t0, 1)
            _log(game_dir, {"stage": stage, "state_before": state, "cmd": printable,
                            "exit_code": exit_code, "seconds": dt,
                            **({"error_tail": tail} if exit_code else {})})
            if exit_code != 0:
                print(f"[game_run] {stage}: FAILED (exit {exit_code}) "
                      f"after {dt}s -- stopping")
                return 1
        if dry_run:
            continue
        state, note = stage_state(stage, game_id, season, game_dir, base, inputs)
        if state != "COMPLETE":
            print(f"[game_run] {stage}: exited 0 but the completeness check "
                  f"says {state} ({note}) -- stopping (silent-empty rule)")
            _log(game_dir, {"stage": stage, "post_check": state, "note": note})
            return 1
        stage_history.finish(game_dir, stage, history)
        if refresh_id and not stage_history.refreshed(game_dir, stage, refresh_id):
            print(f"[game_run] {stage}: incomplete refresh receipt")
            return 2
        print(f"[game_run] {stage}: COMPLETE -- {note}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game-id", required=True)
    ap.add_argument("--season-start", type=int, default=None)
    ap.add_argument("--base-directory", default=str(t_config.DEFAULT_BASE_DIRECTORY))
    ap.add_argument("--video", type=Path,
                    help="Explicit recording; runs clock OCR into the game folder when --game-db is omitted")
    ap.add_argument("--game-db", type=Path, help="Existing clock_sync SQLite database for --video")
    ap.add_argument("--download-models", action="store_true",
                    help="with --run: download missing released models before starting stages")
    ap.add_argument("--archive-video", type=Path,
                    help="Verified archive copy of the same recorder trim")
    ap.add_argument("--play-by-play", type=Path,
                    help="Import a final recording feed and fetch any missing NHL inputs on --run")
    ap.add_argument("--status", action="store_true",
                    help="print the stage table and exit")
    ap.add_argument("--run", action="store_true",
                    help="execute every non-complete stage (MISSING / INCOMPLETE / "
                         "STALE), in order")
    ap.add_argument("--stages", default=None,
                    help="comma list to restrict --run (e.g. 'entity_puck,products')")
    reuse = ap.add_mutually_exclusive_group()
    reuse.add_argument("--reuse-detections-from", type=Path, metavar="GAME_DIR",
                       help="Read compatible frame detections from a previous full-game run")
    reuse.add_argument("--reuse-detections", action="store_true",
                       help="Reuse frame detections from this game's previous layout")
    ap.add_argument("--refresh-id", help="Fleet job identifier for a resumable forced stage plan")
    ap.add_argument("--dry-run", action="store_true",
                    help="with --run: print the commands, execute nothing")
    ap.add_argument("--camera-workers", type=int, default=CAMERA_WORKERS,
                    help="camera-stage CPU solver workers (execution only; default sized for the head)")
    ap.add_argument("--camera-evidence-actors", type=int, default=CAMERA_EVIDENCE_ACTORS,
                    help="camera-stage shared HRNet evidence actors on the GPU (execution only)")
    args = ap.parse_args(argv)
    if args.refresh_id and (not args.stages or not stage_history.current_recipe()["release"]):
        ap.error("--refresh-id requires a verified release and explicit --stages")

    season = args.season_start or season_start_from_game_id(args.game_id)
    game_dir = identity_game_dir(args.game_id, season, args.base_directory)
    if args.game_db is not None and args.video is None:
        ap.error("--game-db requires --video")
    pinned = pinned_recording_inputs(game_dir)
    auto_clock = _auto_clock_pinned(game_dir)
    if args.video is not None and args.game_db is not None:
        inputs = (args.video.resolve(), args.game_db.resolve())
        auto_clock = False
    elif args.video is not None:
        video = args.video.resolve()
        if pinned and (pinned[0] == video or ((tr := trim_reference(pinned[0])) and matches_trim(video, tr))):
            inputs = (video, pinned[1])
        else:
            inputs = (video, (game_dir / "game_data.db").resolve())
            auto_clock = True
    else:
        inputs = pinned
    archive = args.archive_video.resolve() if args.archive_video else None
    if archive:
        trim = trim_reference(inputs[0]) if inputs else None
        if (not trim or trim["game_id"] != args.game_id or not matches_trim(archive, trim)
                or inputs[1] != archive.with_name("game_data.db")):
            ap.error("--archive-video requires the same verified trim and its archive clock database")
    if inputs and pinned and inputs != pinned:
        trim = trim_reference(pinned[0])
        if inputs[1] != pinned[1] or not trim or not matches_trim(inputs[0], trim):
            ap.error(f"{game_dir} already uses a different recording and clock database")
    if inputs and not pinned and game_dir.exists() and any(game_dir.iterdir()):
        ap.error(f"{game_dir} contains existing artifacts without a pinned input pair")
    if args.play_by_play and not inputs:
        ap.error("--play-by-play requires an explicit or pinned recording")
    if args.status or not args.run:
        print(f"[game_run] {args.game_id} (season {season}) -- {game_dir}")
        for stage, state, note in status_table(args.game_id, season, game_dir,
                                               args.base_directory, inputs):
            print(f"  {stage:14s} {state:10s} {note}")
        return 0
    if args.stages:
        raw_stages = [s.strip() for s in args.stages.split(",") if s.strip()]
        mapped = [STAGE_ALIASES.get(s, s) for s in raw_stages]
        unknown = [s for s in mapped if s not in STAGES]
        if unknown:
            ap.error(f"unknown stages: {unknown} (valid: {STAGES})")
        stages = list(dict.fromkeys(mapped))
    else:
        stages = list(STAGES)
    if args.play_by_play and not args.dry_run:
        prepare_nhl_inputs(args.game_id, season, args.base_directory, args.play_by_play)
    reuse_from = args.reuse_detections_from
    if args.reuse_detections or (args.refresh_id and reuse_from is None
                                 and os.environ.get("HOCKEYVISION_REUSE_DETECTIONS") == "1"):
        reuse_from = game_dir
    return run(args.game_id, season, game_dir, args.base_directory,
               stages, args.dry_run, inputs, archive,
               camera_workers=args.camera_workers,
               camera_evidence_actors=args.camera_evidence_actors, refresh_id=args.refresh_id,
               reuse_from=reuse_from, auto_clock=auto_clock,
               download_models=args.download_models)


if __name__ == "__main__":
    raise SystemExit(main())
