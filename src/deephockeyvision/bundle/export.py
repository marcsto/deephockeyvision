"""Write a processed full game as a portable output bundle.

Reads a game processed by ``tracking.production_game_run``
(``identity/games/<game_id>/``) and writes::

    <out>/<game_id>/runs/<run_id>/
      manifest.json   what was run: versions, models, inputs, coverage, files
      roster.json     teams, dressed players, periods and attack directions
      segments.json   the processed stretches of video, with game-clock spans
      clock.parquet   the clock readings that map video time to game time
      players.parquet one row per player track per processed frame
      tracks.parquet  one row per player track: its identity and role
      puck.parquet    puck estimates with height where retained by Traj3D
      ownership.parquet 10 Hz puck ownership, control and turnover predictions
      passes.parquet  pass release, reception, actors and locations
      shots.parquet   shot attempts, tracking coverage and pre-shot passes
      camera.parquet  per frame: camera validity, pose and image<-rink homography
      events.parquet  zone entries and exits, turnovers, possession runs
      metrics.json    the game's summary numbers: zone time, possession, entries, exits

Positions are feet from centre ice on NHL play-by-play axes (``bundle.coords``).
Uncovered shot attempts retain game time without a video timestamp.
Observations keep the video time they were measured at; game time is added where
the broadcast clock was readable and is null elsewhere. Missing estimates are
null, never zero. No local paths, raw detections, crops or video go in.

Usage::

    python -m deephockeyvision.bundle.export --game-id 2026020352 --out ./games
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from deephockeyvision import model_registry
from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.bundle import coords
from deephockeyvision.bundle.schema import CLOCK_COLUMNS, COLUMNS as _COLUMNS, SCHEMA_VERSION
from deephockeyvision.bundle.validate import MAX_ABS_X_FT, MAX_ABS_Y_FT
from deephockeyvision.events.zone_geometry import BLUE_LEFT, BLUE_RIGHT
from deephockeyvision.metrics import gamedata
from deephockeyvision.metrics.zones import GamePeriods
from deephockeyvision.tracking import box_lineage, software, stage_history

DATA_LICENSE = "CC-BY-4.0"
PUCK_INFERRED_MIN_PROB = 0.8  # the occupancy sidecar's default cut, recorded for consumers

ROLE = {"home": "player", "away": "player", "ref": "official", "not_on_ice": "off_ice"}



# --------------------------------------------------------------------- helpers


def _read(path: Path) -> dict | None:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _model_entry(path: str | None, sha256: str | None = None, *, registered_path=None) -> dict | None:
    """A model reference without the local path: released name and version
    (``model_registry``; null for a file outside the release, e.g. a training
    run or an older generation), file, digest."""
    if not path:
        return None
    rel = model_registry.relative_name(path)
    if rel is None and sha256:
        # Fleet exports can be read outside the originating worker's model
        # directory. Never infer a remote model's digest from local weights.
        fleet = re.search(r"(?:^|/)[0-9a-f]{40}/models/(.+)$", str(path).replace("\\", "/"))
        if fleet and model_registry.by_file(fleet[1]) is not None:
            rel = fleet[1]
    if rel is None and registered_path and sha256:
        model = model_registry.by_file(registered_path)
        if model and model.files[registered_path] == model_registry.original_sha256(sha256):
            rel = registered_path
    # Never attribute a historical output to whatever file is installed today.
    rel = rel if rel and model_registry.by_file(rel) else re.split(r"[\\/]", str(path))[-1]
    released = model_registry.by_file(rel)
    if released is not None and released.files[rel] != model_registry.original_sha256(sha256):
        released = None  # same file name, other bytes: not the released model
    return {"name": released.name if released else None,
            "version": released.version if released else None,
            "file": rel, "sha256": sha256}


class _Clock:
    """Video time -> (game seconds, period, period clock remaining), cached."""

    def __init__(self, clock, game: GamePeriods):
        self._clock, self._game, self._cache = clock, game, {}

    def at(self, video_time_sec: float):
        key = round(float(video_time_sec), 4)
        if key not in self._cache:
            hit = self._clock.lookup(key)
            if hit is None:
                self._cache[key] = (None, None, None)
            else:
                game_sec, period = hit
                info = self._game.periods.get(int(period))
                remaining = (info.start_sec + info.length_sec - game_sec) if info else None
                self._cache[key] = (float(game_sec), int(period), remaining)
        return self._cache[key]


def _table(columns: dict[str, tuple[list, str]]):
    import pyarrow as pa

    return pa.table({name: pa.array(values, type=getattr(pa, kind)()) for name, (values, kind) in columns.items()})


def _write_parquet(table, path: Path, *, group_by_segment: bool = False) -> None:
    import pyarrow.parquet as pq

    tmp = path.with_name(path.name + ".tmp")
    if group_by_segment and table.num_rows > 0 and "segment" in table.column_names:
        segs = table["segment"].to_pylist()
        with pq.ParquetWriter(tmp, table.schema, compression="zstd") as writer:
            start = 0
            cur = segs[0]
            for idx in range(1, len(segs)):
                if segs[idx] != cur:
                    writer.write_table(table.slice(start, idx - start))
                    start = idx
                    cur = segs[idx]
            writer.write_table(table.slice(start, len(segs) - start))
    else:
        pq.write_table(table, tmp, compression="zstd")
    tmp.replace(path)


def _write_json(doc, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _f(value, ndigits: int = 3):
    return None if value is None else round(float(value), ndigits)


# ------------------------------------------------------------------ the tables


def _append(columns: dict, values: dict) -> None:
    """Project a record onto declared columns only, leaving absent fields null."""
    for key, column in columns.items():
        column.append(values.get(key))


def _player_id(entity_id):
    # Anonymous entities such as trk15_29 are segment-local, never NHL IDs.
    return int(entity_id) if str(entity_id).isdigit() else None


def _ownership_rows(seg, doc, clock, columns):
    start = len(columns["segment"])
    head = (doc.get("provenance") or {}).get("control_turnover_head")
    for frame in doc.get("frames", []):
        if "owner_prob" not in frame:
            continue
        t = float(frame["t"])
        game_sec, period, remaining = clock.at(t)
        blocked = bool(frame.get("non_broadcast"))
        owner = None if blocked else frame.get("owner_id")
        # Without the control head the producer copies ownership into control.
        # Do not present that fallback as an independent prediction.
        no_control = blocked or head is False
        control = None if no_control else frame.get("ctrl_owner_id")
        _append(columns, {
            "segment": seg, "frame_index": frame["fi"], "video_time_sec": t,
            "period": period, "game_time_sec": game_sec, "period_clock_remaining_sec": remaining,
            "non_broadcast": blocked, "control_head": head,
            "owner_entity_id": None if owner is None else str(owner), "owner_player_id": _player_id(owner),
            "owner_prob": None if blocked else frame["owner_prob"],
            "control_entity_id": None if control is None else str(control), "control_player_id": _player_id(control),
            "control_prob": None if no_control else frame.get("ctrl_owner_prob"),
            "turnover_prob": None if no_control else frame.get("ctrl_to_prob"),
        })
    return len(columns["segment"]) - start


def _play_tables(game_dir, game_id, rows, warnings):
    """Preserve the two independently decoded pass products without matching by proximity."""
    sources = {}
    for name in ("passes", "shots"):
        doc = _read(game_dir / "metrics" / f"game_{name}.json")
        if doc is None:
            warnings.append(f"no {name} product: {name}.parquet is empty")
            continue
        if str(doc["game_id"]) != str(game_id):
            raise ValueError(f"{name}: product belongs to another game")
        prov = doc.get("provenance") or {}
        sources[name] = {"contract": doc["contract"], **{
            k: prov[k] for k in ("model_version", "model_sha256", "all_pass_head_version",
                                 "all_pass_head_sha256", "pre_shot_head_version", "pre_shot_head_sha256")
            if k in prov}}
        for play in doc[name]:
            if name == "passes":
                x, y = play["origin_xy_ft"]
                dx, dy = play["dest_xy_ft"]
                record = dict(play, video_time_sec=play["t_release_video"],
                              receive_video_sec=play["t_receive_video"], strength=play.get("strength_scope"),
                              origin_x_ft=x, origin_y_ft=y, dest_x_ft=dx, dest_y_ft=dy)
                for role in ("passer", "receiver"):
                    actor = play.get(role) or {}
                    entity = actor.get("entity_id")
                    record[role + "_entity_id"] = str(entity) if entity is not None else None
                    record[role + "_id"] = _player_id(actor.get("player_id"))
            else:
                x, y = play.get("shot_xy_track_ft") or (None, None)
                px, py = play.get("pass_origin_xy_ft") or (None, None)
                record = dict(play, event_id=int(play["event_id"]), game_time_sec=play["game_sec"],
                              video_time_sec=play.get("t_shot_video"), team_side=play.get("side"),
                              shooter_id=_player_id(play.get("shooter_id")), passer_id=_player_id(play.get("passer_id")),
                              x_ft=x, y_ft=y, pass_origin_x_ft=px, pass_origin_y_ft=py,
                              pass_release_video_sec=play.get("t_release_video"),
                              receive_video_sec=play.get("t_receive_video"))
            _append(rows[name], record)
    return sources


def _segment_tables(seg: int, tracks_doc: dict, puck_doc: dict | None, occupancy_doc: dict | None,
                    clock: _Clock, rows: dict[str, dict[str, list]],
                    oob_dropped: list[tuple[int, int]] | None = None) -> dict:
    """Append one segment's rows; return its coverage counts."""
    width, height = (int(v) for v in tracks_doc["frame_size"])
    from deephockeyvision.tracking.camera_geometry import CameraParams

    # camera, one row per processed frame
    cam = rows["camera"]
    n_frames = n_valid = 0
    for frame in tracks_doc.get("frames", []):
        n_frames += 1
        t = float(frame["video_time_sec"])
        game_sec, period, remaining = clock.at(t)
        record = frame.get("camera")
        valid = bool(
            record is not None
            and frame.get("passed_gate")
            and frame.get("camera_trust") != "non_broadcast"
        )
        n_valid += valid
        h = None
        if record is not None:
            params = CameraParams.from_record(record)
            h = coords.image_from_rink_feet(params.rink_to_image(width, height))
        cam["segment"].append(seg)
        cam["frame_index"].append(int(frame["frame_index"]))
        cam["video_time_sec"].append(t)
        cam["period"].append(period)
        cam["game_time_sec"].append(_f(game_sec))
        cam["period_clock_remaining_sec"].append(_f(remaining))
        cam["valid"].append(valid)
        cam["valid_before_smoothing"].append(bool(frame.get("passed_gate_raw")))
        cam["interpolated"].append(bool(frame.get("camera_interpolated")))
        cam["smoothed"].append(bool(frame.get("camera_smoothed")))
        cam["fov_deg"].append(_f(record.get("fov_deg"), 4) if record else None)
        cam["roll_deg"].append(_f(record.get("roll_deg"), 4) if record else None)
        centre = record.get("center_inches") if record else None
        target = record.get("target_xy_inches") if record else None
        cam["camera_x_ft"].append(_f(coords.x_ft(centre[0])) if centre else None)
        cam["camera_y_ft"].append(_f(coords.y_ft(centre[1])) if centre else None)
        cam["camera_z_ft"].append(_f(coords.height_ft(centre[2])) if centre else None)
        cam["target_x_ft"].append(_f(coords.x_ft(target[0])) if target else None)
        cam["target_y_ft"].append(_f(coords.y_ft(target[1])) if target else None)
        for i in range(3):
            for j in range(3):
                cam[f"h{i}{j}"].append(None if h is None else float(h[i, j]))

    # player tracks; each row carries the detector box that position came from
    # (null on interpolated frames)
    pl, tr = rows["players"], rows["tracks"]
    n_track_rows = 0
    n_oob_player_rows = 0
    boxes = box_lineage.track_boxes(tracks_doc)
    for track in tracks_doc.get("tracks", []):
        ident = track.get("identity") or {}
        clf = (track.get("clf") or {}).get("pred")
        side = ident.get("team_side") or (clf if clf in ("home", "away") else None)
        uid = seg * 1_000_000 + int(track["track_id"])
        player_id = ident.get("player_id")
        tr["track_uid"].append(uid)
        tr["segment"].append(seg)
        tr["track_id"].append(int(track["track_id"]))
        tr["start_frame"].append(int(track["start_frame"]))
        tr["end_frame"].append(int(track["end_frame"]))
        tr["role"].append(ROLE.get(clf))
        tr["team_side"].append(side)
        tr["player_id"].append(None if player_id is None else int(player_id))
        tr["name"].append(ident.get("name"))
        tr["sweater"].append(None if ident.get("sweater") is None else int(ident["sweater"]))
        tr["is_goalie"].append(None if not ident else bool(ident.get("is_goalie")))
        tr["identity_confidence"].append(_f(ident.get("assign_confidence"), 4))
        tr["identity_coverage"].append(_f(ident.get("join_coverage"), 4))
        tr["identity_purity"].append(_f(ident.get("join_purity"), 4))
        for f in track.get("frames", []):
            if f.get("x_in") is None or f.get("y_in") is None:
                continue
            x_ft = _f(coords.x_ft(f["x_in"]))
            y_ft = _f(coords.y_ft(f["y_in"]))
            if abs(x_ft) > MAX_ABS_X_FT or abs(y_ft) > MAX_ABS_Y_FT:
                n_oob_player_rows += 1
                continue
            t = float(f["video_time_sec"])
            game_sec, period, remaining = clock.at(t)
            n_track_rows += 1
            pl["segment"].append(seg)
            pl["frame_index"].append(int(f["frame_index"]))
            pl["video_time_sec"].append(t)
            pl["period"].append(period)
            pl["game_time_sec"].append(_f(game_sec))
            pl["period_clock_remaining_sec"].append(_f(remaining))
            pl["track_uid"].append(uid)
            pl["team_side"].append(side)
            pl["player_id"].append(None if player_id is None else int(player_id))
            pl["x_ft"].append(x_ft)
            pl["y_ft"].append(y_ft)
            pl["vx_ft_s"].append(_f(coords.vx_ft(f["vx_in_s"])) if f.get("vx_in_s") is not None else None)
            pl["vy_ft_s"].append(_f(coords.vy_ft(f["vy_in_s"])) if f.get("vy_in_s") is not None else None)
            pl["speed_ft_s"].append(_f(coords.length_ft(f["speed_in_s"])) if f.get("speed_in_s") is not None else None)
            pl["position_sd_ft"].append(_f(coords.length_ft(f["pos_std_in"])) if f.get("pos_std_in") is not None else None)
            pl["interpolated"].append(bool(f.get("interpolated")))
            pl["ambiguous"].append(bool(f.get("ambiguous")))
            pl["at_frame_edge"].append(bool(f.get("border")))
            box = boxes.get((int(f["frame_index"]), int(track["track_id"])))
            for k, name in enumerate(("bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1")):
                pl[name].append(None if box is None else _f(box[k], 1))

    ownership_count = _ownership_rows(seg, occupancy_doc or {}, clock, rows["ownership"])
    # puck: the tracker's states, then the inferred points on tracker-silent frames
    pk = rows["puck"]
    start_row = len(pk["z_ft"])
    counts = {"tracked": 0, "coasted": 0, "inferred": 0}

    def puck_row(fi, t, x, y, vx, vy, sigma, state, score, prob, source, height_in=None):
        game_sec, period, remaining = clock.at(t)
        counts[state] += 1
        pk["segment"].append(seg)
        pk["frame_index"].append(int(fi))
        pk["video_time_sec"].append(float(t))
        pk["period"].append(period)
        pk["game_time_sec"].append(_f(game_sec))
        pk["period_clock_remaining_sec"].append(_f(remaining))
        pk["state"].append(state)
        pk["x_ft"].append(_f(coords.x_ft(x)))
        pk["y_ft"].append(_f(coords.y_ft(y)))
        # Traj3D height is a positive length, unlike the signed camera Z axis.
        pk["z_ft"].append(_f(coords.length_ft(height_in), 4) if height_in is not None else None)
        pk["vx_ft_s"].append(None if vx is None else _f(coords.vx_ft(vx)))
        pk["vy_ft_s"].append(None if vy is None else _f(coords.vy_ft(vy)))
        pk["position_sd_ft"].append(None if sigma is None else _f(coords.length_ft(sigma)))
        pk["detector_score"].append(_f(score, 4))
        pk["inferred_prob"].append(_f(prob, 4))
        pk["inferred_source"].append(source)

    emitted_fis: set[int] = set()
    for f in (puck_doc or {}).get("frames", []):
        if f.get("state") not in ("tracked", "coasted") or f.get("x") is None:
            continue
        fi_int = int(f["fi"])
        if fi_int in emitted_fis:
            continue
        emitted_fis.add(fi_int)
        puck_row(fi_int, f["t"], f["x"], f["y"], f.get("vx"), f.get("vy"), f.get("sigma"),
                 f["state"], f.get("score") if f["state"] == "tracked" else None, None, None, f.get("height_in"))
    seen_inferred_fis: set[int] = set()
    for f in (occupancy_doc or {}).get("frames", []):
        if f.get("non_broadcast"):
            continue
        if f.get("retracked_puck_state") in (1, 2):
            continue
        x_val = f.get("x", f.get("x_in"))
        y_val = f.get("y", f.get("y_in"))
        if x_val is None or y_val is None or f.get("fi") is None:
            continue
        fi_int = int(f["fi"])
        if fi_int in emitted_fis or fi_int in seen_inferred_fis:
            continue
        seen_inferred_fis.add(fi_int)
        prob_raw = f.get("prob", f.get("puck_conf"))
        prob = 0.0 if prob_raw is None else min(max(float(prob_raw), 0.0), 1.0)
        puck_row(fi_int, f["t"], x_val, y_val, None, None, None, "inferred", None,
                 prob, f.get("source") or "inferred")

    if oob_dropped is not None and n_oob_player_rows:
        oob_dropped.append((seg, n_oob_player_rows))
    lattice = (occupancy_doc or {}).get("n_lattice_frames")
    return {
        "ownership_rows": ownership_count,
        "puck_height_frames": sum(z is not None for z in pk["z_ft"][start_row:]),
        "camera_frames": n_frames, "camera_valid_frames": n_valid,
        "player_rows": n_track_rows, "tracks": len(tracks_doc.get("tracks", [])),
        "puck_lattice_frames": lattice, **{f"puck_{k}_frames": v for k, v in counts.items()},
    }




# ------------------------------------------------------------------- the bundle


def _crossings(doc: dict | None, source: str) -> dict:
    """Interpolate only across consecutive observations on the original event stream."""
    result = {}
    previous = None
    for f in (doc or {}).get("frames", []):
        if f.get("non_broadcast") or f.get("x") is None or f.get("y") is None:
            previous = None
            continue
        t, x, y = float(f["t"]), float(f["x"]), float(f["y"])
        if previous is not None:
            t0, x0, y0 = previous
            # No long gaps or extrapolation across broadcast cuts.
            if 0 < t - t0 <= 0.15 and x != x0:
                for side, line in (("left", BLUE_LEFT), ("right", BLUE_RIGHT)):
                    a = (line - x0) / (x - x0)
                    if not 0 <= a <= 1:
                        continue
                    y_cross = y0 + a * (y - y0)
                    if not 0 <= y_cross <= 1020:
                        continue
                    kind = "zone_entry" if (x > x0) == (side == "right") else "zone_exit"
                    tc = t0 + a * (t - t0)
                    result.setdefault((source, kind, side), []).append((tc, line, y_cross))
        previous = t, x, y
    return result


def export_game(game_id: str, out_root: Path, *, season_start: int | None = None,
                base_directory=t_config.DEFAULT_BASE_DIRECTORY,
                run_id: str | None = None) -> Path:
    """Write the bundle for one processed game; returns the run directory."""
    season_start = season_start or gamedata.season_start_from_game_id(game_id)
    game_dir = gamedata.identity_game_dir(game_id, season_start, base_directory)
    if not (game_dir / "tracks").is_dir():
        raise FileNotFoundError(f"{game_dir} has no tracks: process the game first")
    created = datetime.now(timezone.utc)
    run_id = run_id or created.strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(out_root) / str(game_id) / "runs" / run_id
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} exists; runs are immutable")
    warnings: list[str] = []

    from deephockeyvision.identity.clock_validation import read_clock_rows, validate_clock

    pbp = gamedata.load_play_by_play(game_id, season_start, base_directory)
    game = GamePeriods.from_play_by_play(pbp)
    clock_db = gamedata.default_game_db_path(game_dir)
    metas = gamedata.segment_metas(game_dir)
    frame_files = gamedata.segment_frame_files(game_dir)
    ticks = read_clock_rows(clock_db) if clock_db and clock_db.is_file() else None
    validate_clock(game_id, pbp, ticks, [metas.get(seg, {}) for seg, _ in frame_files], notices=warnings)
    raw_clock = gamedata.build_game_clock(game_dir, game, game_db=clock_db)
    clock_source = "ocr" if isinstance(raw_clock, gamedata.VideoGameClock) else "segment_spans"
    if clock_source != "ocr":
        warnings.append("no clock readings for this recording: game time comes from segment spans "
                        "and is approximate near segment edges")
    clock = _Clock(raw_clock, game)

    rows = {name: {col: [] for col in cols} for name, cols in _COLUMNS.items()}
    segments, coverage, first = [], {}, None
    no_puck, no_inferred = [], []
    oob_dropped: list[tuple[int, int]] = []
    crossings = {}
    for seg, path in frame_files:
        tracks_doc = _read(path)
        first = first or tracks_doc
        clip = path.name.replace(".tracks.json", "")
        retracked = _read(game_dir / "puck_retracked" / f"{clip}.puck.json")
        puck_doc = retracked or _read(game_dir / "puck" / f"{clip}.puck.json")
        entity = _read(game_dir / "entity_puck" / f"{clip}.json")
        occupancy_doc = entity or _read(game_dir / "occupancy_inferred" / f"{clip}.json")
        crossings[seg] = {**_crossings(puck_doc, "puck_retracked" if retracked else "puck"),
                          **_crossings(entity, "entity_puck_10hz")}
        if puck_doc is None:
            no_puck.append(seg)
        if occupancy_doc is None:
            no_inferred.append(seg)
        coverage[seg] = _segment_tables(seg, tracks_doc, puck_doc, occupancy_doc, clock, rows, oob_dropped=oob_dropped)
        meta = metas.get(seg, {})
        times = [float(f["video_time_sec"]) for f in tracks_doc.get("frames", [])]
        segments.append({
            "segment": seg,
            "period": meta.get("period"),
            "video_span_sec": [min(times), max(times)] if times else None,
            "game_clock_elapsed_span_sec": meta.get("game_clock_elapsed_span"),
            "processed_frames": len(times),
            "frame_stride": tracks_doc.get("stride"),
            "off_camera_spans_sec": gamedata.offcam_spans(meta),
            "coverage": coverage[seg],
        })
    if first is None:
        raise FileNotFoundError(f"{game_dir} has no track segments")
    if no_puck:
        warnings.append(f"no puck track for segments {no_puck}")
    if no_inferred:
        warnings.append(f"no inferred puck points for segments {no_inferred}: on those segments, "
                        "frames the tracker left silent have no estimate")
    if oob_dropped:
        total_oob = sum(n for _, n in oob_dropped)
        oob_segs = [s for s, _ in oob_dropped]
        warnings.append(
            f"dropped {total_oob} out-of-rink player rows "
            f"(|x_ft| > {MAX_ABS_X_FT:g} or |y_ft| > {MAX_ABS_Y_FT:g}) across segments {oob_segs}"
        )

    clock_rows = {col: [] for col in CLOCK_COLUMNS}
    if clock_source == "ocr":
        for video_t, period, game_s in ticks:
            info = game.periods.get(int(period))
            clock_rows["video_time_sec"].append(float(video_t))
            clock_rows["period"].append(int(period))
            clock_rows["game_time_sec"].append(float(game_s))
            clock_rows["period_clock_remaining_sec"].append(
                _f(info.start_sec + info.length_sec - float(game_s)) if info else None)

    metrics_doc, analysis = _events_and_metrics(game_dir, clock, rows["events"], crossings)
    if not analysis:
        warnings.append("no analysis products (entries, exits, possession, zone time): "
                        "events.parquet is empty")
    play_sources = _play_tables(game_dir, game_id, rows, warnings)
    if not any(c["puck_height_frames"] for c in coverage.values()):
        warnings.append("no saved Traj3D heights: puck z_ft is null")
    missing_owners = [seg for seg, c in coverage.items() if not c["ownership_rows"]]
    if missing_owners:
        warnings.append(f"no ownership samples for segments {missing_owners}")

    run_dir.mkdir(parents=True)
    files = {}
    for name, cols in _COLUMNS.items():
        table = _table({col: (rows[name][col], kind) for col, kind in cols.items()})
        _write_parquet(table, run_dir / f"{name}.parquet",
                       group_by_segment=(name in ("players", "puck", "ownership")))
        files[f"{name}.parquet"] = table.num_rows
    _write_parquet(_table({c: (clock_rows[c], k) for c, k in CLOCK_COLUMNS.items()}), run_dir / "clock.parquet")
    files["clock.parquet"] = len(clock_rows["video_time_sec"])

    roster_doc = _roster(game_id, season_start, base_directory, game)
    _write_json(roster_doc, run_dir / "roster.json")
    files["roster.json"] = len(roster_doc["players"])
    _write_json(segments, run_dir / "segments.json")
    files["segments.json"] = len(segments)
    _write_json(metrics_doc, run_dir / "metrics.json")
    files["metrics.json"] = len(analysis)

    manifest = _manifest(game_id, run_id, created, game_dir, first, metas, coverage,
                         clock_source, warnings, run_dir, files)
    manifest["analysis"] = analysis + list(play_sources)
    manifest["components"].update(play_sources)
    manifest["coverage"].update(
        passes=len(rows["passes"]["pass_id"]), shots=len(rows["shots"]["event_id"]),
        shots_covered=rows["shots"]["covered"].count(True),
        pre_shot_passes=rows["shots"]["has_pre_shot_pass"].count(True),
    )
    _write_json(manifest, run_dir / "manifest.json")
    return run_dir


_AREA = {"left": "-x", "right": "+x", "neutral": "neutral"}


def _events_and_metrics(game_dir: Path, clock: "_Clock", rows: dict[str, list], crossings=None) -> tuple[dict, list[str]]:
    """Append the analysis events; return (metrics summary, products found).

    Events keep each product's own vocabulary in ``kind`` and ``status``;
    ``rink_area`` turns the products' left/right into the public x sign.
    """
    metrics_dir = game_dir / "metrics"
    entries = _read(metrics_dir / "puck_zone_entries.json")
    exits = _read(metrics_dir / "puck_zone_exits.json")
    possession = _read(metrics_dir / "game_possession.json")
    zone_time = _read(metrics_dir / "zone_time.json")
    found = [name for name, doc in (("zone_entries", entries), ("zone_exits", exits),
                                    ("possession", possession), ("zone_time", zone_time)) if doc]

    def add(event_id, event_type, segment, t, *, end=None, side=None, player=None, other=None,
            kind=None, area=None, strength=None, x_in=None, y_in=None, status=None, actor=None, source=None):
        game_sec, period, remaining = clock.at(t)
        ev = rows
        ev["event_id"].append(f"{event_type}:{event_id}")  # products number their events independently
        ev["event_type"].append(event_type)
        ev["segment"].append(None if segment is None else int(segment))
        ev["video_time_sec"].append(float(t))
        ev["video_end_sec"].append(None if end is None else float(end))
        ev["period"].append(period)
        ev["game_time_sec"].append(_f(game_sec))
        ev["period_clock_remaining_sec"].append(_f(remaining))
        ev["team_side"].append(side)
        ev["player_id"].append(None if player is None else int(player))
        ev["other_player_id"].append(None if other is None else int(other))
        ev["kind"].append(None if kind is None else str(kind))
        ev["rink_area"].append(_AREA.get(area))
        ev["strength"].append(strength)
        ev["x_ft"].append(None if x_in is None else _f(coords.x_ft(x_in)))
        ev["y_ft"].append(None if y_in is None else _f(coords.y_ft(y_in)))
        ev["status"].append(status)
        ev["actor_entity_id"].append(str(actor) if actor is not None else None)
        ev["crossing_source"].append(source)

    for doc, key, event_type, side_key in ((entries, "entries", "zone_entry", "entered_side"),
                                          (exits, "exits", "zone_exit", "exited_side")):
        for e in (doc or {}).get(key, []):
            seg, t, area, source = e.get("segment"), e["video_time_sec"], e.get(side_key), e.get("source")
            actor = e.get("actor") or {}
            points = (crossings or {}).get(seg, {}).get((source, event_type, area), [])
            # Products round timestamps. A different source or ambiguous match stays null.
            matches = [(x, y) for tc, x, y in points if abs(tc - t) <= 0.001]
            x, y = matches[0] if len(matches) == 1 else (None, None)
            add(e["event_id"], event_type, seg, t, side=e.get("team_side"), area=area, source=source,
                player=_player_id(actor.get("player_id")), actor=actor.get("entity_id"), x_in=x, y_in=y,
                kind=e.get("type"), strength=e.get("strength_scope"), status=e.get("team_assignment"))
    side_of = {}
    for side, info in ((possession or {}).get("teams") or {}).items():
        abbrev = info.get("abbrev") if isinstance(info, dict) else info
        side_of[abbrev] = side
    for kind_name, key in (("turnover", "turnovers"), ("uncertain_transfer", "uncertain_transfers")):
        for e in (possession or {}).get(key, []):
            add(e["event_id"], kind_name, e.get("segment"), e["video_time_sec"],
                side=side_of.get(e.get("from_team")), player=e.get("from_player_id"),
                other=e.get("to_player_id"), kind=e.get("path"), area=e.get("side"),
                strength=e.get("strength"), x_in=e.get("x_in"), y_in=e.get("y_in"),
                status=e.get("attribution_status"))
    for i, r in enumerate((possession or {}).get("runs", [])):
        add(i, "possession", r.get("segment"), r["video_time_sec"],
            end=r.get("video_end_sec"), side=side_of.get(r.get("team")), player=r.get("player_id"),
            strength=r.get("strength"))

    def pick(doc, *keys):
        return {k: doc.get(k) for k in keys if doc and k in doc}

    metrics = {
        "products": found,
        "zone_time": pick(zone_time, "source", "observed_sec", "clock_total_sec", "coverage_frac",
                          "end_sec", "team_view", "per_period"),
        "possession": {
            **pick(possession, "contract", "coverage", "team_stats", "notes"),
            "players": [{k: p.get(k) for k in ("player_id", "name", "sweater", "team_side", "goalie",
                                               "controlled_s", "runs", "longest_run_s", "turnovers",
                                               "takeaways", "per_period")}
                        for p in (possession or {}).get("players", [])],
        } if possession else {},
        "zone_entries": pick(entries, "contract", "countable_minutes", "n_entries", "n_entries_5v5",
                             "by_team_5v5", "type_counts_5v5", "typing_status"),
        "zone_exits": pick(exits, "contract", "countable_minutes", "n_exits", "n_exits_5v5",
                           "by_team_5v5", "type_counts_5v5", "typing"),
    }
    return metrics, found


def _roster(game_id: str, season_start: int, base_directory, game: GamePeriods) -> dict:
    from deephockeyvision.identity.game_roster import GameRoster

    roster = GameRoster.load(game_id, season_start, base_directory)
    players = sorted(roster.players.values(), key=lambda p: (p.team_side, p.sweater_number or 0))
    periods = []
    for number, info in sorted(game.periods.items()):
        home_attacks = None
        if info.home_defending_side == "left":
            home_attacks = "+x"
        elif info.home_defending_side == "right":
            home_attacks = "-x"
        periods.append({
            "period": number, "type": info.period_type,
            "start_game_time_sec": info.start_sec, "length_sec": info.length_sec,
            "home_attacks": home_attacks,
            "away_attacks": {"+x": "-x", "-x": "+x"}.get(home_attacks),
        })
    return {
        "game_id": str(game_id),
        "teams": {
            "home": {"abbrev": game.home_abbrev},
            "away": {"abbrev": game.away_abbrev},
        },
        "players": [{
            "player_id": p.player_id, "name": p.name, "sweater": p.sweater_number,
            "position": p.position, "team_side": p.team_side, "team_abbrev": p.team_abbrev,
            "is_goalie": p.position == "G",
        } for p in players],
        "periods": periods,
    }


def _stage_records(game_dir, warnings):
    """Report only the producing stage's recorded version, never an export-time default."""
    journal = _read(game_dir / stage_history.FILE) or {}
    records = {}
    for name in stage_history.OUTPUTS:
        r = journal.get("stages", {}).get(name) or {}
        state = r.get("state", "unknown")
        if r.get("software_changed") or r.get("reused") or r.get("rejoin"):
            state = "mixed"
        elif state != "pending" and r:
            if not r.get("outputs") or r["outputs"] != stage_history.inventory(game_dir, name):
                state = "unverified"
            elif state == "unknown" and r.get("software") and r.get("software_changed") is False:
                state = "local"
        release = r.get("release")
        if state == "recorded" and not re.fullmatch("[0-9a-f]{40}", str(release)):
            state = "unverified"
        if state == "recorded" and r.get("stage_version") is None:
            warnings.append(f"{name}: release known, stage version unavailable")
            records[name] = {"state": "release_only", "stage_version": None, "release": release}
            continue
        if state not in ("recorded", "local"):
            warnings.append(f"{name}: {state} processing provenance")
            records[name] = {"state": state, "stage_version": None, "release": None}
            continue
        records[name] = {"state": state, "stage_version": r.get("stage_version"),
                         "release": release if state == "recorded" else None,
                         "software": software.public_record(r.get("software"))}
    return records


def _manifest(game_id, run_id, created, game_dir: Path, first: dict, metas: dict, coverage: dict,
              clock_source: str, warnings: list[str], run_dir: Path, files: dict) -> dict:
    inputs = _read(game_dir / "production_inputs.json") or {}
    trim = inputs.get("trim") or {}
    seg_prov = (next(iter(metas.values()), {}) or {}).get("provenance") or {}
    puck_doc = None
    for path in sorted((game_dir / "puck").glob("*.puck.json")):
        puck_doc = _read(path)
        break
    retrack_doc = None
    if (game_dir / "puck_retracked").is_dir():
        for path in sorted((game_dir / "puck_retracked").glob("*.puck.json")):
            retrack_doc = _read(path)
            break
    entity_puck_prov = {}
    if (game_dir / "entity_puck").is_dir():
        for path in sorted((game_dir / "entity_puck").glob("*_seg*.json")):
            entity_puck_prov = (_read(path) or {}).get("provenance") or {}
            break
    occupancy_prov = {}
    for path in sorted((game_dir / "occupancy_inferred").glob("*_seg*.json")):
        occupancy_prov = (_read(path) or {}).get("provenance") or {}
        break
    if not trim:
        warnings.append("no recording fingerprint: production_inputs.json has no trim record")
    detector = seg_prov.get("person_detector") or {}
    camera = first.get("camera_provenance") or {}
    feature = camera.get("feature_seg") or {}
    point = (camera.get("settings") or {}).get("xy_model") or {}
    stages = _stage_records(game_dir, warnings)
    totals = {k: sum((c.get(k) or 0) for c in coverage.values()) for k in next(iter(coverage.values()))}
    return {
        "schema_version": SCHEMA_VERSION,
        "exporter": software.snapshot(),
        "stages": stages,
        "game_id": str(game_id),
        "run_id": run_id,
        "created_utc": created.isoformat(timespec="seconds"),
        "status": "complete",
        "license": DATA_LICENSE,
        "coordinates": coords.DESCRIPTION,
        "time": {
            "video_time_sec": "seconds in the recording; pass release or shot time, null for uncovered shots",
            "game_time_sec": "running game clock since the opening face-off, from the "
                             "broadcast clock; null where the clock was not readable",
            "clock_source": clock_source,
        },
        "input": {
            "recording_sha256": trim.get("sha256"),
            "recording_bytes": trim.get("size"),
            "fps": first.get("source_fps"),
            "processing_frame_size": first.get("frame_size"),
            "frame_stride": first.get("stride"),
        },
        "components": {
            "camera": {
                "model": _model_entry(feature.get("path") or first.get("model"), feature.get("sha256"),
                                      registered_path="rink/hrnet_w18_v3_multiseason.pt"),
                "smoothing": (first.get("camera_provenance") or {}).get("contract"),
            },
            "players": {
                "detector": {"name": "RT-DETRv2-R50", "repo": detector.get("repo"),
                             "revision": detector.get("revision"),
                             "image_size": detector.get("image_size"),
                             "confidence": detector.get("confidence")},
                "identity_model": _model_entry(seg_prov.get("checkpoint"), seg_prov.get("checkpoint_sha256")),
                "number_model": _model_entry(seg_prov.get("number_reader"), seg_prov.get("number_reader_sha256")),
                "role_model": _model_entry(seg_prov.get("nonplayer_clf"), seg_prov.get("nonplayer_clf_sha256"),
                                           registered_path="identity/npclf_v1.pt"),
                "position_model": _model_entry(point.get("path") or first.get("xy_model"), point.get("sha256"),
                                               registered_path="playerxy/v003.pt"),
                "tracking": first.get("tracking_version"),
                "identity_graph": (first.get("identity_graph_product") or {}).get("version"),
            },
            "puck": {
                "model": _model_entry((puck_doc or {}).get("checkpoint"), (puck_doc or {}).get("checkpoint_sha256")),
                "model_version": (puck_doc or {}).get("puck_version"),
                "entity_model_sha256": entity_puck_prov.get("model_sha256"),
                "tracker": (
                    (retrack_doc or {}).get("entity_puck_model_version")
                    or (puck_doc or {}).get("tracker_preset")
                ),
                "inferred": (
                    {
                        "model": None,
                        "version": f"entity_puck:{entity_puck_prov.get('model_version')}"
                        if entity_puck_prov.get("model_version")
                        else "entity_puck",
                        "recommended_min_prob": 0.0,
                    }
                    if entity_puck_prov
                    else {
                        "model": _model_entry(occupancy_prov.get("v2b_checkpoint"), occupancy_prov.get("v2b_sha256")),
                        "version": occupancy_prov.get("version"),
                        "recommended_min_prob": PUCK_INFERRED_MIN_PROB,
                    }
                ),
            },
        },
        "coverage": {
            "segments": len(coverage),
            "camera_valid_share": (totals["camera_valid_frames"] / totals["camera_frames"]
                                   if totals.get("camera_frames") else None),
            **{k: v for k, v in totals.items() if k != "puck_lattice_frames"},
            # frames the puck pass considered, over the segments that report it
            "puck_lattice_frames": totals.get("puck_lattice_frames"),
        },
        "warnings": warnings,
        "files": {
            name: {"rows": n, "bytes": (run_dir / name).stat().st_size, "sha256": _sha256(run_dir / name)}
            for name, n in sorted(files.items())
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--game-id", required=True)
    ap.add_argument("--out", required=True, help="output root; the run goes in <out>/<game>/runs/<run_id>")
    ap.add_argument("--season-start", type=int)
    ap.add_argument("--base-directory", default=str(t_config.DEFAULT_BASE_DIRECTORY))
    ap.add_argument("--run-id")
    args = ap.parse_args(argv)
    run_dir = export_game(args.game_id, Path(args.out), season_start=args.season_start,
                          base_directory=args.base_directory, run_id=args.run_id)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    print(f"[bundle] {run_dir}")
    for name, info in manifest["files"].items():
        print(f"[bundle]   {name:16s} {info['rows']:>9,} rows {info['bytes'] / 1e6:8.2f} MB")
    for warning in manifest["warnings"]:
        print(f"[bundle] WARNING {warning}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
