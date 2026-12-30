"""Check an output bundle as data only.

Reads JSON and Parquet and nothing else: no pickles, no pipeline code, so it
can run on a contributed bundle safely. It checks structure, not accuracy:

- every expected file is present, nothing else is, and each file's rows and
  sha256 match the manifest;
- every table has exactly the schema's columns and types;
- values are in range: positions near the rink, known states/roles/sides,
  probabilities in [0, 1], periods and game times present together;
- time runs forward within each track and segment, and no frame repeats;
- every player row belongs to a listed track;
- no text anywhere looks like a local file path.

Usage::

    python -m deephockeyvision.bundle.validate <run_dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from deephockeyvision.bundle import schema

# Positions beyond these are not plausible rink positions (feet; the rink is
# 200 x 85, and the camera projects people on the benches or in the stands a
# little outside it).
MAX_ABS_X_FT, MAX_ABS_Y_FT = 130.0, 80.0
_LOCAL_PATH = re.compile(r"([A-Za-z]:[\\/])|(^|\s)(/home/|/Users/|/mnt/|/data/|\\\\)")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def _forward(problems: list[str], name: str, keys: list, times: list, what: str) -> None:
    """Within each key, times (in row order) never go backwards."""
    last: dict = {}
    for key, t in zip(keys, times):
        if t is None:
            problems.append(f"{name}: {what} has a null time")
            return
        if key in last and t < last[key]:
            problems.append(f"{name}: time goes backwards within {what} {key}")
            return
        last[key] = t


def validate(run_dir: str | Path) -> list[str]:
    """Every problem found; an empty list means the bundle passed."""
    try:
        return _validate(Path(run_dir))
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError, RecursionError,
            OSError, ValueError) as exc:
        return [f"malformed or unreadable bundle: {exc}"]


def _check_periods(docs: dict, tables: dict, problems: list[str]) -> None:
    """Check stored clocks even when the original NHL feed is no longer available."""
    periods = docs.get("roster.json", {}).get("periods", [])
    # Older rosters provided only the period starts.
    if not periods or any("length_sec" not in p for p in periods):
        return
    bounds = {p["period"]: (p["start_game_time_sec"], p["length_sec"])
              for p in periods if p.get("type") != "SO"}
    segments = docs.get("segments.json", [])
    missing = bounds.keys() - {s["period"] for s in segments}
    if missing:
        problems.append(f"segments.json: missing periods {sorted(missing)}")
    for s in segments:
        p, span = s["period"], s.get("game_clock_elapsed_span_sec")
        if p not in bounds or not span or not 0 <= span[0] <= span[1] <= bounds[p][1]:
            problems.append(f"segments.json: invalid P{p} clock span {span}")
            break
    clock = tables.get("clock.parquet")
    if clock and clock["period"]:
        missing = bounds.keys() - set(clock["period"])
        if missing:
            problems.append(f"clock.parquet: missing periods {sorted(missing)}")
        previous = 0
        for p, t in zip(clock["period"], clock["game_time_sec"]):
            if (p not in bounds or p < previous or t is None
                    or not 0 <= t - bounds[p][0] <= bounds[p][1]):
                problems.append(f"clock.parquet: invalid P{p} game time {t}")
                break
            previous = p


def _check_plays(tables: dict, coverage: dict, problems: list[str]) -> None:
    """Validate the independent 10 Hz, pass and shot timelines."""
    counts = {}
    puck = tables.get("puck.parquet")
    if puck:
        heights = puck["z_ft"]
        if any(z is not None and (z < 0 or state == "inferred")
               for z, state in zip(heights, puck["state"])):
            problems.append("puck.parquet: invalid height or height on an inferred row")
        counts["puck_height_frames"] = len(heights) - heights.count(None)
    owner = tables.get("ownership.parquet")
    if owner:
        keys = list(zip(owner["segment"], owner["frame_index"]))
        counts["ownership_rows"] = len(keys)
        if len(set(keys)) != len(keys) or any(None in key for key in keys):
            problems.append("ownership.parquet: missing or repeated frame key")
        _forward(problems, "ownership.parquet", owner["segment"], owner["video_time_sec"], "segment")
        for i, blocked in enumerate(owner["non_broadcast"]):
            if blocked is None or (blocked and any(owner[k][i] is not None for k in (
                    "owner_entity_id", "owner_player_id", "owner_prob"))):
                problems.append("ownership.parquet: inconsistent non-broadcast owner")
                break
            if (blocked or owner["control_head"][i] is False) and any(owner[k][i] is not None for k in (
                    "control_entity_id", "control_player_id", "control_prob", "turnover_prob")):
                problems.append("ownership.parquet: control prediction on unavailable frame")
                break
    for name, key in (("passes", "pass_id"), ("shots", "event_id")):
        table = tables.get(name + ".parquet")
        if not table:
            continue
        ids = table[key]
        counts[name] = len(ids)
        if len(set(ids)) != len(ids) or None in ids:
            problems.append(f"{name}.parquet: missing or repeated {key}")
        if name == "shots":
            counts["shots_covered"] = table["covered"].count(True)
            counts["pre_shot_passes"] = table["has_pre_shot_pass"].count(True)
        for values in zip(*table.values()):
            row = dict(zip(table, values))
            t = row["video_time_sec"]
            receive = row["receive_video_sec"]
            if name == "passes":
                if t is None or receive is None or receive < t:
                    problems.append("passes.parquet: invalid release or reception time")
                    break
                continue
            passed = row["has_pre_shot_pass"]
            release = row["pass_release_video_sec"]
            if (row["covered"] is None or row["covered"] != (t is not None)
                    or (t is None and any(v is not None for v in (row["x_ft"], row["y_ft"], passed, receive)))
                    or (t is not None and (row["x_ft"] is None or passed is None))):
                problems.append("shots.parquet: inconsistent shot coverage")
                break
            if (bool(passed) != (release is not None) or bool(passed) != (row["pass_origin_x_ft"] is not None)
                    or (release is not None and (receive is None or release > receive))
                    or (receive is not None and receive > t)):
                problems.append("shots.parquet: inconsistent pre-shot pass")
                break
    if coverage:
        for key, value in counts.items():
            if coverage.get(key) != value:
                problems.append(f"{key} coverage differs from manifest")


def _check_versions(manifest, problems):
    def digest(value, length=64):
        return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{length}}}", value)

    def check_build(build):
        if not digest(build.get("source_sha256")):
            problems.append("missing or invalid source digest")
        if build.get("git_head") is not None and not digest(build["git_head"], 40):
            problems.append("invalid Git revision")

    check_build(manifest.get("exporter") or {})
    records = manifest.get("stages") or {}
    if set(records) != {"identity", "camera", "tracks", "puck", "entity_puck", "products"}:
        problems.append("missing or unexpected stage provenance")
    for stage, record in records.items():
        state, version, release = record["state"], record["stage_version"], record["release"]
        if state == "release_only":
            if version is not None or not digest(release, 40):
                problems.append(f"{stage}: invalid legacy release")
        elif state in ("local", "recorded"):
            if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", str(version)):
                problems.append(f"{stage}: invalid stage version")
            if (state == "recorded" and not digest(release, 40)) or (state == "local" and release is not None):
                problems.append(f"{stage}: inconsistent release")
            if state == "local" or record.get("software") is not None:
                check_build(record.get("software") or {})
        elif state not in ("unknown", "pending", "mixed", "unverified") or version or release:
            problems.append(f"{stage}: inconsistent provenance")


def _validate(run_dir: Path) -> list[str]:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    problems: list[str] = []
    try:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"manifest.json unreadable: {exc}"]
    version = manifest.get("schema_version")
    expected = schema.bundle_files(version)
    if version not in ("0.3.0", "0.4.0"):
        _check_versions(manifest, problems)
    present = {p.name for p in run_dir.iterdir()}
    for name in sorted(expected - present):
        problems.append(f"missing file {name}")
    for name in sorted(present - expected):
        problems.append(f"unexpected file {name}")
    listed = manifest.get("files") or {}
    for name in sorted((expected - {"manifest.json"}) & present):
        info = listed.get(name)
        if info is None:
            problems.append(f"{name} is not listed in the manifest")
        elif info.get("sha256") != _sha256(run_dir / name):
            problems.append(f"{name}: sha256 differs from the manifest")

    docs = {}
    for name in schema.JSON_FILES:
        if name in present:
            try:
                docs[name] = json.loads((run_dir / name).read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                problems.append(f"{name}: not JSON ({exc})")
    for name, doc in docs.items():
        for text in _strings(doc):
            if _LOCAL_PATH.search(text):
                problems.append(f"{name}: looks like a local path: {text[:80]!r}")
                break

    tables = {}
    specs = {**{f"{n}.parquet": cols for n, cols in schema.columns_for(version).items()},
             "clock.parquet": schema.CLOCK_COLUMNS}
    for name, cols in specs.items():
        if name not in present:
            continue
        # Own the stream even if Arrow fails while opening a damaged footer.
        # Otherwise the failed read can keep a staging file locked on Windows.
        try:
            with (run_dir / name).open("rb") as fh:
                table = pq.ParquetFile(fh).read()
        except (OSError, pa.ArrowException) as exc:
            problems.append(f"{name}: unreadable Parquet ({exc})")
            continue
        want = pa.schema([(c, getattr(pa, kind)()) for c, kind in cols.items()])
        if table.schema.remove_metadata() != want:
            problems.append(f"{name}: columns/types differ from schema {version}")
            continue
        info = listed.get(name) or {}
        if info.get("rows") != table.num_rows:
            problems.append(f"{name}: {table.num_rows} rows, manifest says {info.get('rows')}")
        for field in table.schema:
            values = table[field.name]
            if pa.types.is_string(field.type):
                if any(_LOCAL_PATH.search(s) for s in pc.unique(values).to_pylist() if s):
                    problems.append(f"{name}: local path in {field.name}")
            elif pa.types.is_floating(field.type) and pc.any(pc.invert(pc.is_finite(values))).as_py():
                problems.append(f"{name}: non-finite values in {field.name}")
        tables[name] = table.to_pydict()

    for name, t in tables.items():
        for key, values in t.items():
            if key.endswith("_prob") or key == "confidence":
                if any(v is not None and not 0 <= v <= 1 for v in values):
                    problems.append(f"{name}: {key} outside [0, 1]")
        if "period" in t:
            for p, g in zip(t["period"], t["game_time_sec"]):
                if (p is None) != (g is None):
                    problems.append(f"{name}: period and game_time_sec must be null together")
                    break
        for xcol, ycol in (("x_ft", "y_ft"), ("origin_x_ft", "origin_y_ft"),
                           ("dest_x_ft", "dest_y_ft"), ("pass_origin_x_ft", "pass_origin_y_ft")):
            if xcol in t:
                if any((x is None) != (y is None) for x, y in zip(t[xcol], t[ycol])):
                    problems.append(f"{name}: incomplete {xcol}/{ycol} pair")
                if any(x is not None and abs(x) > MAX_ABS_X_FT for x in t[xcol]) or \
                   any(y is not None and abs(y) > MAX_ABS_Y_FT for y in t[ycol]):
                    problems.append(f"{name}: positions far outside the rink")

    coverage = manifest.get("coverage") or {}
    _check_periods(docs, tables, problems)
    if version != "0.3.0":
        _check_plays(tables, coverage, problems)
    if coverage:
        segments = {s["segment"] for s in docs.get("segments.json", [])}
        for name in ("players", "tracks", "puck", "camera", "ownership", "passes", "shots"):
            t = tables.get(name + ".parquet")
            if t is not None and set(t["segment"]) - segments - ({None} if name == "shots" else set()):
                problems.append(f"{name}.parquet: segment missing from segments.json")
        if "camera.parquet" in tables:
            cam = tables["camera.parquet"]
            valid = cam["valid"].count(True)
            share = valid / len(cam["valid"]) if cam["valid"] else None
            if coverage.get("camera_valid_frames") != valid or coverage.get("camera_valid_share") != share:
                problems.append("camera.parquet: valid camera coverage differs from manifest")
        if "puck.parquet" in tables:
            for state in schema.PUCK_STATES:
                if tables["puck.parquet"]["state"].count(state) != coverage.get(f"puck_{state}_frames"):
                    problems.append(f"puck.parquet: {state} coverage differs from manifest")

    players, tracks = tables.get("players.parquet"), tables.get("tracks.parquet")
    if players is not None and "bbox_x0" in players:
        size = ((manifest.get("input") or {}).get("processing_frame_size") or [None, None])
        width, height = (float(size[0]), float(size[1])) if size[0] and size[1] else (1e9, 1e9)
        for x0, y0, x1, y1 in zip(players["bbox_x0"], players["bbox_y0"], players["bbox_x1"], players["bbox_y1"]):
            if x0 is None and y0 is None and x1 is None and y1 is None:
                continue
            if None in (x0, y0, x1, y1) or not (x0 < x1 and y0 < y1) or                x1 < 0 or y1 < 0 or x0 > width or y0 > height:
                problems.append("players.parquet: a detector box is incomplete, empty or off the frame")
                break
    if tracks is not None:
        if len(set(tracks["track_uid"])) != len(tracks["track_uid"]):
            problems.append("tracks.parquet: track_uid repeats")
        bad = {r for r in tracks["role"] if r is not None and r not in schema.ROLES}
        if bad:
            problems.append(f"tracks.parquet: unknown roles {sorted(bad)}")
    for name in ("players.parquet", "tracks.parquet", "passes.parquet", "shots.parquet"):
        t = tables.get(name)
        if t is not None:
            bad = {s for s in t["team_side"] if s is not None and s not in schema.TEAM_SIDES}
            if bad:
                problems.append(f"{name}: unknown team sides {sorted(bad)}")
    if players is not None and tracks is not None:
        orphan = set(players["track_uid"]) - set(tracks["track_uid"])
        if orphan:
            problems.append(f"players.parquet: {len(orphan)} track_uid not in tracks.parquet")
        _forward(problems, "players.parquet", players["track_uid"], players["video_time_sec"], "track")
        seen = set()
        for key in zip(players["track_uid"], players["frame_index"]):
            if key in seen:
                problems.append("players.parquet: a track has two rows for one frame")
                break
            seen.add(key)

    puck = tables.get("puck.parquet")
    if puck is not None:
        bad = {s for s in puck["state"] if s not in schema.PUCK_STATES}
        if bad:
            problems.append(f"puck.parquet: unknown states {sorted(bad)}")
        if any((s == "inferred") != (p is not None) for s, p in zip(puck["state"], puck["inferred_prob"])):
            problems.append("puck.parquet: inferred_prob must be set exactly on inferred rows")
        keys = list(zip(puck["segment"], puck["frame_index"]))
        if len(set(keys)) != len(keys):
            problems.append("puck.parquet: two puck estimates for one frame")

    camera = tables.get("camera.parquet")
    if camera is not None:
        _forward(problems, "camera.parquet", camera["segment"], camera["video_time_sec"], "segment")
        keys = list(zip(camera["segment"], camera["frame_index"]))
        if len(set(keys)) != len(keys):
            problems.append("camera.parquet: a frame repeats")

    events = tables.get("events.parquet")
    if events is not None:
        if "crossing_source" in events:
            for kind, area, x, y, src in zip(events["event_type"], events["rink_area"], events["x_ft"],
                                              events["y_ft"], events["crossing_source"]):
                if kind in ("zone_entry", "zone_exit") and x is not None:
                    if (src not in ("puck", "puck_retracked", "entity_puck_10hz")
                            or x != {"-x": -25., "+x": 25.}.get(area) or y is None or abs(y) > 42.5):
                        problems.append("events.parquet: invalid blue-line crossing")
                        break
        bad = {e for e in events["event_type"] if e not in schema.EVENT_TYPES}
        if bad:
            problems.append(f"events.parquet: unknown event types {sorted(bad)}")
        bad = {a for a in events["rink_area"] if a is not None and a not in schema.RINK_AREAS}
        if bad:
            problems.append(f"events.parquet: unknown rink areas {sorted(bad)}")
        if len(set(events["event_id"])) != len(events["event_id"]):
            problems.append("events.parquet: event_id repeats")
        if any(e is not None and e < t for t, e in zip(events["video_time_sec"], events["video_end_sec"])):
            problems.append("events.parquet: an event ends before it starts")

    clock = tables.get("clock.parquet")
    if clock is not None and any(b < a for a, b in zip(clock["video_time_sec"], clock["video_time_sec"][1:])):
        problems.append("clock.parquet: video_time_sec not in order")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    args = ap.parse_args(argv)
    problems = validate(args.run_dir)
    for problem in problems:
        print(f"[validate] FAIL {problem}")
    print(f"[validate] {'PASS' if not problems else f'{len(problems)} problem(s)'}: {args.run_dir}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
