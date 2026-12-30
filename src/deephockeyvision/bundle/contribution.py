"""Data-only checks and review metadata for one community game submission."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from deephockeyvision.bundle import schema
from deephockeyvision.bundle.validate import validate



def check_game_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{10}", value):
        raise ValueError("expected a ten-digit NHL game ID")
    return value


def check_teams(away: str, home: str) -> None:
    if away == home or not all(isinstance(t, str) and re.fullmatch("[A-Z]{2,3}", t)
                               for t in (away, home)):
        raise ValueError("expected distinct away and home team abbreviations")


def check_files(run: Path) -> frozenset[str]:
    if run.is_symlink() or not run.is_dir():
        raise ValueError("expected a bundle run directory")
    manifest = run / "manifest.json"
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("expected manifest.json as a regular file")
    doc = json.loads(manifest.read_bytes())
    if not isinstance(doc, dict):
        raise ValueError("invalid manifest")
    files = schema.bundle_files(doc.get("schema_version"))
    difference = {p.name for p in run.iterdir()} ^ files
    if difference:
        raise ValueError(f"missing or unexpected files: {sorted(difference)}")
    for name in files:
        path = run / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"{name} must be a regular file")
    return files


def _inspect(run: Path) -> dict:
    expected = check_files(run)
    raw = (run / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    game = check_game_id(manifest["game_id"])
    run_id = manifest["run_id"]
    if (not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", run_id)
            or re.fullmatch("CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", run_id, re.I)):
        raise ValueError("invalid run ID, use letters, digits, hyphens and underscores")
    if manifest["status"] != "complete":
        raise ValueError("only complete runs can be submitted")
    files = manifest["files"]
    if set(files) != expected - {"manifest.json"}:
        raise ValueError("manifest must list exactly the bundle payload")
    for name, info in files.items():
        if info["bytes"] != (run / name).stat().st_size:
            raise ValueError(f"{name}: byte count differs from manifest")
    problems = validate(run)
    if problems:
        raise ValueError("; ".join(problems))

    roster = json.loads((run / "roster.json").read_bytes())
    if roster["game_id"] != game:
        raise ValueError("roster game ID differs from manifest")
    away, home = (roster["teams"][side]["abbrev"] for side in ("away", "home"))
    check_teams(away, home)
    segments = json.loads((run / "segments.json").read_bytes())
    coverage = manifest["coverage"]
    if (not isinstance(segments, list) or not segments or len(segments) != coverage["segments"]
            or len(segments) != files["segments.json"]["rows"]
            or any(type(s["segment"]) is not int or s["segment"] < 0 for s in segments)
            or len({s["segment"] for s in segments}) != len(segments)):
        raise ValueError("missing, duplicate or inconsistent segments")
    for table, key in (("players", "player_rows"), ("camera", "camera_frames"), ("tracks", "tracks")):
        if not coverage[key] or coverage[key] != files[f"{table}.parquet"]["rows"]:
            raise ValueError(f"missing or inconsistent {table} coverage")
    puck_rows = files["puck.parquet"]["rows"]
    if not puck_rows or puck_rows != sum(coverage.get(f"puck_{s}_frames", 0) for s in schema.PUCK_STATES):
        raise ValueError("missing or inconsistent puck coverage")
    components = manifest["components"]
    if not all(isinstance(components[k], dict) and components[k] for k in ("camera", "players", "puck")):
        raise ValueError("missing component provenance")
    warnings = manifest["warnings"]
    if not isinstance(warnings, list) or not all(isinstance(w, str) for w in warnings):
        raise ValueError("invalid bundle warnings")
    # Older games can lack model identifiers. Preserve that uncertainty for
    # review instead of attributing their outputs to the current weights.
    missing = []
    for group, key in (("camera", "model"), ("players", "identity_model"),
                       ("players", "number_model"), ("players", "role_model"),
                       ("players", "position_model"), ("puck", "model")):
        entry = components[group].get(key) or {}
        if not all(entry.get(k) for k in ("name", "version", "sha256")):
            missing.append(f"{group}.{key}")
    if missing:
        warnings = warnings + ["Incomplete model provenance: " + ", ".join(missing)]
    # The manifest pins every file. A separate payload digest catches identical
    # exports even if a contributor regenerates the timestamp and run ID.
    payload = "".join(files[name]["sha256"] for name in sorted(files))
    return {
        "game_id": game, "run_id": run_id, "away": away, "home": home,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "payload_sha256": hashlib.sha256(payload.encode()).hexdigest(),
        "schema_version": manifest["schema_version"], "coverage": coverage,
        "components": components, "warnings": warnings,
        **({"stages": manifest["stages"], "exporter": manifest["exporter"]}
           if manifest["schema_version"] not in ("0.3.0", "0.4.0") else {}),
        "bytes": len(raw) + sum(info["bytes"] for info in files.values()),
    }


def inspect_bundle(run: Path) -> dict:
    """Return a review receipt only if the run and all its payload files agree."""
    try:
        receipt = _inspect(run)
        json.dumps(receipt, allow_nan=False)
        return receipt
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError, RecursionError) as exc:
        raise ValueError(f"malformed bundle: {exc}") from exc
