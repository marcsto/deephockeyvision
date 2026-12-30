"""Attribute completed game stages without relabelling reused work on a refresh."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re

from deephockeyvision.tracking import software, stage_versions

from deephockeyvision.alignment.temporal.data_models import write_json

FILE = "stage_releases.json"
OUTPUTS = {
    "identity": ("segments/seg_*.json",),
    "camera": ("camera_smoothed/*_seg*.json",),
    "tracks": ("tracks/*_seg*.tracks.json",),
    "puck": ("puck/*_seg*.puck.json",),
    "entity_puck": ("entity_puck/*_seg*.json", "metrics/game_possession.json", "metrics/game_shots.json"),
    "products": ("metrics/zone_time.json", "metrics/puck_zone_entries.json", "metrics/puck_zone_exits.json",
                 "metrics/game_passes.json", "metrics/game_bundle.json"),
}


def inventory(folder: Path, stage: str) -> dict:
    # Archives verify content hashes and preserve mtimes. Normalize to NTFS
    # precision so a Mac output can be checked after unpacking on Head.
    result = {}
    for pattern in OUTPUTS[stage]:
        for path in folder.glob(pattern):
            stat = path.stat()
            result[path.relative_to(folder).as_posix()] = [stat.st_size, stat.st_mtime_ns // 100]
    return result


def _read(path):
    try:
        doc = json.loads(path.read_bytes())
        return doc if isinstance(doc, dict) else {}
    except (ValueError, OSError):
        return {}


def comparison(folder: Path, stage: str, actual=(), target=(), *, history=None):
    """Legacy outputs get the baseline. Never grant a minor exception to a mixed write."""
    path = folder / FILE
    if history is None:
        history = _read(path)
    records = history.get("stages")
    if not isinstance(records, dict):
        records = {}
        if path.exists():
            return stage_versions.compare(stage, "invalid")
    record = records.get(stage, {})
    if not isinstance(record, dict):
        return stage_versions.compare(stage, "invalid")
    result = stage_versions.compare(stage, record.get("stage_version"), actual, target)
    if result.status == "COMPATIBLE" and record:
        if (record.get("state") != "recorded" or not record.get("outputs")
                or record["outputs"] != inventory(folder, stage)):
            return stage_versions.compare(stage, "unverified")
    return result


def requires_replacement(folder, stage):
    """A retired major cannot be repaired by smoothing, rejoining or resuming cached work."""
    records = _read(folder / FILE).get("stages", {})
    if not isinstance(records, dict) or not isinstance(records.get(stage, {}), dict):
        return True
    record = records.get(stage) or {}
    if record.get("state") == "pending" and record.get("replace_generation"):
        return True
    rows = stage_versions.HISTORY[stage]
    old = record.get("stage_version", next(iter(rows)))
    return (not isinstance(old, str) or old not in rows or
            stage_versions.parts(old)[0] != stage_versions.parts(stage_versions.current(stage))[0])


def refresh_stages(roots) -> list[str]:
    """Dependency closure in processing order. Tracking and base puck are siblings."""
    stages = set(roots)
    if stages - OUTPUTS.keys():
        raise ValueError("Unknown refresh stage")
    if "identity" in stages:
        stages.add("tracks")
    if "camera" in stages:
        stages.update(("tracks", "puck"))
    if stages.intersection(("tracks", "puck")):
        stages.add("entity_puck")
    if "entity_puck" in stages:
        stages.add("products")
    return [s for s in OUTPUTS if s in stages]


def current_recipe():
    sha = os.environ.get("DHV_RELEASE", "")
    if not re.fullmatch("[0-9a-f]{40}", sha) or sha not in Path(__file__).resolve().parts:
        sha = None
    switches = {k: v.strip().lower() for k, v in os.environ.items()
                if k.startswith("HOCKEYVISION_") and v.strip().lower() in
                ("0", "1", "true", "false", "on", "off", "yes", "no")}
    return dict(release=sha, switches=switches)


def refreshed(folder, stage, refresh_id):
    record = _read(folder / FILE).get("stages", {}).get(stage, {})
    return (record.get("stage_version") == stage_versions.current(stage)
            and record.get("refresh_id") == refresh_id and record.get("state") == "recorded"
            and all(record.get(k) == v for k, v in current_recipe().items())
            and record.get("outputs") == inventory(folder, stage))


def begin(folder: Path, stage: str, commands: list, *, refresh_id=None) -> dict:
    """Journal the initial inventory before a subprocess can be preempted."""
    folder.mkdir(parents=True, exist_ok=True)
    history = _read(folder / FILE)
    if not history:
        origin = _read(folder / "outputs_origin.json")
        history = {"schema": 1, "stages": {}, "legacy_origin": {
            k: origin.get(k) for k in ("hockeyvision_commit", "mode", "previous_commit", "stages")}}
    records = history["stages"]
    previous = records.get(stage, {})
    recipe = current_recipe()
    recipe["stage_version"] = stage_versions.current(stage)
    recipe["software"] = software.snapshot()
    same = recipe["release"] and all(previous.get(k) == v for k, v in recipe.items())
    if same and previous.get("state") == "pending" and previous.get("refresh_id") == refresh_id:
        return history
    for dependent in refresh_stages([stage])[1:]:
        records.get(dependent, {}).pop("refresh_id", None)
    before = inventory(folder, stage)
    if same and previous.get("state") == "recorded" and before == previous.get("outputs"):
        before = {}
    records[stage] = dict(**recipe, state="pending", before=before, refresh_id=refresh_id,
                          replace_generation=requires_replacement(folder, stage),
                          rejoin=any("--rejoin" in cmd for cmd in commands))
    write_json(folder / FILE, history)
    return history


def finish(folder: Path, stage: str, history: dict) -> None:
    record = history["stages"][stage]
    outputs = inventory(folder, stage)
    before = record.pop("before")
    reused = sum(before.get(path) == stamp for path, stamp in outputs.items())
    record["software_changed"] = record.get("software") != software.snapshot()
    record.update(outputs=outputs, reused=reused, state=(
        "unknown" if not record["release"] or not outputs else
        "mixed" if reused or record["rejoin"] else "recorded"))
    write_json(folder / FILE, history)
