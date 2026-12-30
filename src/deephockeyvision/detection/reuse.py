"""Read-only, exact-frame reuse for full-game refreshes.

Only detector observations cross segment boundaries. Track IDs, team labels,
projection, shot boundaries and camera-dependent decisions are rebuilt.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

from deephockeyvision.detection import shared_cache
from deephockeyvision.video.trimmed_recording import trim_reference

_BAD_INPUT = (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError)


def source_for(requested: Path, target: Path, game: str, video: Path) -> Path | None:
    """Resolve the last retired layout only for an explicit in-place refresh."""
    try:
        source = requested.resolve()
        trim = trim_reference(video)
        if not trim or trim["game_id"] != game:
            return None
        if source == target.resolve():
            # The identity worker archives segment files before a layout change.
            # A pointer survives a pause between identity and puck.
            pointer = target / "retired_detection_source.json"
            if pointer.exists():
                ref = json.loads(pointer.read_bytes())
                if ref["trim"] == trim and str(ref["generation"]).isdecimal():
                    root = target.parent / ".superseded" / game
                    source = root / str(ref["generation"])
        receipt = json.loads((source / "production_inputs.json").read_bytes())
        if receipt.get("trim") != trim:
            return None
        return source
    except _BAD_INPUT:
        return None


def remember_retired(target: Path, backup: Path, video: Path) -> None:
    """Retain the trim receipt with the archived detections for stage resumes."""
    try:
        trim = trim_reference(video)
        receipt = (target / "production_inputs.json").read_bytes()
        if not trim or json.loads(receipt).get("trim") != trim:
            return
        (backup / "production_inputs.json").write_bytes(receipt)
        pointer = target / "retired_detection_source.json"
        tmp = pointer.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(dict(trim=trim, generation=backup.name)), encoding="utf-8")
        os.replace(tmp, pointer)
    except _BAD_INPUT as exc:
        print(f"[reuse] archive unavailable, continuing without reuse: {exc}", flush=True)


class FrameIndex:
    """Compact per-game index. Disagreeing overlap rows always miss."""

    def __init__(self):
        self.rows: dict[int, bytes] = {}
        self.conflicts: set[int] = set()
        self.sources: dict[str, str] = {}
        self.skipped = 0

    def add(self, name: str, digest: str, rows: dict[int, bytes]) -> None:
        self.sources[name] = digest
        for fi, data in rows.items():
            if fi not in self.conflicts and self.rows.setdefault(fi, data) != data:
                self.conflicts.add(fi)
                del self.rows[fi]

    def receipt(self) -> dict:
        return dict(release=os.environ.get("DHV_RELEASE"), unique=len(self.rows),
                    conflicts=len(self.conflicts), rejected_files=self.skipped,
                    sources=self.sources)

    def report(self, kind: str) -> None:
        print(f"[reuse] {kind}: {len(self.rows)} frames, {len(self.conflicts)} conflicts, "
              f"{self.skipped} rejected files", flush=True)


def can_seed_primary_boxes() -> bool:
    """A primary-only row cannot certify the absence of low-confidence boxes."""
    enabled = getattr(shared_cache, "low_conf_cache_enabled", None)
    return enabled is None or not enabled()


class PersonIndex(FrameIndex):
    @classmethod
    def load(cls, src: Path, game: str, video: Path, model: str, info: dict, ref: dict):
        index = cls()
        for path in sorted((src / "detections").glob(f"{game}_seg*.json")):
            try:
                payload = shared_cache.read_cache(path, video, model, video_ref=ref)
                if payload.get("viewport_native") is not None:
                    raise ValueError("viewport-normalized detector input")
                if payload.get("preprocess") != "native_bgr" or any(
                    payload[k] != info[k] for k in ("source_fps", "width", "height", "frame_count")
                ):
                    raise ValueError("other video geometry or preprocessing")
                rows = {}
                for row in payload["frames"]:
                    fi = row["frame_index"]
                    if (type(fi) is not int or not 0 <= fi < info["frame_count"] or fi in rows
                            or abs(row["video_time_sec"] - fi / info["source_fps"]) > 1e-6
                            or not isinstance(row["detections"], list)):
                        raise ValueError("invalid detection frame")
                    for box in row["detections"]:
                        if (len(box["bbox"]) != 4 or not 0 <= box["conf"] <= 1
                                or not all(math.isfinite(x) for x in box["bbox"])):
                            raise ValueError("invalid detection")
                    rows[fi] = json.dumps(row, sort_keys=True, separators=(",", ":"),
                                          allow_nan=False).encode()
                index.add(path.name, payload["fingerprint"], rows)
            except _BAD_INPUT:
                index.skipped += 1
        index.report("person")
        return index

    def seed(self, indices, *, info, ref, model, previous=None):
        """Pass a verified subset through the normal shared-cache merge."""
        wanted = set(indices)
        rows = {i: json.loads(self.rows[i]) for i in wanted if i in self.rows}
        # Prefer rows already materialized for this run, including fresh fills.
        detector = shared_cache.model_reference(model)
        if (previous and shared_cache.is_valid_stamp(previous)
                and previous["video"] == ref and previous["detector"] == detector
                and previous.get("viewport_native") is None):
            rows.update((r["frame_index"], r) for r in previous["frames"]
                        if r["frame_index"] in wanted)
        return shared_cache.stamp(dict(contract=shared_cache.CONTRACT, video=ref,
                                       detector=detector, **info, preprocess="native_bgr",
                                       frames=list(rows.values())))
