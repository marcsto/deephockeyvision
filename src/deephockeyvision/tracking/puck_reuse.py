"""Replay screen-space puck evidence only. All rink decisions belong to the new camera."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct

from deephockeyvision.detection.reuse import FrameIndex, _BAD_INPUT

# This describes extraction, independent of tracker configuration and cameras.
EXTRACTION = ("contract", "video", "checkpoint_sha256", "puck_version", "preproc_version",
              "n_frames", "temporal_offsets", "amp", "stride", "k", "batch", "window_mode")
_POINT = struct.Struct("<ddd")


def _merge(frame, precise, size, k):
    """Use the unfiltered list for membership and ordered on-ice rows for precision."""
    peaks = frame["peaks"]
    kept = frame["rink_candidates"]
    fine = precise["candidates"]
    if len(peaks) != k or len(kept) != len(fine):
        return None
    result = bytearray()
    j = 0
    seen = set()
    for p in peaks:
        u, v, score = p["u"], p["v"], p["score"]
        if not (0 <= u <= size[0] and 0 <= v <= size[1] and 0 <= score <= 1):
            return None
        if (u, v) in seen:
            return None
        seen.add((u, v))
        if j < len(kept) and (u, v) == (kept[j]["u"], kept[j]["v"]):
            c = fine[j]
            if (c["frame_index"] != frame["fi"] or kept[j]["score"] != score
                    or not abs(c["u"] - u) <= .005001 or not abs(c["v"] - v) <= .005001
                    or not abs(c["score"] - score) <= .000051 or not 0 <= c["score"] <= 1):
                return None
            u, v, score = c["u"], c["v"], c["score"]
            j += 1
        result.extend(_POINT.pack(u, v, score))
    return bytes(result) if j == len(kept) else None


def _read_rows(clip, data, candidate, expected, fps, size, digest):
    fp = data["run_fingerprint"]
    first, last = fp["native_frame_span"]
    if (data.get("detection_reuse") or data.get("viewport_960") is not None
            or data["run_fingerprint_sha256"] != digest(fp)
            or any(fp[key] != expected[key] for key in EXTRACTION)
            or data["clip_id"] != clip or candidate["clip_id"] != clip
            or data["checkpoint_sha256"] != fp["checkpoint_sha256"]
            or data["native_frame_span"] != [first, last]
            or data["temporal_offsets"] != fp["temporal_offsets"]
            or candidate["version"] != "puck_track_candidates_v001"
            or candidate["meta"]["native_frame_span"] != [first, last]
            or candidate["meta"]["window_sec"] != fp["window_sec"]
            or candidate["stride"] != fp["stride"] or candidate["k"] != fp["k"]
            or data["frame_size"] != size or not math.isclose(data["source_fps"], fps, abs_tol=1e-6)
            or type(first) is not int or type(last) is not int or last < first
            or (last - first) % fp["stride"]):
        raise ValueError("incompatible extraction")
    rows = {}
    for fi, frame, fine in zip(range(first, last + 1, fp["stride"]), data["detector_frames"],
                               candidate["frames"], strict=True):
        if (frame["fi"] != fi or fine["fi"] != fi
                or not abs(frame["t"] - fi / fps) <= .000051
                or not abs(fine["t"] - fi / fps) <= .000051):
            raise ValueError("unexpected native frame")
        # Previously blocked frames have no peaks. They need inference if newly visible.
        packed = _merge(frame, fine, size, fp["k"])
        if packed:
            rows[fi] = packed
    return rows


class PuckIndex(FrameIndex):
    @classmethod
    def load(cls, src: Path, game: str, expected: dict, fps: float, size: list, digest):
        index = cls()
        for path in sorted((src / "puck").glob(f"{game}_seg*.puck.json")):
            clip = path.name.removesuffix(".puck.json")
            try:
                raw = path.read_bytes()
                fine = (src / "puck_candidates" / (clip + ".json")).read_bytes()
                rows = _read_rows(clip, json.loads(raw), json.loads(fine), expected, fps, size, digest)
                checksum = hashlib.sha256(raw)
                checksum.update(fine)
                index.add(clip, checksum.hexdigest(), rows)
            except _BAD_INPUT:
                index.skipped += 1
        index.report("puck")
        return index

    def peaks(self, fi: int):
        return [dict(u=u, v=v, score=score) for u, v, score in _POINT.iter_unpack(self.rows[fi])]
