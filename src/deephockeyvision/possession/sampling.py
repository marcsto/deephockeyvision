"""Sampling production tracks, puck and occupancy maps for possession decoding.

Moved verbatim from ``deephockeyvision.possession.production`` on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations

import bisect
import json
from pathlib import Path


SAMPLE_TOL_S = 0.15          # nearest production sample within this of a grid t


PUCK_STATES = ("tracked", "coasted")


class _Sampler:
    """Nearest-sample lookup over (t, payload) pairs."""

    def __init__(self, rows: list[tuple[float, object]]):
        rows.sort(key=lambda r: r[0])
        self.ts = [r[0] for r in rows]
        self.vals = [r[1] for r in rows]

    def at(self, t: float, tol: float = SAMPLE_TOL_S):
        if not self.ts:
            return None
        k = bisect.bisect_left(self.ts, t)
        best = None
        for j in (k - 1, k):
            if 0 <= j < len(self.ts):
                d = abs(self.ts[j] - t)
                if d <= tol and (best is None or d < best[0]):
                    best = (d, self.vals[j])
        return best[1] if best else None


def validate_camera_pair(tracks_doc: dict, puck_doc: dict) -> None:
    """Do not combine differently projected player and puck coordinates."""
    from deephockeyvision.rink.provenance import camera_output_fingerprint
    player_camera = ((tracks_doc.get("production_run") or {}).get("camera_fingerprint")
                     or camera_output_fingerprint(tracks_doc))
    puck_camera = puck_doc.get("camera_fingerprint")
    if player_camera and puck_camera and player_camera != puck_camera:
        raise ValueError("Possession player/puck camera generation mismatch; rebuild both products")


def occupancy_maps(clip_id: str, occupancy_dir: Path, puck_doc: dict):
    """The clip's stored occupancy maps, or ``None`` when the
    directory holds none for it.

    Maps derived from a different camera generation or a different puck track
    than ``puck_doc`` are rejected: possession must not mix generations.
    """
    from deephockeyvision.possession.occupancy_who import ClipMaps
    from deephockeyvision.puck.occupancy_inferred_pass import MAPS_SUFFIX

    side_path = Path(occupancy_dir) / f"{clip_id}.json"
    maps_path = Path(occupancy_dir) / f"{clip_id}{MAPS_SUFFIX}"
    if not side_path.exists() or not maps_path.exists():
        return None
    sidecar = json.loads(side_path.read_text(encoding="utf-8"))
    cam_a, cam_b = sidecar.get("camera_fingerprint"), puck_doc.get("camera_fingerprint")
    if cam_a and cam_b and cam_a != cam_b:
        raise ValueError("Possession occupancy-map/puck camera generation mismatch; rebuild the sidecar")
    det_a, det_b = sidecar.get("puck_checkpoint_sha256"), puck_doc.get("checkpoint_sha256")
    n_a, n_b = sidecar.get("n_tracker_frames"), len(puck_doc.get("frames") or [])
    if (det_a and det_b and det_a != det_b) or (n_a is not None and n_a != n_b):
        raise ValueError("Possession occupancy maps were derived from a different puck track; rebuild them")
    return ClipMaps.load(maps_path)
