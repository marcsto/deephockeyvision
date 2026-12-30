"""The production viewer: full games or output bundles (8778).

Browses a processed game (``tracking.game_tracks`` output under
``games/<game>/tracks/``) or an output bundle (``bundle.export``; with
``--video`` the recording it was made from, without it the rink alone):
synced broadcast frame + top-down rink per segment, every box/dot labelled
with its track id AND attached identity (name/sweater, team-coloured). The
viewer renders the identities already accepted by the production artifact
without adding a second set of UI thresholds; join evidence remains visible
in the inspector.

Optional sources and layers come from ``visualization.viewer_extensions``,
found at run time and never named here. Raw detector/classifier layers,
rounded rink geometry, camera overlays, cached rink segmentation,
tracked/coasted puck trajectories, and crop/HRNet probes are available
whenever the recording (and, for the probes, the models) are.

Playback uses a cached per-segment MP4 made from the exact sampled source frames
present in the track payload. The browser decodes that video natively;
``requestVideoFrameCallback`` drives both overlays from the frame actually
presented, preserving frame/box alignment during playback and seeking.

Run::

    python -m deephockeyvision.visualization.game_track_viewer --game 2025030127         --season-start 2025 --port 8778

    python -m deephockeyvision.visualization.game_track_viewer         --bundle <bundles>/2026020379 --video <recording>.mp4 --port 8778
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from bisect import bisect_left
from collections import OrderedDict, deque
from concurrent.futures import Future, ProcessPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.alignment.temporal.data_models import read_json
from deephockeyvision.identity import config as i_config
from deephockeyvision.device import default_device
from deephockeyvision.tracking import box_lineage
from deephockeyvision.tracking.camera_geometry import CameraParams, apply_homography_points

DEFAULT_PORT = 8778
# One registry decides what "production puck" means everywhere (v012 since
# 2026-11-14); the UI substitutes __PUCK_VERSION__ at serve time.
from deephockeyvision.tracking.puck_registry import (  # noqa: E402
    PRODUCTION_PUCK_CHECKPOINT,
    PRODUCTION_PUCK_VERSION,
)


def _identity_text(identity: dict | None) -> str | None:
    if not identity:
        return None
    name = identity.get("name")
    sweater = identity.get("sweater", identity.get("sweater_number"))
    # Position (roster G/D/C/L/R) rides along when the payload carries it.
    # The goalie is the one skater whose behaviour reads a play on its own
    # (retreating to play a dump, setting up behind the net), so it belongs
    # in the label rather than buried in the payload.
    position = identity.get("position")
    suffix = f" ({position})" if position else ""
    if name and sweater is not None:
        return f"{name} #{sweater}{suffix}"
    if name:
        return f"{name}{suffix}"
    if sweater is not None:
        return f"#{sweater}{suffix}"
    return None


def cut_inferred_sidecar(payload: dict, min_prob: float | None = None) -> dict:
    """Keep the inferred-puck rows at or above a confidence cut.

    ``min_prob=None`` uses the sidecar's own ``default_min_prob``. Occupancy
    sidecars answer every tracker-silent frame and carry one;
    picker sidecars are already cut at their tau, carry none, and
    pass through unchanged. The cut is reported in the ``tau`` field.
    """
    cut = payload.get("default_min_prob") if min_prob is None else min_prob
    if cut is None:
        return payload
    frames = [row for row in payload.get("frames", [])
              if row.get("prob") is not None and float(row["prob"]) >= float(cut)]
    return {**payload, "frames": frames, "n_inferred": len(frames), "tau": float(cut)}


def _puck_emitted_frame_indices(puck_track_payload: dict | None) -> list[int]:
    """Sorted frame indices where a 30 Hz puck track emitted a tracked or coasted state."""
    fis: list[int] = []
    for row in (puck_track_payload or {}).get("frames", []):
        if row.get("state") not in ("tracked", "coasted"):
            continue
        if row.get("x", row.get("x_in")) is None or row.get("y", row.get("y_in")) is None:
            continue
        fi = row.get("fi", row.get("frame_index"))
        if fi is not None:
            fis.append(int(fi))
    return sorted(set(fis))


def _has_near_frame(sorted_fis: list[int], fi: int, tol: int) -> bool:
    if not sorted_fis:
        return False
    pos = bisect_left(sorted_fis, fi)
    for cand in sorted_fis[max(pos - 1, 0):pos + 1]:
        if abs(cand - fi) <= tol:
            return True
    return False


def merge_puck_track_payload(
    retracked_doc: dict | None,
    base_doc: dict | None,
) -> dict | None:
    """Prefer the entity-retracked 30 Hz puck track while keeping raw detector peaks."""
    if retracked_doc is not None and retracked_doc.get("frames") is not None:
        merged = dict(retracked_doc)
        if base_doc is not None:
            if not merged.get("detector_frames") and base_doc.get("detector_frames"):
                merged["detector_frames"] = base_doc["detector_frames"]
            if not merged.get("checkpoint") and base_doc.get("checkpoint"):
                merged["checkpoint"] = base_doc["checkpoint"]
        merged["puck_source"] = "entity_retrack"
        return merged
    return base_doc


def filter_inferred_for_silent_puck(
    inferred_doc: dict | None,
    puck_track_payload: dict | None,
    *,
    tol: int = 2,
) -> dict | None:
    """Drop inferred-puck rows on frames where the displayed 30 Hz tracker already emitted."""
    if inferred_doc is None:
        return None
    emitted = _puck_emitted_frame_indices(puck_track_payload)
    if not emitted:
        return inferred_doc
    kept = [
        row for row in inferred_doc.get("frames", [])
        if row.get("fi") is not None and not _has_near_frame(emitted, int(row["fi"]), tol)
    ]
    return {
        **inferred_doc,
        "frames": kept,
        "n_inferred": len(kept),
        "n_silent_frames": max(len(kept), int(inferred_doc.get("n_silent_frames") or 0)),
    }


def entity_puck_to_inferred_sidecar(
    ep_doc: dict | None,
    *,
    fps: float = 60.0,
    puck_track_payload: dict | None = None,
    min_prob: float | None = None,
) -> dict | None:
    """Adapt a 10 Hz entity-puck sidecar into the viewer's tracker-silent inferred lane."""
    if not ep_doc:
        return None
    raw_frames = ep_doc.get("frames") or []
    if not raw_frames:
        return None
    doc_fps = float(ep_doc.get("fps") or fps or 60.0)
    emitted = _puck_emitted_frame_indices(puck_track_payload)
    prov = ep_doc.get("provenance") or {}
    model_version = str(prov.get("model_version") or "").strip()
    version_tag = f"entity_puck:{model_version}" if model_version else "entity_puck"
    silent_rows: list[dict] = []
    n_silent = 0
    for row in raw_frames:
        if row.get("non_broadcast"):
            continue
        t_val = row.get("t")
        fi_raw = row.get("fi")
        if fi_raw is None:
            if t_val is None:
                continue
            fi = int(round(float(t_val) * doc_fps))
        else:
            fi = int(fi_raw)
        ret_state = row.get("retracked_puck_state")
        if ret_state is not None and int(ret_state) in (1, 2):
            continue
        if emitted and _has_near_frame(emitted, fi, tol=2):
            continue
        n_silent += 1
        x_val = row.get("x", row.get("x_in"))
        y_val = row.get("y", row.get("y_in"))
        if x_val is None or y_val is None:
            continue
        prob_raw = row.get("prob", row.get("puck_conf"))
        prob = None if prob_raw is None else float(prob_raw)
        silent_rows.append({
            "fi": fi,
            "t": None if t_val is None else float(t_val),
            "x": float(x_val),
            "y": float(y_val),
            "prob": prob,
            "source": str(row.get("source") or "entity_puck"),
        })
    step_frames = max(1, int(round(doc_fps * 0.1)))
    sidecar = {
        "version": version_tag,
        "default_min_prob": 0.0,
        "snap_tol_frames": max(2, step_frames // 2),
        "n_lattice_frames": len(raw_frames),
        "n_silent_frames": n_silent,
        "n_scored": n_silent,
        "n_inferred": len(silent_rows),
        "frames": silent_rows,
    }
    return cut_inferred_sidecar(sidecar, min_prob)


def entity_puck_to_retrack_doc(ep_doc: dict | None) -> dict | None:
    """Extract the 30 Hz entity-retracked puck payload from a clip-level entity-puck sidecar."""
    if not ep_doc:
        return None
    frames = ep_doc.get("retracked_puck_30hz")
    if not frames:
        return None
    prov = ep_doc.get("provenance") or {}
    segs = {f.get("seg") for f in frames if f.get("seg") is not None}
    return {
        "entity_puck_model_version": prov.get("model_version"),
        "entity_puck_model_sha256": prov.get("model_sha256"),
        "n_segments": len(segs) if segs else None,
        "frames": frames,
        "puck_source": "entity_retrack",
    }


def _apply_extensions(source, data: dict, payload: dict, clip_id: str | None) -> None:
    """Merge each viewer extension's extra segment keys into ``data``."""
    from deephockeyvision.visualization import viewer_extensions

    for extension in viewer_extensions.load():
        hook = getattr(extension, "segment_layers", None)
        extra = hook(source, data, payload, clip_id) if hook else None
        if extra:
            data.update(extra)


_VIEWER_API_PREFIXES = (
    "/segments",
    "/data?",
    "/video-meta?",
    "/video?",
    "/hrnet?",
    "/hrnet-cached?",
    "/hrnet-cached-image?",
    "/hrnet-image?",
    "/segmentation-status",
    "/segmentation-control",
    "/segmentation-playhead",
    "/crop-model",
    "/puck-model",
)


def _prefix_page_urls(html: str, base_prefix: str) -> str:
    if not base_prefix:
        return html
    prefix = base_prefix.rstrip("/")
    for route in _VIEWER_API_PREFIXES:
        for quote in ("'", '"', "`"):
            html = html.replace(f"{quote}{route}", f"{quote}{prefix}{route}")
    return html


def _prefix_meta_urls(meta: dict, base_prefix: str) -> dict:
    if not base_prefix or not isinstance(meta, dict):
        return meta
    prefix = base_prefix.rstrip("/")
    out = dict(meta)
    for key in ("src", "video_url", "overlay_url"):
        val = out.get(key)
        if isinstance(val, str) and val.startswith("/") and not val.startswith(prefix + "/"):
            out[key] = prefix + val
    return out


def _render_page(game_id: str, extensions=None, *, base_prefix: str = "") -> str:
    """The viewer page with every extension's controls, text and script."""
    if extensions is None:
        from deephockeyvision.visualization import viewer_extensions

        extensions = viewer_extensions.load()

    def joined(attribute: str) -> str:
        return "".join(getattr(extension, attribute, "") for extension in extensions)

    html = (
        _PAGE.replace("__EXT_CONTROLS__", joined("CONTROLS_HTML"))
        .replace("__EXT_LEGEND__", joined("LEGEND_HTML"))
        .replace("__EXT_EXPLAIN__", joined("EXPLAIN_HTML"))
        .replace("__EXT_SCRIPT__", joined("SCRIPT"))
        .replace("__GAME__", game_id)
        .replace("__PUCK_VERSION__", PRODUCTION_PUCK_VERSION)
    )
    return _prefix_page_urls(html, base_prefix)


def _segment_data_from_payload(
    payload: dict,
    segment: int,
    *,
    mode: str = "full_game",
    puck_track_payload: dict | None = None,
    prior_inferred_payload: dict | None = None,
    latent_inferred_payload: dict | None = None,
    compare_payload: dict | None = None,
) -> dict:
    """Adapt one production track payload to the viewer's segment contract.

    Graph output may split/re-number a baseline trajectory while detections
    retain the original ``track_id``.  Resolve boxes through the per-frame
    ``source_track_id`` mapping, which is also what the graph debugger used.
    """
    frame_size = tuple(int(v) for v in payload["frame_size"])
    lineage = box_lineage.resolve(payload, compare_payload, label=_identity_text)

    by_frame: dict[str, list[dict]] = {}
    camera_by_frame: dict[str, dict] = {}
    puck_input_by_frame: dict[int, dict] = {}
    for puck_frame in (puck_track_payload or {}).get("frames", []):
        puck_fi = puck_frame.get("fi", puck_frame.get("frame_index"))
        if puck_fi is not None:
            puck_input_by_frame[int(puck_fi)] = puck_frame
    # The puck is tracked on its OWN sample lattice (stride 2, starting at
    # the window's first frame) while the camera payload carries the camera
    # lattice (stride 4 in production). Those coincide only when the window
    # start happens to be even, so an exact-fi join silently drops the whole
    # tracked-puck overlay on the other half of clips. Snap to the nearest
    # puck sample within one camera step instead.
    puck_sample_fis = sorted(puck_input_by_frame)

    def _nearest_puck(fi: int, tol: int = 2) -> dict | None:
        exact = puck_input_by_frame.get(fi)
        if exact is not None or not puck_sample_fis:
            return exact
        pos = bisect_left(puck_sample_fis, fi)
        best = None
        for cand in puck_sample_fis[max(pos - 1, 0):pos + 1]:
            if abs(cand - fi) <= tol and (best is None or abs(cand - fi) < abs(best - fi)):
                best = cand
        return None if best is None else puck_input_by_frame[best]
    # The picker's inferred points live on the SAME stride-2
    # funnel lattice as the candidates, so they need the identical nearest-fi
    # snap onto the stride-4 camera lattice the viewer draws on.
    prior_input_by_frame: dict[int, dict] = {}
    for prior_frame in (prior_inferred_payload or {}).get("frames", []):
        prior_fi = prior_frame.get("fi")
        if prior_fi is not None:
            prior_input_by_frame[int(prior_fi)] = prior_frame
    prior_sample_fis = sorted(prior_input_by_frame)

    prior_tol = max(2, int((prior_inferred_payload or {}).get("snap_tol_frames") or 2))

    def _nearest_prior(fi: int, tol: int = prior_tol) -> dict | None:
        exact = prior_input_by_frame.get(fi)
        if exact is not None or not prior_sample_fis:
            return exact
        pos = bisect_left(prior_sample_fis, fi)
        best = None
        for cand in prior_sample_fis[max(pos - 1, 0):pos + 1]:
            if abs(cand - fi) <= tol and (best is None or abs(cand - fi) < abs(best - fi)):
                best = cand
        return None if best is None else prior_input_by_frame[best]
    prior_by_frame: dict[str, dict] = {}
    # Latent-consensus lane: rows live on the same stride-2 funnel
    # lattice as the picker's, so they get the identical nearest-fi snap.
    latent_input_by_frame: dict[int, dict] = {}
    for latent_frame in (latent_inferred_payload or {}).get("frames", []):
        latent_fi = latent_frame.get("fi")
        if latent_fi is not None:
            latent_input_by_frame[int(latent_fi)] = latent_frame
    latent_sample_fis = sorted(latent_input_by_frame)

    def _nearest_latent(fi: int, tol: int = 2) -> dict | None:
        exact = latent_input_by_frame.get(fi)
        if exact is not None or not latent_sample_fis:
            return exact
        pos = bisect_left(latent_sample_fis, fi)
        best = None
        for cand in latent_sample_fis[max(pos - 1, 0):pos + 1]:
            if abs(cand - fi) <= tol and (best is None or abs(cand - fi) < abs(best - fi)):
                best = cand
        return None if best is None else latent_input_by_frame[best]
    latent_by_frame: dict[str, dict] = {}
    # The raw peaks need the SAME nearest-fi snap as the tracked puck. They were
    # keyed by the detector's own fi and looked up exactly, so on any clip whose
    # detector lattice is phase-offset from the drawn one the entire cyan layer
    # silently rendered nothing — measured 0/376 frames on all 5 clips of a
    # viewer run, while 65-112 frames per clip carried peaks above the
    # UI's 0.10 filter. Same failure the tracked puck already had fixed below.
    detector_input_by_frame: dict[int, dict] = {}
    for detector_frame in (puck_track_payload or {}).get("detector_frames", []):
        detector_fi = detector_frame.get("fi", detector_frame.get("frame_index"))
        if detector_fi is not None:
            detector_input_by_frame[int(detector_fi)] = detector_frame
    detector_sample_fis = sorted(detector_input_by_frame)

    def _nearest_detector(fi: int, tol: int = 2) -> dict | None:
        exact = detector_input_by_frame.get(fi)
        if exact is not None or not detector_sample_fis:
            return exact
        pos = bisect_left(detector_sample_fis, fi)
        best = None
        for cand in detector_sample_fis[max(pos - 1, 0):pos + 1]:
            if abs(cand - fi) <= tol and (best is None or abs(cand - fi) < abs(best - fi)):
                best = cand
        return None if best is None else detector_input_by_frame[best]
    puck_detector_by_frame: dict[str, dict] = {}
    puck_by_frame: dict[str, dict] = {}
    for frame in payload["frames"]:
        fi = int(frame["frame_index"])
        camera = frame.get("camera")
        h_image_to_rink = None
        if camera:
            params = CameraParams.from_record(camera)
            h_rink_to_image = params.rink_to_image(*frame_size)
            h_image_to_rink = params.image_to_rink(*frame_size)
            camera_by_frame[str(fi)] = {
                "h": [round(float(v), 9) for v in h_rink_to_image.reshape(-1)],
                "fov": camera.get("fov_deg"),
                "roll": camera.get("roll_deg"),
                "center": camera.get("center_inches"),
                "target": camera.get("target_xy_inches"),
                "chamfer": camera.get("chamfer_median_px"),
                "prior_dev": camera.get("prior_deviation_px"),
                "gate": bool(frame.get("passed_gate")) and frame.get("camera_trust") != "non_broadcast",
                "gate_raw": bool(frame.get("passed_gate_raw", frame.get("passed_gate"))),
                "interpolated": bool(frame.get("camera_interpolated")),
                "smoothed": bool(frame.get("camera_smoothed")),
                "solve_mode": frame.get("solve_mode"),
                "num_features": frame.get("num_features"),
                "trust": frame.get("camera_trust"),
            }
        puck = _nearest_puck(fi)
        if puck is not None:
            puck_row = {
                "fi": fi,
                "puck_fi": puck.get("fi", puck.get("frame_index")),
                "t": puck.get("t"),
                "x": puck.get("x", puck.get("x_in")),
                "y": puck.get("y", puck.get("y_in")),
                "vx": puck.get("vx", puck.get("vx_in_s")),
                "vy": puck.get("vy", puck.get("vy_in_s")),
                "sigma": puck.get("sigma", puck.get("sigma_in")),
                "state": puck.get("state"),
                "score": puck.get("score"),
            }
            if camera and puck_row["x"] is not None and puck_row["y"] is not None:
                uv = apply_homography_points(
                    h_rink_to_image, [[float(puck_row["x"]), float(puck_row["y"])]]
                )[0]
                puck_row["u"], puck_row["v"] = round(float(uv[0]), 1), round(float(uv[1]), 1)
                puck_row["in_frame"] = (
                    0 <= puck_row["u"] <= frame_size[0]
                    and 0 <= puck_row["v"] <= frame_size[1]
                )
            puck_by_frame[str(fi)] = puck_row
        detector_frame = _nearest_detector(fi)
        if detector_frame is not None:
            det_fi = detector_frame.get("fi", detector_frame.get("frame_index"))
            puck_detector_by_frame[str(fi)] = {
                "fi": fi,
                "det_fi": int(det_fi) if det_fi is not None else None,
                "t": detector_frame.get("t"),
                "peaks": list(detector_frame.get("peaks", [])),
                "rink_candidates": list(detector_frame.get("rink_candidates", [])),
            }
        prior = _nearest_prior(fi)
        if prior is not None:
            prior_row = {
                "fi": fi,
                "prior_fi": prior.get("fi"),
                "t": prior.get("t"),
                "x": prior.get("x"),
                "y": prior.get("y"),
                "prob": prior.get("prob"),
                "source": prior.get("source"),
            }
            if camera and prior_row["x"] is not None and prior_row["y"] is not None:
                uv = apply_homography_points(
                    h_rink_to_image, [[float(prior_row["x"]), float(prior_row["y"])]]
                )[0]
                prior_row["u"], prior_row["v"] = round(float(uv[0]), 1), round(float(uv[1]), 1)
                prior_row["in_frame"] = (
                    0 <= prior_row["u"] <= frame_size[0]
                    and 0 <= prior_row["v"] <= frame_size[1]
                )
            prior_by_frame[str(fi)] = prior_row
        latent = _nearest_latent(fi)
        if latent is not None:
            latent_row = {
                "fi": fi,
                "latent_fi": latent.get("fi"),
                "t": latent.get("t"),
                "x": latent.get("x"),
                "y": latent.get("y"),
                "prob": latent.get("prob"),
                "spread_in": latent.get("spread_in"),
                "source": latent.get("source"),
                "scoreable": latent.get("scoreable"),
            }
            if camera and latent_row["x"] is not None and latent_row["y"] is not None:
                uv = apply_homography_points(
                    h_rink_to_image, [[float(latent_row["x"]), float(latent_row["y"])]]
                )[0]
                latent_row["u"], latent_row["v"] = round(float(uv[0]), 1), round(float(uv[1]), 1)
                latent_row["in_frame"] = (
                    0 <= latent_row["u"] <= frame_size[0]
                    and 0 <= latent_row["v"] <= frame_size[1]
                )
            latent_by_frame[str(fi)] = latent_row
        boxes = []
        frame_players = (
            []
            if frame.get("camera_trust") == "non_broadcast"
            else frame.get("players", [])
        )
        for player in frame_players:
            raw_track_id = player.get("track_id")
            source_track_id = player.get("source_track_id", raw_track_id)
            display_track_id, compare_name = box_lineage.box_track(lineage, player, fi)
            box = {
                "t": display_track_id,
                "source_t": source_track_id,
                "product_t": raw_track_id,
                "compare_name": compare_name,
                "b": [round(float(v), 1) for v in player["bbox"]],
                "team": player.get("team"),
                "team_conf": player.get("team_conf"),
                "conf": player.get("conf"),
                "clf": player.get("clf"),
                "u": player.get("u"),
                "v": player.get("v"),
                "um": player.get("u_model"),
                "vm": player.get("v_model"),
                "sigma": player.get("sigma_px"),
                "x": player.get("x_in"),
                "y": player.get("y_in"),
                "on_rink": player.get("on_rink"),
                "xy_source": player.get("xy_source"),
            }
            if h_image_to_rink is not None and player.get("u") is not None and player.get("v") is not None:
                foot = apply_homography_points(h_image_to_rink, [[player["u"], player["v"]]])[0]
                box["xf"], box["yf"] = round(float(foot[0]), 1), round(float(foot[1]), 1)
            boxes.append(box)
        if boxes:
            by_frame[str(fi)] = boxes

    tracks = [
        {
            "id": track["track_id"],
            "source_id": track.get("source_track_id", track["track_id"]),
            "team": track["team"],
            "identity": track.get("identity"),
            "clf": track.get("clf"),
            "camera_persistence": track.get("camera_persistence"),
            "frames": [
                [
                    frame["frame_index"], frame["x_in"], frame["y_in"],
                    frame["vx_in_s"], frame["vy_in_s"],
                    int(frame["interpolated"]), int(frame["ambiguous"]),
                ]
                for frame in track["frames"]
            ],
        }
        for track in payload["tracks"]
    ]
    clip_id = payload.get("clip_id")
    return {
        "segment": segment,
        "clip_id": clip_id,
        "mode": mode,
        "frame_size": list(frame_size),
        "fps": payload.get("source_fps", 60.0),
        "stride": payload.get("stride", 2),
        "frame_indices": [int(frame["frame_index"]) for frame in payload["frames"]],
        "n_tracks": payload.get("n_tracks", len(tracks)),
        "tracks": tracks,
        "by_frame": by_frame,
        "camera_by_frame": camera_by_frame,
        "puck_track": {
            "checkpoint": (puck_track_payload or {}).get("checkpoint"),
            "model_version": (puck_track_payload or {}).get("entity_puck_model_version"),
            "source": (puck_track_payload or {}).get("puck_source")
            or ("entity_retrack" if (puck_track_payload or {}).get("entity_puck_model_version") else "puck_track"),
            "n_segments": (puck_track_payload or {}).get("n_segments"),
            "frames": list(puck_by_frame.values()),
            "by_frame": puck_by_frame,
            "detector_by_frame": puck_detector_by_frame,
        } if (puck_by_frame or puck_detector_by_frame) else None,
        # Picker report surface: the picker's own emissions, kept in a
        # SEPARATE lane from puck_track because they are 72-in report grade and
        # never enter the 24-in product table.
        "prior_inferred": {
            "version": (prior_inferred_payload or {}).get("version"),
            "tau": (prior_inferred_payload or {}).get("tau"),
            "n_lattice_frames": (prior_inferred_payload or {}).get("n_lattice_frames"),
            "n_silent_frames": (prior_inferred_payload or {}).get("n_silent_frames"),
            "n_scored": (prior_inferred_payload or {}).get("n_scored"),
            "n_inferred": (prior_inferred_payload or {}).get("n_inferred"),
            "by_frame": prior_by_frame,
        } if prior_by_frame else None,
        # Latent-consensus report lane, structurally parallel to the
        # picker's: silent-frame-only, 72-in report grade, never product state.
        "latent_inferred": {
            "version": (latent_inferred_payload or {}).get("version"),
            "tau": (latent_inferred_payload or {}).get("tau"),
            "n_lattice_frames": (latent_inferred_payload or {}).get("n_lattice_frames"),
            "n_silent_frames": (latent_inferred_payload or {}).get("n_silent_frames"),
            "n_scored": (latent_inferred_payload or {}).get("n_scored"),
            "n_inferred": (latent_inferred_payload or {}).get("n_inferred"),
            "n_scoreable": (latent_inferred_payload or {}).get("n_scoreable"),
            "train_game": (latent_inferred_payload or {}).get("train_game"),
            "by_frame": latent_by_frame,
        } if latent_by_frame else None,
        "models": {"hrnet_solve": payload.get("model")},
        "rink": t_config.rink_geometry(),
        "video_path": payload.get("video_path"),
    }


class GameTracks:
    """Lazy per-segment loader over a game_tracks out-dir."""

    def __init__(self, game_id: str, season_start: int, base_directory,
                 camera_dir: str | Path | None = None,
                 inferred_min_prob: float | None = None) -> None:
        self.game_id = game_id
        root = i_config.identity_intermediate_dir(season_start, base_directory) / "games" / game_id
        self.root = root
        self.tracks_dir = root / "tracks"
        self.segments_dir = root / "segments"
        self.inferred_min_prob = inferred_min_prob
        # Optional camera override tracks payloads BAKE the camera
        # they were built with; this substitutes per-frame camera/gate fields
        # from another camera artifact dir (e.g. camera_smoothed_trust_v001)
        # so refined smoothing/trust can be reviewed without rebuilding
        # tracks. Player XY / boxes stay from the baked cameras — the rink
        # overlay, camera card and trust badges reflect the override.
        self.camera_dir = Path(camera_dir) if camera_dir else None
        paths = sorted(self.tracks_dir.glob(f"{game_id}_seg*.tracks.json"))
        if not paths:
            raise SystemExit(f"no tracks at {self.tracks_dir} — run tracking.game_tracks first")
        self.seg_paths: dict[int, Path] = {int(p.stem.rsplit("seg", 1)[1].split(".")[0]): p for p in paths}
        self._cache: OrderedDict[int, dict] = OrderedDict()
        self._lock = threading.Lock()
        self.video_path: str | None = None
        self.frame_size: tuple[int, int] = (1280, 720)

    def segment_index(self) -> list[dict]:
        rows = []
        for num in sorted(self.seg_paths):
            label = {"segment": num}
            ident_path = self.segments_dir / f"seg_{num:04d}.json"
            if ident_path.exists():
                seg = json.loads(ident_path.read_text(encoding="utf-8"))
                label["period"] = seg.get("period")
                label["clock"] = seg.get("game_clock_elapsed_span")
                label["span_sec"] = seg.get("video_span_sec")
            rows.append(label)
        return rows

    def segment_data(self, num: int) -> dict | None:
        with self._lock:
            if num in self._cache:
                self._cache.move_to_end(num)
                return self._cache[num]
        path = self.seg_paths.get(num)
        if path is None:
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        if self.camera_dir is not None:
            clip_id = path.name.replace(".tracks.json", "")
            cam_path = self.camera_dir / f"{clip_id}.json"
            if cam_path.exists():
                override = json.loads(cam_path.read_text(encoding="utf-8"))
                by_fi = {int(f["frame_index"]): f for f in override.get("frames", [])}
                for frame in payload.get("frames", []):
                    src = by_fi.get(int(frame["frame_index"]))
                    if src is None:
                        continue
                    for key in ("camera", "passed_gate", "passed_gate_raw",
                                "camera_interpolated", "camera_smoothed",
                                "solve_mode", "num_features", "segment_id",
                                "camera_trust"):
                        if key in src:
                            frame[key] = src[key]
        self.video_path = self.video_path or payload.get("video_path")
        self.frame_size = tuple(int(v) for v in payload["frame_size"])
        clip_id = path.name.replace(".tracks.json", "")
        base_puck_payload = payload.get("puck_track")
        if base_puck_payload is None:
            # Full-game runs write the puck as a sibling artifact
            # (games/<game>/puck/<seg>.puck.json) instead of embedding it.
            puck_path = self.root / "puck" / f"{clip_id}.puck.json"
            if puck_path.exists():
                base_puck_payload = json.loads(puck_path.read_text(encoding="utf-8"))
        retracked_payload = None
        retrack_path = self.root / "puck_retracked" / f"{clip_id}.puck.json"
        if retrack_path.exists():
            retracked_payload = json.loads(retrack_path.read_text(encoding="utf-8"))
        puck_payload = merge_puck_track_payload(retracked_payload, base_puck_payload)

        prior_inferred = None
        ep_path = self.root / "entity_puck" / f"{clip_id}.json"
        if ep_path.exists():
            prior_inferred = entity_puck_to_inferred_sidecar(
                json.loads(ep_path.read_text(encoding="utf-8")),
                fps=float(payload.get("source_fps", 60.0)),
                puck_track_payload=puck_payload,
                min_prob=self.inferred_min_prob,
            )
        else:
            for folder in ("occupancy_inferred", "prior_inferred"):
                inf_path = self.root / folder / f"{clip_id}.json"
                if inf_path.exists():
                    prior_inferred = filter_inferred_for_silent_puck(
                        cut_inferred_sidecar(
                            json.loads(inf_path.read_text(encoding="utf-8")),
                            self.inferred_min_prob,
                        ),
                        puck_payload,
                    )
                    break

        data = _segment_data_from_payload(
            payload,
            num,
            puck_track_payload=puck_payload,
            prior_inferred_payload=prior_inferred,
        )
        _apply_extensions(self, data, payload, None)
        with self._lock:
            self._cache[num] = data
            while len(self._cache) > 4:
                self._cache.popitem(last=False)
        return data

    def video_path_for(self, num: int) -> str:
        from deephockeyvision.metrics.gamedata import pinned_recording_inputs
        pinned = pinned_recording_inputs(self.root, prefer_archive=True)
        if pinned:
            return str(pinned[0])
        data = self.segment_data(num)
        if data is None or not data.get("video_path"):
            raise FileNotFoundError(f"segment {num} has no video_path")
        return str(data["video_path"])


class _FrameReader:
    """Seek-or-grab reader over the game broadcast, serving 720p JPEGs."""

    CACHE_FRAMES = 1200  # ~70 MB of 720p JPEGs (~40 s of broadcast)
    PREFETCH_AHEAD = 240  # keep decoding this far past the newest request
    WAIT_SEC = 8.0  # handler wait for a cache fill (a cold HLS seek is slow)

    def __init__(self, size: tuple[int, int]) -> None:
        self.size = size
        self._cap: cv2.VideoCapture | None = None
        self._path: str | None = None
        self._pos: int | None = None
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._dead: set[int] = set()  # indices that failed to decode (EOF etc.)
        self._want: tuple[str, int] | None = None
        self._fill_path: str | None = None  # active read-ahead: don't abort a fill
        self._cursor: int | None = None  # that is about to reach the request anyway
        self._fill_end: int = -1
        self._cv = threading.Condition()
        threading.Thread(target=self._decode_loop, daemon=True, name="frame-decoder").start()

    def jpeg(self, video_path: str, index: int) -> bytes | None:
        """Serve from cache, else ask the decoder thread and wait.

        All decoding happens on ONE background thread that always works on the
        most-recent request first and then reads AHEAD sequentially (random HLS
        seeks cost seconds; sequential grabs are cheap). A burst of play-time
        requests therefore collapses to 'decode the newest, prefetch forward' —
        superseded requests are never decoded."""
        with self._cv:
            deadline = time.monotonic() + self.WAIT_SEC
            while True:
                if index in self._cache:
                    self._cache.move_to_end(index)
                    return self._cache[index]
                if index in self._dead:
                    return None
                # Ask the decoder only if the active read-ahead won't get there
                # by itself — aborting a fill that is 1-2 frames away and
                # re-seeking is what made playback stutter.
                fill_covers = (
                    self._fill_path == video_path
                    and self._cursor is not None
                    and self._cursor <= index <= self._fill_end
                )
                if not fill_covers:
                    self._want = (video_path, index)
                    self._cv.notify_all()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cv.wait(min(remaining, 0.25))

    def _decode_loop(self) -> None:
        while True:
            with self._cv:
                while self._want is None:
                    self._cv.wait()
                path, index = self._want
                self._want = None
            self._fill(path, index)

    def _fill(self, path: str, index: int) -> None:
        """Decode ``index`` then read ahead, aborting when a newer request lands."""
        target = index
        with self._cv:
            self._fill_path, self._cursor, self._fill_end = path, index, index + self.PREFETCH_AHEAD
        try:
            while target <= index + self.PREFETCH_AHEAD:
                with self._cv:
                    self._cursor = target
                    if self._want is not None:
                        return  # newest request wins; it resumes the read-ahead
                    if target in self._cache:
                        target += 1
                        continue
                data = self._decode(path, target)
                with self._cv:
                    if data is None:
                        self._dead.add(target)
                        self._cv.notify_all()
                        return
                    self._cache[target] = data
                    while len(self._cache) > self.CACHE_FRAMES:
                        self._cache.popitem(last=False)
                    self._cv.notify_all()
                target += 1
        finally:
            with self._cv:
                self._cursor = None
                self._cv.notify_all()

    def _decode(self, path: str, index: int) -> bytes | None:
        # decoder-thread only: no lock needed around the capture
        if self._cap is None or self._path != path:
            if self._cap is not None:
                self._cap.release()
            self._cap = cv2.VideoCapture(path)
            self._path = path
            self._pos = None
            self._dead.clear()
        if self._pos is not None and 0 <= index - self._pos <= 240:
            while self._pos < index:
                if not self._cap.grab():
                    self._pos = None
                    return None
                self._pos += 1
        else:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            self._pos = index
        ok, frame = self._cap.read()
        if not ok:
            self._pos = None
            return None
        self._pos = index + 1
        if frame.shape[1] != self.size[0]:
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_LINEAR)  # AREA is 3x slower
        ok, enc = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return enc.tobytes() if ok else None


def _proxy_spec(data: dict, fast_seek: bool = False) -> dict:
    """Return the exact sampled-frame timeline used by a browser video proxy."""
    frame_indices = data["frame_indices"]
    if not frame_indices:
        raise ValueError("segment has no frames")
    fps = float(data["fps"])
    stride = int(data["stride"])
    first = int(frame_indices[0])
    last = int(frame_indices[-1])
    spec = {
        "first_frame": first,
        "last_frame": last,
        "source_fps": fps,
        "stride": stride,
        "output_fps": fps / stride,
        "output_frames": ((last - first) // stride) + 1,
        "source_start_sec": first / fps,
        # Frames are chosen by DECODER FRAME NUMBER, never by timestamp.
        #
        # The previous build seeked with `-ss (first+1)/fps` and resampled with
        # the `fps` filter. Measured against the source on 5 clips x 6 positions
        # each, every proxy frame came out THREE source frames late and dead
        # constant (proxy k held source frame first+k*stride+3, mean-abs-diff
        # 1.4 vs 12.0 at the frame it claimed). The whole overlay therefore sat
        # ~50 ms behind the picture and every layer read as "lagging the puck" —
        # the tracker, the raw peaks and the on-demand classifier alike.
        #
        # Timestamp seeking cannot be made reliable here (it depends on ffmpeg
        # version, demuxer and GOP structure), so do not re-tune the constant:
        # `select` on `n` is exact by construction. Cost is decoding from frame
        # 0, which is nothing on short clips.
        "select_expr": (f"between(n\\,{first}\\,{last})"
                        f"*not(mod(n-{first}\\,{stride}))"),
        "seek_mode": "exact_from_zero",
    }
    if fast_seek:
        # FAST MODE (--fast-seek): keyframe-seek the INPUT to the segment
        # start, then stride-select relative to the first delivered frame.
        # Decode cost falls from the whole file-prefix (hours on a full-game
        # recording) to one GOP — but the timestamp->frame-number mapping is
        # exactly the thing measured unreliable above, so overlay alignment
        # is APPROXIMATE (typically within ~3 source frames / 50 ms). Use for
        # eyeballing events on full games; never for frame-grade puck QA.
        spec["seek_mode"] = "fast_keyframe"
        spec["input_seek_sec"] = first / fps
        spec["select_expr"] = (f"lt(n\\,{last - first + 1})"
                               f"*not(mod(n\\,{stride}))")
    return spec


class _VideoProxyCache:
    """Build frame-exact, browser-decodable MP4s once per viewed segment.

    The game recording is 60 fps while the product payload is sampled every
    two frames. The proxy emits those exact sampled frames at 30 fps. Native
    browser playback is therefore smooth and every presented video frame has
    a one-to-one box/rink frame, with no independent clocks or JPEG queue.
    """

    def __init__(self, gt: GameTracks, fast_seek: bool = False) -> None:
        self.gt = gt
        self.fast_seek = fast_seek
        self.cache_dir = gt.root / "viewer_video_cache"
        self._lock = threading.Lock()

    def ensure(self, segment: int) -> tuple[Path, dict]:
        data = self.gt.segment_data(segment)
        if data is None:
            raise FileNotFoundError(f"no segment {segment}")
        source = Path(self.gt.video_path_for(segment))
        if not source.exists():
            raise FileNotFoundError(source)
        spec = _proxy_spec(data, fast_seek=self.fast_seek)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        stem = (f"seg_{segment:04d}_f{spec['first_frame']}-{spec['last_frame']}"
                + ("_fast" if self.fast_seek else ""))
        video = self.cache_dir / f"{stem}.mp4"
        sidecar = self.cache_dir / f"{stem}.json"
        source_stat = source.stat()
        signature = {
            "source": str(source.resolve()),
            "source_size": source_stat.st_size,
            "source_mtime_ns": source_stat.st_mtime_ns,
            "segment": segment,
            **spec,
        }
        with self._lock:
            if video.exists() and sidecar.exists():
                try:
                    meta = json.loads(sidecar.read_text(encoding="utf-8"))
                    if all(meta.get(k) == v for k, v in signature.items()):
                        return video, meta
                except (OSError, ValueError):
                    pass
            return video, self._build(source, video, sidecar, data["frame_size"], signature)

    @staticmethod
    def _build(source: Path, video: Path, sidecar: Path, frame_size: list[int], signature: dict) -> dict:
        width, height = (int(frame_size[0]), int(frame_size[1]))
        output_fps = float(signature["output_fps"])
        tmp = video.with_name(video.stem + ".tmp.mp4")
        tmp.unlink(missing_ok=True)
        seek = (["-ss", f"{float(signature['input_seek_sec']):.6f}"]
                if signature.get("input_seek_sec") is not None else [])
        common = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            *seek, "-i", str(source), "-map", "0:v:0", "-an",
            # passthrough: setpts already lays the frames on the output grid,
            # so the muxer must not resample (which would reintroduce a shift)
            "-fps_mode", "passthrough",
            "-vf", (f"select='{signature['select_expr']}',"
                    f"scale={width}:{height}:flags=fast_bilinear,"
                    f"setpts=N/({output_fps:.12g}*TB)"),
            "-frames:v", str(int(signature["output_frames"])),
            "-pix_fmt", "yuv420p", "-g", str(max(1, round(output_fps * 2))),
        ]
        encoders = [
            ("h264_nvenc", ["-c:v", "h264_nvenc", "-preset", "p1", "-tune", "ll", "-rc", "vbr", "-cq", "25", "-b:v", "0"]),
            ("libx264", ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "24"]),
        ]
        errors = []
        encoder = None
        for name, args in encoders:
            proc = subprocess.run(
                [*common, *args, "-movflags", "+faststart", str(tmp)],
                capture_output=True,
                text=True,
                timeout=900,
            )
            if proc.returncode == 0 and tmp.exists() and tmp.stat().st_size:
                encoder = name
                break
            errors.append(f"{name}: {proc.stderr.strip()[-800:]}")
            tmp.unlink(missing_ok=True)
        if encoder is None:
            raise RuntimeError("could not build browser video proxy\n" + "\n".join(errors))
        os.replace(tmp, video)
        meta = {
            **signature,
            "encoder": encoder,
            "media_start_sec": 0.0,
            "duration_sec": int(signature["output_frames"]) / output_fps,
            "src": f"/video?seg={int(signature['segment'])}",
        }
        sidecar_tmp = sidecar.with_suffix(".tmp.json")
        sidecar_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(sidecar_tmp, sidecar)
        return meta


_SEGMENTATION_WORKER_MODELS: dict[str, object] = {}
_SEGMENTATION_WORKER_CAPS: dict[str, cv2.VideoCapture] = {}


def _read_segmentation_cache(job: dict) -> tuple[Path, dict] | None:
    """Return an exact cached result when both artifact and signature match."""
    png = Path(job["png"])
    meta_path = Path(job["meta_path"])
    if not (png.exists() and meta_path.exists()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not all(meta.get(key) == value for key, value in job["signature"].items()):
        return None
    return png, meta


def _segmentation_worker(job: dict) -> tuple[str, dict]:
    """Spawn-safe HRNet frame inference with per-process model/video reuse."""
    cached = _read_segmentation_cache(job)
    if cached is not None:
        return str(cached[0]), cached[1]

    from deephockeyvision.rink.feature_seg import infer
    from deephockeyvision.visualization.seg_overlay import render_seg_overlay

    try:
        cv2.setNumThreads(1)
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:  # noqa: BLE001
        pass

    video_path = str(job["video_path"])
    cap = _SEGMENTATION_WORKER_CAPS.get(video_path)
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(video_path)
        _SEGMENTATION_WORKER_CAPS[video_path] = cap
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(job["frame_index"]))
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"could not decode source frame {job['frame_index']}")

    width, height = (int(job["frame_size"][0]), int(job["frame_size"][1]))
    if frame.shape[1] != width or frame.shape[0] != height:
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    model_key = str(job["model_key"])
    model = _SEGMENTATION_WORKER_MODELS.get(model_key)
    if model is None:
        model = infer.load(Path(job["checkpoint"]), device=default_device())
        _SEGMENTATION_WORKER_MODELS[model_key] = model

    started = time.perf_counter()
    result = infer.predict_frame(model, frame, device=default_device())
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
    encoded = render_seg_overlay(result["masks"], (height, width)).split(",", 1)[1]
    png_bytes = base64.b64decode(encoded)
    features = [
        {
            "name": name,
            "pixels": int(mask.sum()),
            "coverage": round(float(mask.mean()), 6),
        }
        for name, mask in result["masks"].items()
    ]
    meta = {
        **job["signature"],
        "channels": len(features),
        "features": features,
        "pose": [round(float(value), 2) for value in result["pose"]],
        "inference_ms": elapsed_ms,
        "overlay_url": (
            f"/hrnet-image?seg={job['segment']}&i={job['frame_index']}&variant={job['variant']}"
        ),
    }
    png = Path(job["png"])
    meta_path = Path(job["meta_path"])
    png.parent.mkdir(parents=True, exist_ok=True)
    unique = f".{os.getpid()}.{threading.get_ident()}.tmp"
    png_tmp = png.with_name(png.name + unique)
    meta_tmp = meta_path.with_name(meta_path.name + unique)
    png_tmp.write_bytes(png_bytes)
    meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(png_tmp, png)
    os.replace(meta_tmp, meta_path)
    return str(png), meta


class _HrnetFrameCache:
    """Lazy, checkpoint-keyed HRNet segmentation for one requested frame."""

    def __init__(self, gt: GameTracks, v2_checkpoint: str | Path) -> None:
        self.gt = gt
        self.v2_checkpoint = Path(v2_checkpoint)
        self.cache_dir = gt.root / "viewer_model_cache" / "hrnet"
        self._lock = threading.Lock()

    def variants(self, segment: int) -> dict[str, Path]:
        data = self.gt.segment_data(segment)
        if data is None:
            raise FileNotFoundError(f"no segment {segment}")
        solve = data.get("models", {}).get("hrnet_solve")
        if not solve:
            raise FileNotFoundError("segment payload does not identify its HRNet checkpoint")
        solve_path = Path(solve)
        if not solve_path.exists():
            # Cross-machine outputs carry the worker's path; resolve via the
            # model registry or fall back to the local production checkpoint.
            from deephockeyvision import model_registry

            rel = model_registry.relative_name(str(solve))
            if rel is not None:
                reg_path = model_registry.path(rel)
                if reg_path.exists():
                    solve_path = reg_path
            if not solve_path.exists() and self.v2_checkpoint.exists():
                solve_path = self.v2_checkpoint
        return {"solve": solve_path, "v2": self.v2_checkpoint}

    def job(self, segment: int, frame_index: int, variant: str) -> dict:
        data = self.gt.segment_data(segment)
        if data is None:
            raise FileNotFoundError(f"no segment {segment}")
        if frame_index not in data["frame_indices"]:
            raise ValueError(f"frame {frame_index} is not in segment {segment}")
        checkpoint = self.variants(segment).get(variant)
        if checkpoint is None:
            raise ValueError(f"unknown HRNet variant {variant!r}")
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        stat = checkpoint.stat()
        model_key = hashlib.sha1(f"{checkpoint.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()[:12]
        out_dir = self.cache_dir / f"{variant}_{checkpoint.parent.name}_{model_key}" / f"seg_{segment:04d}"
        png = out_dir / f"frame_{frame_index:08d}.png"
        meta_path = out_dir / f"frame_{frame_index:08d}.json"
        signature = {
            "segment": segment,
            "frame_index": frame_index,
            "variant": variant,
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_size": stat.st_size,
            "checkpoint_mtime_ns": stat.st_mtime_ns,
        }
        return {
            "segment": segment,
            "frame_index": frame_index,
            "variant": variant,
            "checkpoint": str(checkpoint.resolve()),
            "model_key": model_key,
            "video_path": self.gt.video_path_for(segment),
            "frame_size": data["frame_size"],
            "png": str(png),
            "meta_path": str(meta_path),
            "signature": signature,
        }

    def cached(self, segment: int, frame_index: int, variant: str) -> tuple[Path, dict] | None:
        return _read_segmentation_cache(self.job(segment, frame_index, variant))

    def ensure(self, segment: int, frame_index: int, variant: str) -> tuple[Path, dict]:
        job = self.job(segment, frame_index, variant)
        with self._lock:
            cached = _read_segmentation_cache(job)
            if cached is not None:
                return cached
            png, meta = _segmentation_worker(job)
            return Path(png), meta

    def prune(self, cache_cap: int) -> None:
        """Bound the temporary disk cache by complete PNG/metadata pairs."""
        metadata = sorted(
            self.cache_dir.rglob("frame_*.json") if self.cache_dir.exists() else [],
            key=lambda path: path.stat().st_mtime_ns,
            reverse=True,
        )
        for meta_path in metadata[max(1, int(cache_cap)):]:
            png = meta_path.with_suffix(".png")
            meta_path.unlink(missing_ok=True)
            png.unlink(missing_ok=True)


def _next_segmentation_frame(
    frame_indices: list[int],
    playhead: int,
    cached: set[int],
    inflight: set[int],
) -> int | None:
    """Nearest uncached frame, preferring forward playback from the playhead."""
    if not frame_indices:
        return None
    position = bisect_left(frame_indices, int(playhead))
    for frame_index in frame_indices[position:]:
        if frame_index not in cached and frame_index not in inflight:
            return frame_index
    for frame_index in reversed(frame_indices[:position]):
        if frame_index not in cached and frame_index not in inflight:
            return frame_index
    return None


class _SegmentationPrefetcher:
    """Opt-in, playhead-steered multi-process HRNet cache for the canonical UI."""

    def __init__(
        self,
        gt: GameTracks,
        hrnet: _HrnetFrameCache,
        *,
        workers: int = 2,
        cache_cap: int = 2000,
    ) -> None:
        import multiprocessing as mp

        self.gt = gt
        self.hrnet = hrnet
        self.workers = max(1, int(workers))
        self.cache_cap = max(self.workers * 8, int(cache_cap))
        self._executor = ProcessPoolExecutor(
            max_workers=self.workers,
            mp_context=mp.get_context("spawn"),
        )
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._running = True
        self._enabled = False
        self._active: tuple[int, str] | None = None
        self._playhead = 0
        self._frames: dict[tuple[int, str], list[int]] = {}
        self._cached: dict[tuple[int, str], set[int]] = {}
        self._seeded: set[tuple[int, str]] = set()
        self._inflight: dict[tuple[int, str, int], Future] = {}
        self._priority: deque[tuple[int, str, int]] = deque()
        self._errors: dict[tuple[int, str, int], str] = {}
        self._started_at = time.monotonic()
        self._completed_session = 0
        self._dispatcher = threading.Thread(target=self._dispatch, daemon=True)
        self._dispatcher.start()

    def _frame_indices(self, segment: int, variant: str) -> list[int]:
        key = (segment, variant)
        frames = self._frames.get(key)
        if frames is not None:
            return frames
        data = self.gt.segment_data(segment)
        if data is None:
            raise FileNotFoundError(f"no segment {segment}")
        frames = [int(value) for value in data["frame_indices"]]
        self._frames[key] = frames
        return frames

    def _seed(self, segment: int, variant: str) -> None:
        key = (segment, variant)
        with self._lock:
            if key in self._seeded:
                return
        cached = {
            frame_index
            for frame_index in self._frame_indices(segment, variant)
            if self.hrnet.cached(segment, frame_index, variant) is not None
        }
        with self._cond:
            self._cached[key] = cached
            self._seeded.add(key)
            self._cond.notify_all()

    def control(self, enabled: bool, segment: int, variant: str, playhead: int) -> dict:
        self._seed(segment, variant)
        with self._cond:
            key = (segment, variant)
            if not enabled:
                # Ignore a late disable from the segment the browser just left;
                # it must not stop a newer segment that has already been armed.
                if self._active == key:
                    self._enabled = False
                    self._playhead = int(playhead)
                self._cond.notify_all()
                return self.status(segment, variant)
            changed = self._active != key or (enabled and not self._enabled)
            self._active = key
            self._enabled = True
            self._playhead = int(playhead)
            if changed:
                self._started_at = time.monotonic()
                self._completed_session = 0
                if enabled:
                    # A checkbox off/on cycle is an explicit retry.  Do not let
                    # one transient decode or CUDA failure permanently poison a
                    # frame for the lifetime of the viewer process.
                    self._errors = {
                        error_key: message
                        for error_key, message in self._errors.items()
                        if error_key[:2] != key
                    }
            self._cond.notify_all()
        return self.status(segment, variant)

    def set_playhead(self, segment: int, variant: str, playhead: int) -> None:
        with self._cond:
            if self._active == (segment, variant):
                self._playhead = int(playhead)
                self._cond.notify_all()

    def get(
        self,
        segment: int,
        frame_index: int,
        variant: str,
        timeout: float = 120.0,
    ) -> tuple[Path, dict]:
        cached = self.hrnet.cached(segment, frame_index, variant)
        if cached is not None:
            with self._lock:
                self._cached.setdefault((segment, variant), set()).add(frame_index)
            return cached
        key = (segment, variant, int(frame_index))
        with self._cond:
            if key in self._errors:
                raise RuntimeError(self._errors[key])
            if key not in self._inflight and key not in self._priority:
                self._priority.append(key)
            self._cond.notify_all()
            deadline = time.monotonic() + timeout
            while True:
                cached = self.hrnet.cached(segment, frame_index, variant)
                if cached is not None:
                    self._cached.setdefault((segment, variant), set()).add(frame_index)
                    return cached
                if key in self._errors:
                    raise RuntimeError(self._errors[key])
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"segmentation frame {frame_index} not ready within {timeout:.0f}s")
                self._cond.wait(min(remaining, 0.5))

    def cached(self, segment: int, frame_index: int, variant: str) -> tuple[Path, dict] | None:
        result = self.hrnet.cached(segment, frame_index, variant)
        if result is not None:
            with self._lock:
                self._cached.setdefault((segment, variant), set()).add(frame_index)
        return result

    def status(self, segment: int, variant: str, buckets: int = 160) -> dict:
        self._seed(segment, variant)
        key = (segment, variant)
        with self._lock:
            frames = self._frame_indices(segment, variant)
            cached = self._cached.setdefault(key, set())
            inflight_frames = {
                frame_index
                for seg, var, frame_index in self._inflight
                if (seg, var) == key
            }
            bucket_count = max(1, min(int(buckets), len(frames)))
            coverage = []
            for bucket in range(bucket_count):
                lo = len(frames) * bucket // bucket_count
                hi = len(frames) * (bucket + 1) // bucket_count
                values = frames[lo:hi]
                coverage.append(
                    round(sum(value in cached for value in values) / max(len(values), 1), 3)
                )
            elapsed = max(time.monotonic() - self._started_at, 1e-6)
            rate = self._completed_session / elapsed
            remaining = max(0, len(frames) - len(cached))
            eta = remaining / rate if self._enabled and rate > 0 else None
            return {
                "enabled": self._enabled and self._active == key,
                "segment": segment,
                "variant": variant,
                "playhead": self._playhead if self._active == key else None,
                "cached": len(cached),
                "frame_count": len(frames),
                "inflight": len(inflight_frames),
                "workers": self.workers,
                "rate_fps": round(rate, 2),
                "eta_sec": None if eta is None else round(eta, 1),
                "errors": sum(1 for seg, var, _fi in self._errors if (seg, var) == key),
                "coverage": coverage,
            }

    def close(self) -> None:
        with self._cond:
            self._running = False
            self._enabled = False
            self._cond.notify_all()
        self._dispatcher.join(timeout=2.0)
        self._executor.shutdown(wait=True, cancel_futures=True)

    def _complete(self, key: tuple[int, str, int], future: Future) -> None:
        error = None
        try:
            future.result()
        except Exception as exc:  # noqa: BLE001 - surface one-frame failures in status/API
            error = repr(exc)
        with self._cond:
            self._inflight.pop(key, None)
            segment, variant, frame_index = key
            if error is None:
                self._cached.setdefault((segment, variant), set()).add(frame_index)
                if self._active == (segment, variant):
                    self._completed_session += 1
            else:
                self._errors[key] = error
            self._cond.notify_all()
        if error is None and self._completed_session % 32 == 0:
            self.hrnet.prune(self.cache_cap)
            with self._cond:
                for cache_key in list(self._seeded):
                    if cache_key != self._active:
                        self._seeded.discard(cache_key)
                        self._cached.pop(cache_key, None)

    def _next_key_locked(self) -> tuple[int, str, int] | None:
        while self._priority:
            key = self._priority.popleft()
            segment, variant, frame_index = key
            if (
                key not in self._errors
                and key not in self._inflight
                and frame_index not in self._cached.setdefault((segment, variant), set())
            ):
                return key
        if not self._enabled or self._active is None:
            return None
        segment, variant = self._active
        frames = self._frame_indices(segment, variant)
        inflight = {
            frame_index
            for seg, var, frame_index in self._inflight
            if (seg, var) == self._active
        }
        inflight.update(
            frame_index
            for seg, var, frame_index in self._errors
            if (seg, var) == self._active
        )
        frame_index = _next_segmentation_frame(
            frames,
            self._playhead,
            self._cached.setdefault(self._active, set()),
            inflight,
        )
        return None if frame_index is None else (segment, variant, frame_index)

    def _dispatch(self) -> None:
        max_inflight = self.workers * 2
        while True:
            with self._cond:
                if not self._running:
                    return
                if len(self._inflight) >= max_inflight:
                    self._cond.wait(0.1)
                    continue
                key = self._next_key_locked()
                if key is None:
                    self._cond.wait(0.2)
                    continue
                segment, variant, frame_index = key
                try:
                    job = self.hrnet.job(segment, frame_index, variant)
                    future = self._executor.submit(_segmentation_worker, job)
                except Exception as exc:  # noqa: BLE001
                    self._errors[key] = repr(exc)
                    self._cond.notify_all()
                    continue
                self._inflight[key] = future
                future.add_done_callback(lambda done, completed_key=key: self._complete(completed_key, done))


class _CropModelRunner:
    """Lazy loader and runner for the one-shot crop identity net."""

    def __init__(self, base_directory: Path) -> None:
        self.base_directory = base_directory
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        with self._lock:
            if self._model is not None:
                return self._model
            import torch
            from deephockeyvision.identity.model import infer
            checkpoint_path = i_config.production_checkpoint(self.base_directory)
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Crop model checkpoint not found at {checkpoint_path}")
            device = default_device()
            self._model = infer.load(checkpoint_path, device=device)
            self.device = device
            return self._model

    def run_frame(self, segment_data: dict, frame_index: int, video_path: str) -> list[dict]:
        model = self._get_model()
        boxes = segment_data["by_frame"].get(str(frame_index)) or []
        if not boxes:
            return []

        cap = cv2.VideoCapture(video_path)
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
        finally:
            cap.release()

        if not ok:
            raise RuntimeError(f"Could not decode source frame {frame_index}")

        width, height = segment_data["frame_size"]
        if frame.shape[1] != width or frame.shape[0] != height:
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

        crops = []
        h, w = frame.shape[:2]
        for b in boxes:
            x1, y1, x2, y2 = b["b"]
            left, top = max(0, int(x1)), max(0, int(y1))
            right, bottom = min(w, int(x2)), min(h, int(y2))
            if right > left and bottom > top:
                crop = frame[top:bottom, left:right]
            else:
                crop = np.zeros((8, 8, 3), dtype=np.uint8)
            crops.append(crop)

        from deephockeyvision.identity.model import infer
        outputs = infer.predict(model, crops, device=self.device)

        import numpy as np
        results = []
        for i in range(len(boxes)):
            number_probs = outputs["number_probs"][i]
            top = np.argsort(number_probs)[::-1][:3]
            team_probs = outputs["team_probs"][i]

            pred_team_idx = int(np.argmax(team_probs))
            team_names = ["home", "away", "ref", "other", "camera"]
            if pred_team_idx < len(team_names):
                pred_team = team_names[pred_team_idx]
            else:
                pred_team = f"class_{pred_team_idx}"

            results.append({
                "number": int(top[0]),
                "conf": round(float(number_probs[top[0]]), 3),
                "top3": [[int(k), round(float(number_probs[k]), 3)] for k in top],
                "team": pred_team,
                "team_conf": round(float(team_probs[pred_team_idx]), 3),
            })
        return results


class _PuckModelRunner:
    """Lazy production PuckNet runner for a one-frame, all-peaks inspection."""

    def __init__(self, checkpoint: str | Path) -> None:
        self.checkpoint = Path(checkpoint)
        self._model = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    def _get_model(self):
        with self._load_lock:
            if self._model is not None:
                return self._model
            import torch
            from deephockeyvision.puck.infer import PuckInferencer

            if not self.checkpoint.exists():
                raise FileNotFoundError(f"Puck checkpoint not found at {self.checkpoint}")
            device = default_device()
            self._model = PuckInferencer.load(self.checkpoint, device=device)
            self.device = device
            return self._model

    def run_frame(
        self,
        segment_data: dict,
        frame_index: int,
        video_path: str,
        *,
        k: int = 20,
    ) -> dict:
        inferencer = self._get_model()
        cap = cv2.VideoCapture(video_path)
        frame_count = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        half = inferencer.n_frames // 2
        frames = []
        try:
            for offset in range(-half, half + 1):
                source_index = min(max(int(frame_index) + offset, 0), frame_count - 1)
                cap.set(cv2.CAP_PROP_POS_FRAMES, source_index)
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"Could not decode source frame {source_index}")
                frames.append(frame)
        finally:
            cap.release()

        width, height = (int(value) for value in segment_data["frame_size"])
        frames = [
            frame
            if (frame.shape[1], frame.shape[0]) == (width, height)
            else cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            for frame in frames
        ]
        with self._inference_lock:
            peaks = inferencer.infer([frames], k=k, min_separation=4, batch_size=1)[0]

        camera = (segment_data.get("camera_by_frame") or {}).get(str(frame_index))
        h_image_to_rink = None
        if camera and camera.get("h"):
            h_image_to_rink = np.linalg.inv(np.asarray(camera["h"], dtype=float).reshape(3, 3))
        rink = segment_data.get("rink") or {}
        results = []
        for rank, peak in enumerate(peaks, 1):
            row = {
                "rank": rank,
                "u": round(float(peak["u"]), 2),
                "v": round(float(peak["v"]), 2),
                "score": round(float(peak["score"]), 5),
                "x": None,
                "y": None,
                "on_ice": None,
            }
            if h_image_to_rink is not None:
                xy = apply_homography_points(
                    h_image_to_rink,
                    np.asarray([[row["u"], row["v"]]], dtype=float),
                )[0]
                row["x"], row["y"] = round(float(xy[0]), 1), round(float(xy[1]), 1)
                row["on_ice"] = (
                    0 <= row["x"] <= float(rink.get("length", 2400))
                    and 0 <= row["y"] <= float(rink.get("width", 1020))
                )
            results.append(row)
        return {
            "frame_index": int(frame_index),
            "checkpoint": str(self.checkpoint),
            "checkpoint_sha256": inferencer.checkpoint_sha256(),
            "k": int(k),
            "peaks": results,
            "rink_candidates": [
                {
                    "rank": row["rank"],
                    "u": row["u"],
                    "v": row["v"],
                    "x": row["x"],
                    "y": row["y"],
                    "score": row["score"],
                }
                for row in results
                if row["on_ice"]
            ],
        }


def _make_handler(
    gt: GameTracks,
    proxies: _VideoProxyCache,
    hrnet: _HrnetFrameCache,
    segmentation: _SegmentationPrefetcher,
    crop_runner: _CropModelRunner,
    puck_runner: _PuckModelRunner,
    *,
    base_prefix: str = "",
):
    page = _render_page(gt.game_id, base_prefix=base_prefix).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            parsed = urlparse(self.path)
            q = parse_qs(parsed.query)
            if parsed.path == "/":
                self._send(
                    HTTPStatus.OK,
                    "text/html",
                    page,
                )
            elif parsed.path == "/segments":
                self._send(HTTPStatus.OK, "application/json", json.dumps(gt.segment_index()).encode("utf-8"))
            elif parsed.path == "/bundle-overview":
                overview_fn = getattr(gt, "bundle_overview", None)
                if callable(overview_fn):
                    self._send(HTTPStatus.OK, "application/json", json.dumps(overview_fn()).encode("utf-8"))
                else:
                    self._send(HTTPStatus.NO_CONTENT, "application/json", b"")
            elif parsed.path == "/data":
                data = gt.segment_data(int(q.get("seg", ["-1"])[0]))
                if data is None:
                    self._send(HTTPStatus.NOT_FOUND, "text/plain", b"no segment")
                else:
                    self._send(HTTPStatus.OK, "application/json", json.dumps(data).encode("utf-8"))
            elif parsed.path == "/video-meta":
                try:
                    _, meta = proxies.ensure(int(q.get("seg", ["-1"])[0]))
                    meta = _prefix_meta_urls(meta, base_prefix)
                    self._send(HTTPStatus.OK, "application/json", json.dumps(meta).encode("utf-8"))
                except (FileNotFoundError, RuntimeError, TimeoutError, ValueError) as exc:
                    self._send(HTTPStatus.INTERNAL_SERVER_ERROR, "text/plain", str(exc).encode("utf-8"))
            elif parsed.path == "/video":
                try:
                    video, _ = proxies.ensure(int(q.get("seg", ["-1"])[0]))
                    self._serve_file(video)
                except (FileNotFoundError, RuntimeError, TimeoutError, ValueError) as exc:
                    self._send(HTTPStatus.INTERNAL_SERVER_ERROR, "text/plain", str(exc).encode("utf-8"))
            elif parsed.path == "/hrnet":
                try:
                    _, meta = segmentation.get(
                        int(q.get("seg", ["-1"])[0]),
                        int(q.get("i", ["-1"])[0]),
                        q.get("variant", [""])[0],
                    )
                    meta = _prefix_meta_urls(meta, base_prefix)
                    self._send(HTTPStatus.OK, "application/json", json.dumps(meta).encode("utf-8"))
                except (FileNotFoundError, RuntimeError, TimeoutError, ValueError) as exc:
                    self._send(HTTPStatus.INTERNAL_SERVER_ERROR, "text/plain", str(exc).encode("utf-8"))
            elif parsed.path == "/hrnet-image":
                try:
                    png, _ = segmentation.get(
                        int(q.get("seg", ["-1"])[0]),
                        int(q.get("i", ["-1"])[0]),
                        q.get("variant", [""])[0],
                    )
                    self._send(HTTPStatus.OK, "image/png", png.read_bytes())
                except (FileNotFoundError, RuntimeError, TimeoutError, ValueError) as exc:
                    self._send(HTTPStatus.INTERNAL_SERVER_ERROR, "text/plain", str(exc).encode("utf-8"))
            elif parsed.path == "/hrnet-cached":
                try:
                    result = segmentation.cached(
                        int(q.get("seg", ["-1"])[0]),
                        int(q.get("i", ["-1"])[0]),
                        q.get("variant", ["solve"])[0],
                    )
                    if result is None:
                        self._send(HTTPStatus.NO_CONTENT, "application/json", b"")
                    else:
                        meta = _prefix_meta_urls(result[1], base_prefix)
                        self._send(HTTPStatus.OK, "application/json", json.dumps(meta).encode("utf-8"))
                except (FileNotFoundError, RuntimeError, ValueError) as exc:
                    self._send(HTTPStatus.INTERNAL_SERVER_ERROR, "text/plain", str(exc).encode("utf-8"))
            elif parsed.path == "/hrnet-cached-image":
                try:
                    result = segmentation.cached(
                        int(q.get("seg", ["-1"])[0]),
                        int(q.get("i", ["-1"])[0]),
                        q.get("variant", ["solve"])[0],
                    )
                    if result is None:
                        self._send(HTTPStatus.NO_CONTENT, "image/png", b"")
                    else:
                        self._send(HTTPStatus.OK, "image/png", result[0].read_bytes())
                except (FileNotFoundError, RuntimeError, ValueError) as exc:
                    self._send(HTTPStatus.INTERNAL_SERVER_ERROR, "text/plain", str(exc).encode("utf-8"))
            elif parsed.path == "/segmentation-control":
                try:
                    status = segmentation.control(
                        q.get("enabled", ["0"])[0].lower() in {"1", "true", "yes", "on"},
                        int(q.get("seg", ["-1"])[0]),
                        q.get("variant", ["solve"])[0],
                        int(q.get("i", ["0"])[0]),
                    )
                    self._send(HTTPStatus.OK, "application/json", json.dumps(status).encode("utf-8"))
                except (FileNotFoundError, RuntimeError, ValueError) as exc:
                    self._send(HTTPStatus.INTERNAL_SERVER_ERROR, "text/plain", str(exc).encode("utf-8"))
            elif parsed.path == "/segmentation-playhead":
                segmentation.set_playhead(
                    int(q.get("seg", ["-1"])[0]),
                    q.get("variant", ["solve"])[0],
                    int(q.get("i", ["0"])[0]),
                )
                self._send(HTTPStatus.NO_CONTENT, "application/json", b"")
            elif parsed.path == "/segmentation-status":
                try:
                    status = segmentation.status(
                        int(q.get("seg", ["-1"])[0]),
                        q.get("variant", ["solve"])[0],
                    )
                    self._send(HTTPStatus.OK, "application/json", json.dumps(status).encode("utf-8"))
                except (FileNotFoundError, RuntimeError, ValueError) as exc:
                    self._send(HTTPStatus.INTERNAL_SERVER_ERROR, "text/plain", str(exc).encode("utf-8"))
            elif parsed.path == "/crop-model":
                try:
                    seg = int(q.get("seg", ["-1"])[0])
                    fi = int(q.get("i", ["-1"])[0])
                    seg_data = gt.segment_data(seg)
                    if seg_data is None:
                        raise ValueError(f"no segment {seg}")
                    results = crop_runner.run_frame(seg_data, fi, gt.video_path_for(seg))
                    self._send(HTTPStatus.OK, "application/json", json.dumps(results).encode("utf-8"))
                except Exception as exc:
                    self._send(HTTPStatus.INTERNAL_SERVER_ERROR, "text/plain", str(exc).encode("utf-8"))
            elif parsed.path == "/puck-model":
                try:
                    seg = int(q.get("seg", ["-1"])[0])
                    fi = int(q.get("i", ["-1"])[0])
                    seg_data = gt.segment_data(seg)
                    if seg_data is None:
                        raise ValueError(f"no segment {seg}")
                    result = puck_runner.run_frame(
                        seg_data,
                        fi,
                        gt.video_path_for(seg),
                    )
                    self._send(HTTPStatus.OK, "application/json", json.dumps(result).encode("utf-8"))
                except Exception as exc:
                    self._send(HTTPStatus.INTERNAL_SERVER_ERROR, "text/plain", str(exc).encode("utf-8"))
            else:
                self._send(HTTPStatus.NOT_FOUND, "text/plain", b"not found")

        def do_HEAD(self):
            parsed = urlparse(self.path)
            if parsed.path != "/video":
                self._send(HTTPStatus.NOT_FOUND, "text/plain", b"not found")
                return
            try:
                video, _ = proxies.ensure(int(parse_qs(parsed.query).get("seg", ["-1"])[0]))
                self._serve_file(video, head_only=True)
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                self._send(HTTPStatus.INTERNAL_SERVER_ERROR, "text/plain", str(exc).encode("utf-8"))

        def _serve_file(self, path: Path, *, head_only: bool = False) -> None:
            size = path.stat().st_size
            start, end = 0, size - 1
            status = HTTPStatus.OK
            range_header = self.headers.get("Range")
            if range_header and range_header.startswith("bytes="):
                raw = range_header[6:].split(",", 1)[0]
                left, right = raw.split("-", 1)
                if left:
                    start = int(left)
                    end = min(int(right), size - 1) if right else size - 1
                elif right:
                    start = max(0, size - int(right))
                if start > end or start >= size:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                status = HTTPStatus.PARTIAL_CONTENT
            self.send_response(status)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if head_only:
                return
            try:
                with path.open("rb") as fh:
                    fh.seek(start)
                    remaining = end - start + 1
                    while remaining:
                        chunk = fh.read(min(1024 * 1024, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def _send(self, status, ctype, body):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


_PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><title>HockeyVision Production Viewer</title>
<style>
 body{background:#0e1116;color:#d7dae0;font-family:system-ui,sans-serif;margin:0;padding:10px}
 #wrap{max-width:1680px;margin:0 auto}
 .views{display:flex;gap:12px;flex-wrap:wrap}
 .view{flex:1;min-width:520px}
 canvas{background:#12333f;border-radius:6px;width:100%;height:auto;display:block}
 .video-stack{position:relative;background:#000;border-radius:6px;overflow:hidden;aspect-ratio:16/9}
 #video,#seg_overlay,#bcanvas{position:absolute;inset:0;width:100%;height:100%;display:block}
 #video{object-fit:fill;background:#000}
 #seg_overlay{object-fit:fill;pointer-events:none;display:none;z-index:1}
 #bcanvas{background:transparent;pointer-events:auto;z-index:2;cursor:crosshair}
 #video_status{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;background:#000b;color:#d7dae0;font-size:14px}
 #video_status.ready{display:none}
 .row{display:flex;gap:12px;align-items:center;margin:8px 0;flex-wrap:wrap}
 button{background:#2b6cb0;color:#fff;border:0;padding:6px 14px;border-radius:6px;cursor:pointer;touch-action:manipulation}
 button.secondary{background:#314158} button:disabled{opacity:.45;cursor:wait}
 select{background:#1b2330;color:#d7dae0;border:1px solid #33405a;border-radius:6px;padding:5px}
 input[type=range]{flex:1;min-height:28px;touch-action:pan-x}
 h3{margin:4px 0;font-size:14px;font-weight:600}
 .legend span{margin-right:12px;font-size:12px}
 #stats{font-size:13px;color:#9fe8b2}
 #frame_stats{font:12px ui-monospace,monospace;color:#aeb9c9}
 #model_status{font-size:12px;color:#8fd3ff;min-width:180px}
 #puck_results{margin:7px 0 10px;padding:9px 11px;border:1px solid #28566b;border-radius:7px;background:#101b25;color:#d9f7ff;font:12px ui-monospace,monospace}
 #puck_results[hidden]{display:none}
 .puck-results-head{display:flex;justify-content:space-between;gap:12px;margin-bottom:7px;color:#8be9f7}
 .puck-results-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(235px,1fr));gap:4px 12px;max-height:158px;overflow:auto}
 .puck-result{display:grid;grid-template-columns:27px 68px 1fr;gap:7px;align-items:center;padding:3px 5px;border-radius:4px;background:#152735}
 .puck-result.below{opacity:.58}
 .puck-score{position:relative;height:17px;border-radius:3px;background:#07131c;overflow:hidden;text-align:center}
 .puck-score i{position:absolute;inset:0 auto 0 0;background:#17677a}
 .puck-score b{position:relative;color:#f1fcff;font-weight:600}
 .seg-cache{display:flex;align-items:center;gap:9px;color:#aeb9c9;font:11px ui-monospace,monospace}
 #seg_cache_bar{flex:1;min-width:180px;width:auto;height:12px;background:#1b2330;border:1px solid #33405a;border-radius:3px}
 #seg_cache_status{min-width:330px}
 #inspector{margin-top:10px;padding:10px 12px;border:1px solid #33405a;border-radius:7px;background:#151c27;font-size:12px;display:grid;grid-template-columns:repeat(5,minmax(150px,1fr));gap:12px}
 #inspector .card{border-left:2px solid #33405a;padding-left:9px;min-width:0}
 #inspector b{display:block;color:#8fd3ff;margin-bottom:4px} #inspector code{white-space:normal;color:#d7dae0}
 #feature_legend{font-size:11px;color:#b8c3d1;display:flex;gap:9px;flex-wrap:wrap}
 .prod-badge{font-size:12px;color:#9fe8b2;background:#173322;border:1px solid #285b3a;border-radius:999px;padding:4px 9px}
 .explain{margin:8px 0;padding:8px 10px;border:1px solid #33405a;border-radius:7px;background:#151c27;color:#b8c3d1;font-size:12px;line-height:1.45}
 .swatch{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:3px}
 .ref-dot{display:inline-block;width:10px;height:10px;border-radius:50%;vertical-align:middle;margin-right:3px;border:1px solid #cbd5e1;background:repeating-linear-gradient(90deg,#111 0 2px,#fff 2px 4px)}
 .bundle-only{display:none}
 body.bundle-mode .bundle-only{display:inline}
 label{font-size:12px}
 /* Bundle explorer mode (public schema 0.4/0.5 bundles; hidden in private/dev modes) */
 #bundle_header,#bundle_layers_row,#bundle_metrics_bar,#event_panel,#bundle_dev_toggle{display:none}
 body.bundle-mode #bundle_header{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;padding:10px 14px;margin-bottom:8px;border:1px solid #253447;border-radius:9px;background:linear-gradient(135deg,#131b26 0%,#0f1a24 100%)}
 body.bundle-mode #bundle_layers_row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:6px 0 8px;padding:7px 10px;border:1px solid #233042;border-radius:7px;background:#121923}
 body.bundle-mode #bundle_dev_toggle{display:inline-block}
 body.bundle-mode .prod-badge,
 body.bundle-mode .legacy-title{display:none}
 body.bundle-mode:not(.show-dev) #dev_tools_bar,
 body.bundle-mode:not(.show-dev) .seg-cache,
 body.bundle-mode:not(.show-dev) #feature_legend,
 body.bundle-mode:not(.show-dev) #frame_stats,
 body.bundle-mode:not(.show-dev) .explain,
 body.bundle-mode:not(.show-dev) .dev-only{display:none}
 body.bundle-mode.no-video .views{flex-direction:column}
 body.bundle-mode.no-video .broadcast-view{flex:0 0 auto;min-width:0}
 body.bundle-mode.no-video .broadcast-view>h3,
 body.bundle-mode.no-video #video_stack{display:none}
 body.bundle-mode #rcanvas{cursor:pointer}
 .bundle-matchup{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
 .bundle-title{font-size:16px;font-weight:700;letter-spacing:.2px;color:#f0f6fc}
 .team-pill{display:inline-flex;align-items:center;gap:5px;padding:3px 9px;border-radius:999px;font-size:12px;font-weight:700;letter-spacing:.4px}
 .team-pill.away{background:rgba(91,141,255,.16);color:#93b8ff;border:1px solid rgba(91,141,255,.45)}
 .team-pill.home{background:rgba(255,91,91,.16);color:#ff9b9b;border:1px solid rgba(255,91,91,.45)}
 .clock-pill{font:700 14px ui-monospace,monospace;padding:4px 10px;border-radius:6px;background:#0a121b;border:1px solid #2c4057;color:#f4f8fc;font-variant-numeric:tabular-nums}
 .owner-pill{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600;background:#182433;border:1px solid #2c4057;color:#d7e3f0}
 .owner-pill.home{border-color:rgba(255,91,91,.6);background:rgba(255,91,91,.14);color:#ffd0d0}
 .owner-pill.away{border-color:rgba(91,141,255,.6);background:rgba(91,141,255,.14);color:#cfe0ff}
 .meta-pill{font-size:11px;color:#93a4b8;background:#16202d;border:1px solid #27364a;border-radius:999px;padding:3px 8px}
 .warn-banner{width:100%;font-size:12px;color:#ffd88a;background:#2f2410;border:1px solid #6b4f1b;border-radius:6px;padding:5px 9px;margin-top:4px}
 #bundle_metrics_bar{margin:6px 0 8px;padding:10px 12px;border:1px solid #253447;border-radius:8px;background:#121924;gap:10px;grid-template-columns:repeat(auto-fit,minmax(210px,1fr))}
 body.bundle-mode.show-stats #bundle_metrics_bar{display:grid}
 .metric-card{border-left:2px solid #2f4a66;padding-left:9px;font-size:12px}
 .metric-card b{display:block;color:#8fd3ff;margin-bottom:4px;font-size:11px;text-transform:uppercase;letter-spacing:.5px}
 .metric-row{display:flex;justify-content:space-between;gap:8px;margin:2px 0;font-variant-numeric:tabular-nums}
 .rink-workspace{display:flex;gap:12px;align-items:flex-start;flex-wrap:wrap}
 .rink-stage{flex:1 1 680px;min-width:0}
 body.bundle-mode #event_panel{display:flex;flex-direction:column;width:350px;flex:0 0 350px;background:#121923;border:1px solid #253447;border-radius:8px;overflow:hidden;max-height:560px}
 body.bundle-mode.hide-events #event_panel{display:none}
 .event-head{padding:8px 10px;border-bottom:1px solid #223042;background:#151f2c}
 .event-head-top{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px}
 .event-chips{display:flex;gap:4px;flex-wrap:wrap;margin-bottom:6px}
 .ev-chip{background:#1b2636;color:#b8c7d9;border:1px solid #2d3e54;border-radius:999px;padding:3px 8px;font-size:11px;cursor:pointer}
 .ev-chip.active{background:#2b6cb0;color:#fff;border-color:#4c8fd6}
 .event-filter-row{display:flex;gap:6px;align-items:center}
 #event_search{flex:1;min-width:0;background:#0d141d;color:#e2e8f0;border:1px solid #2d3e54;border-radius:5px;padding:4px 8px;font-size:12px}
 #event_list{overflow:auto;flex:1;padding:4px}
 .ev-item{display:grid;grid-template-columns:56px 1fr;gap:6px;align-items:start;padding:6px 8px;border-radius:6px;cursor:pointer;border:1px solid transparent;margin-bottom:2px}
 .ev-item:hover{background:#192535}
 .ev-item.active{background:#1c314a;border-color:#4a89cf}
 .ev-time{font:600 11px ui-monospace,monospace;color:#8fa3b8;font-variant-numeric:tabular-nums;line-height:1.3}
 .ev-main{min-width:0}
 .ev-title{font-size:12px;color:#e7edf5;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
 .ev-sub{font-size:11px;color:#8ea2b8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin-top:1px}
 .ev-badge{display:inline-block;font-size:10px;font-weight:700;padding:1px 5px;border-radius:4px;margin-right:4px;vertical-align:middle}
 .ev-badge.goal{background:#5a420c;color:#ffd866}
 .ev-badge.shot{background:#3b264d;color:#d8b4fe}
 .ev-badge.pass{background:#15364a;color:#7dd3fc}
 .ev-badge.zone_entry{background:#143b2a;color:#6ee7b7}
 .ev-badge.zone_exit{background:#263245;color:#cbd5e1}
 .ev-badge.turnover{background:#4a2318;color:#fca5a5}
 .ev-empty{padding:18px 12px;text-align:center;color:#7e91a6;font-size:12px}
 .kbd-hint{font-size:11px;color:#7e91a6;margin-left:auto}
 @media (max-width: 1080px){
   body.bundle-mode #event_panel{width:100%;flex:1 1 100%;max-height:320px}
 }
 @media (max-width: 800px){
   body{padding:6px;padding-left:max(6px,env(safe-area-inset-left));padding-right:max(6px,env(safe-area-inset-right));padding-bottom:max(6px,env(safe-area-inset-bottom))}
   #wrap{width:100%;max-width:none}
   .views{display:block}
   .view{min-width:0;width:100%;margin-bottom:10px}
   .row{gap:8px;margin:6px 0}
   .row>h3{flex:1 0 100%;font-size:15px}
   #seg{max-width:100%;flex:1 1 180px}
   #scrub{flex:1 1 55%;min-width:140px}
   button{min-height:42px;padding:8px 12px}
   select{min-height:42px;font-size:16px}
   label{font-size:13px;line-height:1.35}
   input[type=checkbox]{width:20px;height:20px;vertical-align:middle}
   input[type=range]{min-height:36px}
   #stats{flex:1 0 100%}
   #frame_stats{overflow-wrap:anywhere;line-height:1.35}
   .seg-cache{align-items:flex-start;flex-wrap:wrap}
   #seg_cache_bar{flex-basis:100%;order:3}
   #seg_cache_status{min-width:0;flex:1}
   #inspector{grid-template-columns:1fr;gap:9px;padding:9px}
   #feature_legend{max-height:84px;overflow:auto}
   .video-stack{width:100%;touch-action:manipulation}
   #bcanvas{touch-action:manipulation}
   #rcanvas{width:100%;touch-action:manipulation}
   .legend{align-items:flex-start}
 }
</style></head><body><div id="wrap">
 <div id="bundle_header">
   <div class="bundle-matchup">
     <span class="bundle-title">DeepHockeyVision</span>
     <span id="bundle_matchup_pills"></span>
     <span id="bundle_clock" class="clock-pill">P- --:--</span>
     <span id="owner_pill" class="owner-pill">Possession: -</span>
   </div>
   <div class="bundle-matchup">
     <span id="bundle_meta_pill" class="meta-pill"></span>
     <button class="secondary" id="toggle_bundle_stats" type="button">Game stats</button>
     <button class="secondary" id="toggle_event_panel" type="button">Events</button>
     <button class="secondary" id="bundle_dev_toggle" type="button">Dev tools</button>
   </div>
   <div id="bundle_warn_banner" class="warn-banner" hidden></div>
 </div>
 <div id="bundle_metrics_bar"></div>
 <div class="row">
   <h3 class="legacy-title">HockeyVision · __GAME__</h3>
   <select id="seg"></select>
   <span class="prod-badge">production artifact — no UI identity filtering</span>
   <span id="stats"></span>
 </div>
 <div id="bundle_layers_row">
   <label><input type="checkbox" id="puck_owner_view" checked> owner halo</label>
   <label><input type="checkbox" id="events_overlay_view" checked> passes &amp; shots</label>
   <label><input type="checkbox" id="crossings_overlay_view" checked> entries / exits / turnovers</label>
   <label><input type="checkbox" id="puck_height_view" checked> 3D puck height</label>
   <label><input type="checkbox" id="names_view" checked> player names</label>
   <span class="kbd-hint">Space play · &larr;/&rarr; frame · [ / ] event · click player on rink</span>
 </div>
 <div class="row" id="dev_tools_bar">
   <label><input type="checkbox" id="tracks_view" checked> tracks + identity</label>
   <label><input type="checkbox" id="dets_view"> detector + team</label>
   <label><input type="checkbox" id="xy_view"> XY crop point</label>
   <label><input type="checkbox" id="camera_view" checked> camera fit</label>
__EXT_CONTROLS__   <label><input type="checkbox" id="puck_dets_view" checked> raw puck __PUCK_VERSION__ peaks</label>
   <label><input type="checkbox" id="puck_conf_filter" checked> puck overlay &ge; 0.10</label>
   <label><input type="checkbox" id="puck_view" checked> puck tracker</label>
   <label><input type="checkbox" id="prior_view" checked> inferred puck (silent frames)</label>
   <label><input type="checkbox" id="latent_view" checked> latent (consensus)</label>
   <label><input type="checkbox" id="seg_view"> rink segmentation</label>
   <button class="secondary" id="run_puck_model">Run puck classifier</button>
   <button class="secondary" id="hrnet_solve">Run solve HRNet</button>
   <button class="secondary" id="hrnet_v2">Run HRNet v2</button>
   <button class="secondary" id="run_crop_model">Run Crop Model</button>
   <button class="secondary" id="hrnet_clear">Clear segmentation</button>
   <label>seg opacity <input type="range" id="seg_opacity" min="10" max="100" value="70"></label>
   <span id="model_status">cached layers ready</span>
 </div>
 <div class="seg-cache"><span>segmentation cache</span><canvas id="seg_cache_bar" width="640" height="12"></canvas><span id="seg_cache_status">off</span></div>
 <div id="feature_legend"></div>
 <div id="frame_stats"></div>
 <div class="views">
   <div class="view broadcast-view"><h3>Broadcast</h3><div class="row"><button id="play">Play</button><select id="speed" title="Playback speed"><option value="0.1">0.1x</option><option value="0.25">0.25x</option><option value="0.5">0.5x</option><option value="1" selected>1x</option><option value="2">2x</option><option value="4">4x</option></select><button class="secondary" id="copy_location">Copy clip + frame</button><input type="range" id="scrub" min="0" value="0"><span id="tlabel" style="font-variant-numeric:tabular-nums"></span></div><div class="video-stack" id="video_stack"><video id="video" muted playsinline preload="auto"></video><canvas id="bcanvas"></canvas><div id="video_status">Preparing frame-exact video</div></div></div>
   <div class="view rink-view">
     <h3>Rink (top-down)</h3>
     <div class="rink-workspace">
       <div class="rink-stage"><canvas id="rcanvas" width="1200" height="510"></canvas></div>
       <aside id="event_panel">
         <div class="event-head">
           <div class="event-head-top"><b>Events</b><span id="event_count_label" style="font-size:11px;color:#8fa3b8"></span></div>
           <div class="event-chips" id="event_chips"></div>
           <div class="event-filter-row">
             <input id="event_search" type="search" placeholder="Search player, team, tag...">
             <label title="Show notable plays only (goals, shots, royal-road/slot/entry passes, turnovers)"><input type="checkbox" id="event_notable_only"> notable</label>
           </div>
         </div>
         <div id="event_list"><div class="ev-empty">Loading game events...</div></div>
       </aside>
     </div>
   </div>
 </div>
 <div id="puck_results" hidden><div class="puck-results-head"><b id="puck_results_title">Puck classifier results</b><span id="puck_results_note"></span></div><div class="puck-results-grid" id="puck_results_grid"></div></div>
 <div class="explain"><b>How to read this:</b> broadcast boxes are detector observations linked to production tracks; the rink pane draws one state per physical player track, including interpolated states with no box. Names and sweater numbers are identities already accepted by production. Cyan rings are the raw per-frame puck-model peaks (rank and score shown); orange is the trajectory selected and smoothed by the puck tracker, with hollow orange meaning a coast without a detection. Violet diamonds are the picker (<code>prior_inferred</code>): it runs between the puck model and the tracker's output and fires <b>only on frames the tracker left silent</b>, choosing among the K=50 candidates (solid), the occlusion-prior modes (half-filled) and the coast (hollow). These are a 72-inch report surface and never enter the 24-inch product table, so they sit in their own lane and never move the orange trajectory. Pink triangles are the latent consensus (<code>latent_inferred</code>): a temporal full-rink model family answering the same tracker-silent frames as the picker, in its own report lane — solid means the four families agree within 24&nbsp;in, half-filled within 72&nbsp;in, hollow means they disagree.__EXT_EXPLAIN__ Enabling rink segmentation starts a bounded, multi-worker HRNet cache around the playhead; the bar shows cached coverage, while the current frame is always prioritized.</div>
 <div id="inspector"><div class="card"><b>Player inspector</b>Click a player on the rink or a box on the broadcast to inspect.</div></div>
 <div class="row legend">
   <span><i style="color:#ff5b5b">●</i> home</span><span><i style="color:#5b8dff">●</i> away</span>
   <span><i class="ref-dot"></i> ref</span><span>hollow = interpolated</span>
   <span class="bundle-only"><i style="color:#f97316;font-weight:700">✕</i> turnover</span>
   <span class="dev-only">not-on-ice (classifier) greyed + hidden from rink</span>
__EXT_LEGEND__   <span class="dev-only"><i style="color:#22d3ee">o</i> raw puck-model peak</span>
   <span><i style="color:#c084fc">&#9670;</i> inferred puck (tracker-silent frame)</span>
   <span class="dev-only"><i style="color:#f472b6">&#9650;</i> latent consensus (tracker-silent frame)</span>
   <span><i style="color:#ff9c2e">●</i> production puck tracker</span>
   <label><input type="checkbox" id="trails" checked> trails</label>
   <label><input type="checkbox" id="puck_trail" checked> puck trail</label>
   <label><input type="checkbox" id="vel" checked> velocity</label>
   <label class="dev-only"><input type="checkbox" id="clfview"> <b>raw classifier</b> (box = nonplayer_clf verdict, not join)</label>
 </div>
</div>
<script>
const HV_EXT=[];  // viewer extensions register their hooks here (see viewer_extensions)
let D=null, V=null, byId={}, clfMap={}, puckByFi={}, priorByFi={}, latentByFi={}, segs=[], loadToken=0, actualFi=null, pendingSeekI=null, selectedBox=null, selectedTrackId=null, hrnetFrame=null, hrnetTimer=null, hrnetBusy=false, fitLines=[], cropPredictions=null, puckPredictions=null, identityPeers={};
let bundleOverview=null, activeEventId=null, pendingJumpFi=null, eventCat='all', filteredEvents=[];
let segStatusTimer=null, segCachedTimer=null, segSteerTimer=null, segOverlayToken=0;
let segPlaybackCache=new Map(), segPlaybackPending=new Set(), segPlaybackQueue=[], segPlaybackActive=0, segPlaybackGeneration=0;
const SEG_PLAYBACK_AHEAD=24, SEG_PLAYBACK_CACHE_CAP=36, SEG_PLAYBACK_LOADERS=4;
const bc=document.getElementById('bcanvas'), bx=bc.getContext('2d');
const rc=document.getElementById('rcanvas'), rx=rc.getContext('2d');
const video=document.getElementById('video'), videoStatus=document.getElementById('video_status');
const segOverlay=document.createElement('img');segOverlay.id='seg_overlay';segOverlay.alt='HRNet segmentation';video.after(segOverlay);
const scrub=document.getElementById('scrub'), segSel=document.getElementById('seg');
const FEATURECOL={far_boards_yellow_kickplate:'#f0d214',faceoff_dot:'#f07832',blue_line:'#1482e6',center_red_line:'#eb2828',faceoff_circle:'#aad250',goal_crease_fill:'#46aae6',center_circle:'#dcdc46',red_goal_line:'#ff8000',goal_post:'#8000ff'};
function teamColor(t){return t==='home'?'#ff5b5b':t==='away'?'#5b8dff':t==='ref'?'#f0c040':'#9aa4b2';}
function identOk(id){return !!id;}
function label(t){const id=t.identity; if(!id) return '#'+t.id; return (id.name||'?')+' '+(id.sweater!=null?('#'+id.sweater):'');}
// The join tolerates ~2 s of overlap between two tracks holding one identity
// (a hard any-overlap block left the LONG track of a handoff pair unnamed), so
// a fragmented player really can carry his name on two concurrent tracks. That
// is a fine TRACK-level statement but drawing both put "two Kirby Dachs" on the
// ice, so the name is rendered on one track per player per frame. The winner is
// ranked once per clip — a per-frame contest would flicker the label between
// dots — and the loser falls back to its plain track id, which keeps the
// fragmentation visible rather than hiding a dot.
function rankIdentityTracks(tracks){
  const groups=new Map();
  for(const t of tracks){const pid=t.identity&&t.identity.player_id;if(pid==null)continue;
    if(!groups.has(pid))groups.set(pid,[]);groups.get(pid).push(t);}
  identityPeers={};
  for(const [,rows] of groups){
    if(rows.length<2)continue;
    const strength=t=>{const id=t.identity||{};return (id.inherited?0:1e9)+(id.join_frames||0)*(id.assign_confidence||1);};
    rows.sort((a,b)=>strength(b)-strength(a)||(b.frames.length-a.frames.length)||(a.id-b.id));
    rows.forEach((t,rank)=>{identityPeers[t.id]={rank,better:rows.slice(0,rank).map(o=>o.id)};});
  }
}
function identityShownAt(t,fi){
  if(!identOk(t.identity))return false;
  const peer=identityPeers[t.id];
  if(!peer)return true;
  for(const other of peer.better){const o=byId[other];if(o&&o.byFi[fi])return false;}
  return true;
}

// Deep link: open at a segment/frame with #seg=<segment>&fi=<source_frame_index>
const deepLink=Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
let deepLinkPending=deepLink.seg!=null;
fetch('/bundle-overview').then(r=>r.status===200?r.json():null).then(ov=>{
  if(ov)initBundleOverview(ov);
}).catch(()=>{});
fetch('/segments').then(r=>r.json()).then(s=>{
  segs=s;
  segSel.innerHTML=s.map(x=>{
    if(x.clip_id)return `<option value="${x.segment}">${x.label||x.clip_id}</option>`;
    const clock=x.clock?` ${x.clock[0]}-${x.clock[1]}`:'';
    return `<option value="${x.segment}">P${x.period??'?'} seg ${x.segment}${clock}</option>`;
  }).join('');
  const start=(deepLinkPending&&s.some(x=>String(x.segment)===String(deepLink.seg)))?+deepLink.seg:s[0].segment;
  segSel.value=String(start);
  loadSeg(start);
});
segSel.onchange=()=>loadSeg(+segSel.value);

function nonPlayer(t){return !!(t&&((t.clf&&t.clf.pred==='not_on_ice')||t.camera_persistence));}
async function loadSeg(num,targetFi=null){
  const token=++loadToken;
  if(plainRun){cancelAnimationFrame(plainRun.id);plainRun=null;document.getElementById('play').textContent='Play';}
  if(D&&document.getElementById('seg_view').checked){fetch(`/segmentation-control?enabled=0&seg=${D.segment}&variant=solve&i=${actualFi??0}`).catch(()=>{});}
  video.pause(); video.removeAttribute('src'); video.load();
  V=null; actualFi=null; pendingSeekI=null; selectedBox=null; selectedTrackId=null; pendingJumpFi=targetFi;
  clearHrnet(); cropPredictions=null; puckPredictions=null; clearPuckResults(); bx.clearRect(0,0,bc.width,bc.height);
  videoStatus.className=''; videoStatus.textContent='Preparing frame-exact video...';
  try{
    const response=await fetch('/data?seg='+num);
    if(!response.ok)throw new Error(await response.text());
    const d=await response.json();
    if(token!==loadToken)return;
    D=d; byId={}; clfMap={}; puckByFi=(d.puck_track&&d.puck_track.by_frame)||{}; priorByFi=(d.prior_inferred&&d.prior_inferred.by_frame)||{}; latentByFi=(d.latent_inferred&&d.latent_inferred.by_frame)||{}; fitLines=rinkWorldLines(d.rink);
    if(d.mode==='bundle'){
      document.body.classList.add('bundle-mode');
      document.body.classList.toggle('no-video',!d.video_path);
    }
    for(const t of d.tracks){t.byFi={};for(const f of t.frames)t.byFi[f[0]]=f;byId[t.id]=t;}
    rankIdentityTracks(d.tracks);
    for(const [fi,boxes] of Object.entries(d.by_frame))for(const b of boxes)if(b.t!=null&&b.clf){(clfMap[b.t]=clfMap[b.t]||{})[fi]=b.clf;}
    bc.width=d.frame_size[0]; bc.height=d.frame_size[1];
    const puckToggle=document.getElementById('puck_view');puckToggle.disabled=!d.puck_track;puckToggle.parentElement.title=d.puck_track?'production puck trajectory':'no tracked-puck artifact for this segment';
    const priorToggle=document.getElementById('prior_view');priorToggle.disabled=!d.prior_inferred;priorToggle.parentElement.title=d.prior_inferred?(inferredName(d.prior_inferred)+': '+d.prior_inferred.n_inferred+' inferred / '+d.prior_inferred.n_silent_frames+' tracker-silent frames (cut '+d.prior_inferred.tau+')'):'no inferred-puck sidecar for this clip';
    const latentToggle=document.getElementById('latent_view');latentToggle.disabled=!d.latent_inferred;latentToggle.parentElement.title=d.latent_inferred?('latent consensus: '+d.latent_inferred.n_inferred+' inferred / '+d.latent_inferred.n_silent_frames+' tracker-silent frames'+(d.latent_inferred.tau!=null?' (tau '+d.latent_inferred.tau+')':'')):'no latent_inferred sidecar for this clip';
    document.getElementById('video_stack').style.aspectRatio=d.frame_size[0]+'/'+d.frame_size[1];
    scrub.max=Math.max(0,d.frame_indices.length-1);
    let initI=0;
    if(pendingJumpFi!=null&&d.frame_indices.length){initI=nearestIndex(pendingJumpFi);}
    else if(deepLinkPending&&String(d.segment)===String(deepLink.seg)&&!d.video_path&&d.frame_indices.length){
      deepLinkPending=false;
      const fi=deepLink.fi!=null?+deepLink.fi:(deepLink.t!=null?Math.round(+deepLink.t*d.fps):null);
      if(fi!=null)initI=nearestIndex(fi);
    }
    scrub.value=initI;
    if(d.frame_indices.length)show(initI,false);
    updateStats();
    if(d.mode==='bundle'&&!d.video_path){
      pendingJumpFi=null;
      videoStatus.className='ready';
      return;
    }
    if(document.getElementById('seg_view').checked)setSegmentationEnabled(true);
    const metaResponse=await fetch('/video-meta?seg='+num);
    if(!metaResponse.ok)throw new Error(await metaResponse.text());
    const meta=await metaResponse.json();
    if(token!==loadToken)return;
    V=meta; video.src=meta.src; video.load();
  }catch(error){
    if(token===loadToken){videoStatus.textContent='Video error: '+error.message;}
  }
}
function updateStats(){
  if(!D)return;
  const withId=D.tracks.filter(t=>t.identity).length;
  const ext=HV_EXT.map(e=>e.stats?e.stats():'').join('');
  const puckTag=D.puck_track&&D.puck_track.model_version?` (${D.puck_track.model_version})`:'';
  const puck=D.puck_track?` | puck${puckTag} ${D.puck_track.frames.length} states / ${D.puck_track.n_segments??'?'} runs`:' | puck unavailable';
  const pi=D.prior_inferred;
  const pick=pi?` | ${inferredName(pi)} ${pi.n_inferred}/${pi.n_silent_frames} silent frames filled (cut ${pi.tau})`:'';
  const li=D.latent_inferred;
  // n_scoreable < n_inferred is EXPECTED and not a defect: the lane answers
  // every live frame, while the reference data only covers a ~12 s window around the goal.
  const lat=li?` | latent ${li.n_inferred}/${li.n_silent_frames} silent frames filled`
    +(li.n_scoreable!=null?` (${li.n_scoreable} gradable)`:'')
    +(li.train_game?' ⚠ TRAIN GAME':''):'';
  document.getElementById('stats').textContent=`tracks ${D.tracks.length} | production identities ${withId}${puck}${pick}${lat}${ext}`;
}
function frameTimeLabel(fi){
  const clk=D&&D.clock_by_frame&&D.clock_by_frame[fi];
  const base='frame '+fi+' ('+(fi/D.fps).toFixed(2)+'s)';
  if(clk&&(clk.period!=null||clk.clock))return `P${clk.period??'?'} ${clk.clock||'--:--'} · ${base}`;
  return base;
}
function show(i,seekVideo=true){
  if(!D||!D.frame_indices||!D.frame_indices.length)return;
  i=Math.max(0,Math.min(D.frame_indices.length-1,i));
  const fi=D.frame_indices[i];
  document.getElementById('tlabel').textContent=frameTimeLabel(fi);
  if(!V){actualFi=fi;updateFrameStats(fi);}
  updateBundleFrameUI(fi);
  drawRink(fi,i);
  if(seekVideo&&V){
    // Mark the seek as user-driven so the presented-frame callback cannot
    // write the STALE frame back into the scrub before the seek lands —
    // rapid arrow keys were stepping from that reset value, desyncing the
    // frame label from the image by one keypress (reported 2026-08-04).
    pendingSeekI=i;
    const n=(fi-V.first_frame)/V.stride;
    // Seek to the CENTER of output frame n, never its left boundary: the
    // boundary time n/fps is shared with frame n-1 and mp4 timestamp
    // rounding decides which one presents (reported: boxes moved to
    // the new frame while the image stayed - opencv-vs-browser frame
    // boundary mismatch, 2026-08-04). Center is rounding-proof.
    video.currentTime=Math.max(0,Math.min(video.duration||Infinity,V.media_start_sec+(n+0.5)/V.output_fps));
  }else if(actualFi===fi){drawBoxes(fi);}
}
function hprojectH(h,x,y){return [h[0]*x+h[1]*y+h[2],h[3]*x+h[4]*y+h[5],h[6]*x+h[7]*y+h[8]];}
function hproject(h,x,y){const q=hprojectH(h,x,y);return [q[0]/q[2],q[1]/q[2]];}
function roundedRinkWorld(g){
  const L=g.length,W=g.width,r=g.corner_radius,pts=[];
  const arc=(cx,cy,a0,a1)=>{for(let k=0;k<=10;k++){const a=a0+(a1-a0)*k/10;pts.push([cx+r*Math.cos(a),cy+r*Math.sin(a)]);}};
  pts.push([r,0],[L-r,0]);arc(L-r,r,-Math.PI/2,0);pts.push([L,W-r]);arc(L-r,W-r,0,Math.PI/2);pts.push([r,W]);arc(r,W-r,Math.PI/2,Math.PI);pts.push([0,r]);arc(r,r,Math.PI,Math.PI*1.5);pts.push([r,0]);return pts;
}
function rinkWorldLines(g){
  const out=[roundedRinkWorld(g)];
  for(const x of [...g.goal_line_x,...g.blue_line_x,g.center_line_x])out.push([[x,0],[x,g.width]]);
  const circle=(cx,cy,r)=>{const p=[];for(let i=0;i<=48;i++){const a=i*Math.PI*2/48;p.push([cx+r*Math.cos(a),cy+r*Math.sin(a)]);}return p;};
  const faceoff=g.faceoff||{},center=faceoff.center;
  if(center)out.push(circle(center.x,center.y,center.circle_radius||faceoff.circle_radius));
  for(const p of (faceoff.end_circles||[]))out.push(circle(p.x,p.y,p.circle_radius||faceoff.circle_radius));
  return out;
}
// A rink point behind the camera still divides to a FINITE (mirrored) pixel, so
// joining it to a visible vertex drew a bogus line straight across the frame.
// w>0 is "in front", but H's overall sign is arbitrary, so the aim point — which
// is on the rink and by construction visible — fixes the convention.
function fitFrontSign(c){
  const g=D.rink,aim=c.target||[g.length/2,g.width/2];
  return (c.h[6]*aim[0]+c.h[7]*aim[1]+c.h[8])<0?-1:1;
}
// Clip each segment at the horizon (w=0) instead of dropping the offending
// vertex: a rink line crossing the horizon really does run to its vanishing
// point, so the visible part is continued that way rather than truncated.
function drawFitLine(h,line,sgn){
  const BIG=4*(bc.width+bc.height);
  let prev=null;bx.beginPath();
  for(const p of line){
    const q=hprojectH(h,p[0],p[1]),cur={X:q[0]*sgn,Y:q[1]*sgn,W:q[2]*sgn};
    if(!Number.isFinite(cur.X)||!Number.isFinite(cur.Y)||!Number.isFinite(cur.W)){prev=null;continue;}
    if(prev){
      const a=prev.W>0,b=cur.W>0;
      if(a&&b)bx.lineTo(cur.X/cur.W,cur.Y/cur.W);
      else if(a||b){
        const t=prev.W/(prev.W-cur.W),X0=prev.X+t*(cur.X-prev.X),Y0=prev.Y+t*(cur.Y-prev.Y);
        const n=Math.hypot(X0,Y0),on=a?prev:cur,u=on.X/on.W,v=on.Y/on.W;
        if(n){
          const fu=u+BIG*X0/n,fv=v+BIG*Y0/n;
          if(a)bx.lineTo(fu,fv);else{bx.moveTo(fu,fv);bx.lineTo(u,v);}
        }else if(!a)bx.moveTo(u,v);
      }
    }else if(cur.W>0)bx.moveTo(cur.X/cur.W,cur.Y/cur.W);
    prev=cur;
  }
  bx.stroke();
}
function drawCameraFit(fi){
  if(!document.getElementById('camera_view').checked)return;
  const c=D.camera_by_frame[fi];if(!c||!c.h)return;
  bx.strokeStyle=c.gate?'#39f08c':'#ff9b54';bx.lineWidth=2;bx.globalAlpha=.88;
  const sgn=fitFrontSign(c);
  for(const line of fitLines)drawFitLine(c.h,line,sgn);
  bx.globalAlpha=1;
}
function drawXyPoint(b){
  if(!document.getElementById('xy_view').checked)return;
  if(b.u!=null&&b.v!=null){bx.strokeStyle='#36e6ff';bx.lineWidth=2;bx.beginPath();bx.arc(b.u,b.v,6,0,Math.PI*2);bx.stroke();}
  if(b.um!=null&&b.vm!=null){
    bx.strokeStyle='#ff4fd8';bx.lineWidth=2;bx.beginPath();bx.moveTo(b.u,b.v);bx.lineTo(b.um,b.vm);bx.stroke();
    bx.beginPath();bx.moveTo(b.um-7,b.vm);bx.lineTo(b.um+7,b.vm);bx.moveTo(b.um,b.vm-7);bx.lineTo(b.um,b.vm+7);bx.stroke();
    if(b.sigma){bx.globalAlpha=.55;bx.beginPath();bx.ellipse(b.um,b.vm,b.sigma[0],b.sigma[1],0,0,Math.PI*2);bx.stroke();bx.globalAlpha=1;}
  }
}
const CLFCOL={home:'#ff5b5b',away:'#5b8dff',ref:'#f0c040',not_on_ice:'#9aa4b2'};
function drawVideoPuck(fi){
  if(!document.getElementById('puck_view').checked)return;
  const p=puckByFi[fi];if(!p||!p.in_frame||p.u==null||p.v==null)return;
  bx.save();bx.strokeStyle='#ff9c2e';bx.fillStyle='#ff9c2e';bx.lineWidth=3;bx.beginPath();bx.arc(p.u,p.v,8,0,Math.PI*2);
  if(p.state==='coasted')bx.stroke();else{bx.fill();bx.strokeStyle='#1a1005';bx.lineWidth=1.5;bx.stroke();}
  bx.font='12px monospace';bx.fillStyle='#ffbf72';bx.fillText(`puck ${p.state||'tracked'}${p.score!=null?' '+Number(p.score).toFixed(2):''}`,p.u+11,p.v-9);bx.restore();
}
// The picker. Diamond, violet, deliberately unlike the tracker's
// orange disc: these points exist ONLY where the tracker emitted nothing, and
// they are 72-in report grade — not the 24-in product table.
const PRIOR_COLOR='#c084fc';
function priorDiamond(ctx,x,y,r){ctx.beginPath();ctx.moveTo(x,y-r);ctx.lineTo(x+r,y);ctx.lineTo(x,y+r);ctx.lineTo(x-r,y);ctx.closePath();}
function inferredName(pi){
  const v=String((pi&&pi.version)||'');
  if(v.startsWith('entity_puck:'))return `entity_puck (${v.slice('entity_puck:'.length)})`;
  if(v.startsWith('entity_puck'))return 'entity_puck';
  return v.startsWith('occupancy')?'occupancy smoother':'picker';
}
function priorPaint(ctx,p,x,y,r){
  ctx.strokeStyle=PRIOR_COLOR;ctx.fillStyle=PRIOR_COLOR;ctx.lineWidth=2.5;
  priorDiamond(ctx,x,y,r);
  if(p.source==='coast'){ctx.stroke();}                       // hollow = coasted proposal
  else if(p.source==='mode'){ctx.globalAlpha=.45;ctx.fill();ctx.globalAlpha=1;ctx.stroke();}  // half = v2b mode
  else{ctx.fill();ctx.strokeStyle='#2a1040';ctx.lineWidth=1.5;ctx.stroke();}                   // solid = candidate
  ctx.globalAlpha=1;
}
// A reference puck for this frame, when a viewer extension supplies one.
function puckReference(fi){
  for(const ext of HV_EXT){if(ext.puckReference){const r=ext.puckReference(fi);if(r)return r;}}
  return null;
}
// Distance to the reference puck, in inches. The picker is a 72-in report
// surface, so the number — not the eye — is what says whether a given pick
// landed; 24 in is the product-grade gate for reference.
function referenceDist(fi,p){
  const e=puckReference(fi);
  if(!e||e.x==null||e.y==null||p.x==null||p.y==null)return null;
  return Math.hypot(e.x-p.x,e.y-p.y);
}
function priorLabel(fi,p){
  const d=referenceDist(fi,p);
  const src=String(p.source||'?');
  const what=src.startsWith('entity_puck')?'entity':(src.startsWith('occupancy')?(src==='occupancy_blind'?'guess (no camera)':'guess'):`pick ${src}`);
  return `${what} ${p.prob!=null?Number(p.prob).toFixed(2):''}`
    +(d==null?'':`  ${d.toFixed(0)}in ${d<=24?'OK24':d<=72?'OK72':'MISS'}`);
}
function priorLabelColor(fi,p){
  const d=referenceDist(fi,p);
  return d==null?'#e2c9ff':d<=72?'#86efac':'#fca5a5';
}
function drawVideoPrior(fi){
  if(!document.getElementById('prior_view').checked)return;
  const p=priorByFi[fi];if(!p||!p.in_frame||p.u==null||p.v==null)return;
  bx.save();priorPaint(bx,p,p.u,p.v,9);
  bx.font='12px monospace';bx.fillStyle=priorLabelColor(fi,p);
  bx.fillText(priorLabel(fi,p),p.u+12,p.v+4);
  bx.restore();
}
// Latent consensus. Triangle, pink, deliberately unlike both the
// tracker's orange disc and the picker's violet diamond: same tracker-silent
// lane, different model family. Fill encodes family agreement (spread of the
// four family points): solid <=24 in, half <=72 in, hollow = disagreement.
const LATENT_COLOR='#f472b6';
function latentTriangle(ctx,x,y,r){ctx.beginPath();ctx.moveTo(x,y-r);ctx.lineTo(x+r*0.87,y+r*0.5);ctx.lineTo(x-r*0.87,y+r*0.5);ctx.closePath();}
function latentPaint(ctx,p,x,y,r){
  ctx.strokeStyle=LATENT_COLOR;ctx.fillStyle=LATENT_COLOR;ctx.lineWidth=2.5;
  latentTriangle(ctx,x,y,r);
  const s=p.spread_in;
  if(s!=null&&s>72){ctx.stroke();}                                            // hollow = families disagree
  else if(s!=null&&s>24){ctx.globalAlpha=.45;ctx.fill();ctx.globalAlpha=1;ctx.stroke();}  // half = loose agreement
  else{ctx.fill();ctx.strokeStyle='#401028';ctx.lineWidth=1.5;ctx.stroke();}              // solid = tight agreement
  ctx.globalAlpha=1;
}
function latentLabel(fi,p){
  const d=referenceDist(fi,p);
  return `latent${p.spread_in!=null?' ±'+Number(p.spread_in).toFixed(0)+'in':''}${p.prob!=null?' '+Number(p.prob).toFixed(2):''}`
    +(d==null?'':`  ${d.toFixed(0)}in ${d<=24?'OK24':d<=72?'OK72':'MISS'}`);
}
function drawVideoLatent(fi){
  if(!document.getElementById('latent_view').checked)return;
  const p=latentByFi[fi];if(!p||!p.in_frame||p.u==null||p.v==null)return;
  bx.save();latentPaint(bx,p,p.u,p.v,9);
  bx.font='12px monospace';bx.fillStyle=priorLabelColor(fi,p);
  bx.fillText(latentLabel(fi,p),p.u+12,p.v+16);
  bx.restore();
}
function puckDetectionFrame(fi){
  if(puckPredictions&&Number(puckPredictions.frame_index)===Number(fi))return puckPredictions;
  return D.puck_track&&D.puck_track.detector_by_frame&&D.puck_track.detector_by_frame[fi];
}
function puckOverlayMinScore(){return document.getElementById('puck_conf_filter').checked?0.1:-Infinity;}
function drawPuckScoreBadge(ctx,text,x,y,canvasWidth){
  ctx.save();ctx.font='600 12px ui-monospace,monospace';
  const pad=4,w=ctx.measureText(text).width+pad*2,h=18,left=Math.min(Math.max(2,x),canvasWidth-w-2),top=Math.max(2,y-h/2);
  ctx.fillStyle='rgba(5,20,29,.90)';ctx.fillRect(left,top,w,h);
  ctx.strokeStyle='rgba(34,211,238,.72)';ctx.lineWidth=1;ctx.strokeRect(left+.5,top+.5,w-1,h-1);
  ctx.fillStyle='#e6fbff';ctx.fillText(text,left+pad,top+13);ctx.restore();
}
function drawVideoPuckDetections(fi){
  if(!document.getElementById('puck_dets_view').checked)return;
  const frame=puckDetectionFrame(fi);
  if(!frame)return;
  const minimum=puckOverlayMinScore();
  bx.save();bx.strokeStyle='#22d3ee';bx.lineWidth=2;
  for(let rank=0;rank<(frame.peaks||[]).length;rank++){
    const p=frame.peaks[rank];if(p.u==null||p.v==null||Number(p.score||0)<minimum)continue;
    bx.beginPath();bx.arc(p.u,p.v,6,0,Math.PI*2);bx.stroke();
    drawPuckScoreBadge(bx,`#${p.rank||rank+1} ${Number(p.score||0).toFixed(3)}`,p.u+9,p.v,bc.width);
  }
  bx.restore();
}
function drawBoxes(fi){
  bx.clearRect(0,0,bc.width,bc.height);
  drawCameraFit(fi);
  for(const e of HV_EXT)if(e.drawVideo)e.drawVideo(fi);
  drawVideoPuckDetections(fi);
  drawVideoPuck(fi);
  drawVideoPrior(fi);
  drawVideoLatent(fi);
  const boxes=D.by_frame[fi]||[];
  const clfMode=document.getElementById('clfview').checked;
  const tracksMode=document.getElementById('tracks_view').checked;
  const detMode=document.getElementById('dets_view').checked;
  bx.font='13px monospace';bx.lineWidth=2;
  for(let idx=0; idx<boxes.length; idx++){
    const b = boxes[idx];
    const t=b.t!=null?byId[b.t]:null;
    if(detMode){const dc=teamColor(b.team);bx.setLineDash([5,3]);bx.strokeStyle=dc;bx.lineWidth=1.5;bx.strokeRect(b.b[0],b.b[1],b.b[2]-b.b[0],b.b[3]-b.b[1]);bx.setLineDash([]);bx.fillStyle=dc;bx.fillText(`det ${Number(b.conf||0).toFixed(2)} ${b.team||'?'} ${Number(b.team_conf||0).toFixed(2)}`,b.b[0],b.b[3]+14);}
    if(cropPredictions && idx < cropPredictions.length){
      const pred = cropPredictions[idx];
      bx.fillStyle = '#f026d3';
      const yOffset = detMode ? 28 : 14;
      bx.fillText(`crop #${pred.number} (@${pred.conf.toFixed(2)}) ${pred.team} @${pred.team_conf.toFixed(2)}`, b.b[0], b.b[3]+yOffset);
    }
    drawXyPoint(b);
    if(!tracksMode&&!clfMode)continue;
    if(clfMode){
      // raw per-DETECTION classifier verdict (nonplayer_clf), independent of the
      // join and the tracker — exposes merged tracks (a box can differ from its track).
      const pred=b.clf||null;
      const col=pred?CLFCOL[pred]:'#556';
      bx.strokeStyle=col;bx.strokeRect(b.b[0],b.b[1],b.b[2]-b.b[0],b.b[3]-b.b[1]);
      bx.fillStyle=col;
      bx.fillText(pred||'?',b.b[0],b.b[1]-4);
      continue;
    }
    if(nonPlayer(t)||(!t&&b.clf==='not_on_ice')){
      // TRACK-level not-on-ice verdict (or a track-less not-on-ice box):
      // never a team-coloured player box. Single-detection verdicts on a
      // player track are classifier noise — they only show in raw mode
      // (round 5: Gourde vanished for 1 frame on one bad verdict).
      bx.strokeStyle='#7d8794';bx.strokeRect(b.b[0],b.b[1],b.b[2]-b.b[0],b.b[3]-b.b[1]);
      bx.fillStyle='#7d8794';bx.fillText('not-on-ice',b.b[0],b.b[1]-4);
      continue;
    }
    // colour priority: identity team (join) > tracker team vote — the raw
    // tracker vote can be 'ref' on a named player (round 5: yellow Matheson)
    const side=t&&t.identity&&t.identity.team_side;
    const col=teamColor(side||(t?t.team:b.team));
    bx.strokeStyle=col;bx.strokeRect(b.b[0],b.b[1],b.b[2]-b.b[0],b.b[3]-b.b[1]);
    if(t){
      const ok=identityShownAt(t,fi);
      bx.fillStyle=ok?col:'#8a94a5';
      let shown=ok?label(t):('#'+t.id);
      if(ok&&b.compare_name&&b.compare_name!==shown)shown=b.compare_name+' â†’ '+shown;
      bx.fillText(shown,b.b[0],b.b[1]-4);
    }
    if(selectedBox===b){bx.strokeStyle='#fff';bx.lineWidth=3;bx.strokeRect(b.b[0]-2,b.b[1]-2,b.b[2]-b.b[0]+4,b.b[3]-b.b[1]+4);}
  }
}
function px(x){return 16+x*((rc.width-32)/D.rink.length);}
function py(y){return 16+y*((rc.height-32)/D.rink.width);}
function rinkBoardPath(){
  const g=D.rink,L=g.length,W=g.width,r=g.corner_radius,x0=px(0),x1=px(L),y0=py(0),y1=py(W),R=r*((rc.width-32)/L);
  rx.beginPath();rx.moveTo(x0+R,y0);rx.lineTo(x1-R,y0);rx.quadraticCurveTo(x1,y0,x1,y0+R);rx.lineTo(x1,y1-R);rx.quadraticCurveTo(x1,y1,x1-R,y1);rx.lineTo(x0+R,y1);rx.quadraticCurveTo(x0,y1,x0,y1-R);rx.lineTo(x0,y0+R);rx.quadraticCurveTo(x0,y0,x0+R,y0);rx.closePath();
}
function drawRinkSurface(){
  const g=D.rink,s=(rc.width-32)/g.length;
  rinkBoardPath();rx.fillStyle='#102a35';rx.fill();rx.save();rinkBoardPath();rx.clip();
  const vline=(x,c,w)=>{rx.strokeStyle=c;rx.lineWidth=Math.max(1,w*s);rx.beginPath();rx.moveTo(px(x),py(0));rx.lineTo(px(x),py(g.width));rx.stroke();};
  for(const x of g.goal_line_x)vline(x,'#c9524a',g.goal_line_width);
  for(const x of g.blue_line_x)vline(x,'#3978cf',g.blue_line_width);
  vline(g.center_line_x,'#d85b62',g.center_line_width);
  const face=g.faceoff||{},cr=(face.center&&face.center.circle_radius)||face.circle_radius||180;
  rx.lineWidth=2;rx.strokeStyle='#3978cf';rx.beginPath();rx.arc(px(face.center.x),py(face.center.y),cr*s,0,Math.PI*2);rx.stroke();rx.fillStyle='#3978cf';rx.beginPath();rx.arc(px(face.center.x),py(face.center.y),6*s,0,Math.PI*2);rx.fill();
  rx.strokeStyle='#c9524a';rx.fillStyle='#c9524a';for(const p of (face.end_circles||[])){rx.beginPath();rx.arc(px(p.x),py(p.y),cr*s,0,Math.PI*2);rx.stroke();rx.beginPath();rx.arc(px(p.x),py(p.y),(face.spot_radius||12)*s,0,Math.PI*2);rx.fill();}
  for(const p of (face.neutral_spots||[])){rx.beginPath();rx.arc(px(p.x),py(p.y),(face.spot_radius||12)*s,0,Math.PI*2);rx.fill();}
  const crease=g.crease||{},rr=(crease.radius||72)*s;rx.strokeStyle='#4a90d9';rx.fillStyle='rgba(70,140,220,.18)';rx.lineWidth=2;
  for(const goal of (g.goals||[])){const X=px(goal.line_x),Y=py(goal.center_y),a0=goal.side==='left'?-Math.PI/2:Math.PI/2,a1=goal.side==='left'?Math.PI/2:Math.PI*1.5;rx.beginPath();rx.moveTo(X+rr*Math.cos(a0),Y+rr*Math.sin(a0));rx.arc(X,Y,rr,a0,a1,false);rx.closePath();rx.fill();rx.stroke();}
  rx.restore();rinkBoardPath();rx.strokeStyle='#7fb0c4';rx.lineWidth=2.5;rx.stroke();
}
function drawAttackDirections(fi){
  if(!bundleOverview||!bundleOverview.periods||!bundleOverview.periods.length)return;
  const clk=D&&D.clock_by_frame&&D.clock_by_frame[fi];
  const pnum=clk&&clk.period!=null?clk.period:(segs.find(s=>Number(s.segment)===Number(D.segment))||{}).period;
  if(pnum==null)return;
  const pinfo=bundleOverview.periods.find(p=>Number(p.period)===Number(pnum));
  if(!pinfo||!pinfo.home_attacks)return;
  const teams=bundleOverview.teams||{};
  const home=(teams.home&&teams.home.abbrev)||'HOME';
  const away=(teams.away&&teams.away.abbrev)||'AWAY';
  const leftLabel=pinfo.home_attacks==='-x'?`← ${home} attacks`:`← ${away} attacks`;
  const rightLabel=pinfo.home_attacks==='+x'?`${home} attacks →`:`${away} attacks →`;
  const leftCol=pinfo.home_attacks==='-x'?'rgba(255,155,155,.82)':'rgba(147,184,255,.82)';
  const rightCol=pinfo.home_attacks==='+x'?'rgba(255,155,155,.82)':'rgba(147,184,255,.82)';
  rx.save();rx.font='700 12px system-ui,sans-serif';rx.textAlign='center';
  const y=py(44),lx=px(520),rxp=px(D.rink.length-520);
  rx.strokeStyle='rgba(8,20,28,.85)';rx.lineWidth=3;
  rx.strokeText(leftLabel,lx,y);rx.fillStyle=leftCol;rx.fillText(leftLabel,lx,y);
  rx.strokeText(rightLabel,rxp,y);rx.fillStyle=rightCol;rx.fillText(rightLabel,rxp,y);
  rx.restore();
}
function drawArrow(ctx,x0,y0,x1,y1,head=8){
  const dx=x1-x0,dy=y1-y0,len=Math.hypot(dx,dy);
  if(len<2)return;
  ctx.beginPath();ctx.moveTo(x0,y0);ctx.lineTo(x1,y1);ctx.stroke();
  const a=Math.atan2(dy,dx);
  ctx.beginPath();
  ctx.moveTo(x1,y1);
  ctx.lineTo(x1-head*Math.cos(a-0.42),y1-head*Math.sin(a-0.42));
  ctx.lineTo(x1-head*Math.cos(a+0.42),y1-head*Math.sin(a+0.42));
  ctx.closePath();ctx.fill();
}
function drawStar(ctx,cx,cy,rOut,rIn,pts=5){
  ctx.beginPath();
  for(let k=0;k<pts*2;k++){
    const r=k%2===0?rOut:rIn,a=-Math.PI/2+k*Math.PI/pts;
    const x=cx+r*Math.cos(a),y=cy+r*Math.sin(a);
    if(k===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);
  }
  ctx.closePath();
}
function drawBundleOverlays(fi){
  const events=D&&D.bundle_events;
  if(!events||!events.length)return;
  const clk=D.clock_by_frame&&D.clock_by_frame[fi];
  const tNow=(clk&&clk.t!=null)?clk.t:(fi/D.fps);
  const showPlays=document.getElementById('events_overlay_view').checked;
  const showCross=document.getElementById('crossings_overlay_view').checked;
  if(!showPlays&&!showCross)return;
  const WIN=1.6;
  rx.save();
  for(const ev of events){
    const t0=ev.t,t1=ev.t_end!=null?ev.t_end:t0;
    const dist=tNow<t0?(t0-tNow):(tNow>t1?(tNow-t1):0);
    if(dist>WIN)continue;
    const alpha=Math.max(0.22,1-dist/WIN);
    const col=teamColor(ev.team_side);
    if(ev.kind==='pass'&&showPlays){
      const X0=px(ev.x0),Y0=py(ev.y0),X1=px(ev.x1),Y1=py(ev.y1);
      const isSpecial=(ev.tags||[]).some(t=>t==='royal road'||t==='to slot'||t==='zone entry');
      rx.globalAlpha=alpha*(isSpecial?0.95:0.75);
      rx.strokeStyle=isSpecial?'#38bdf8':col;rx.fillStyle=isSpecial?'#38bdf8':col;
      rx.lineWidth=isSpecial?3:2.2;
      rx.setLineDash(isSpecial?[7,4]:[]);
      drawArrow(rx,X0,Y0,X1,Y1,9);
      rx.setLineDash([]);
      const mx=(X0+X1)/2,my=(Y0+Y1)/2;
      const tagText=[ev.dist_ft!=null?`${Math.round(ev.dist_ft)}ft`:'',...(ev.tags||[]).slice(0,2)].filter(Boolean).join(' · ');
      if(tagText){
        rx.font='600 10px ui-monospace,monospace';
        rx.fillStyle='rgba(8,18,26,.82)';
        const tw=rx.measureText(tagText).width+8;
        rx.fillRect(mx-tw/2,my-14,tw,15);
        rx.fillStyle='#dff6ff';rx.textAlign='center';rx.fillText(tagText,mx,my-3);rx.textAlign='left';
      }
    }else if((ev.kind==='shot'||ev.kind==='goal')&&showPlays&&ev.x!=null&&ev.y!=null){
      const X=px(ev.x),Y=py(ev.y);
      if(ev.has_pre_shot_pass&&ev.pass_x0!=null&&ev.pass_y0!=null){
        rx.globalAlpha=alpha*0.85;rx.strokeStyle='#fbbf24';rx.fillStyle='#fbbf24';rx.lineWidth=2.4;rx.setLineDash([5,4]);
        drawArrow(rx,px(ev.pass_x0),py(ev.pass_y0),X,Y,8);rx.setLineDash([]);
      }
      rx.globalAlpha=alpha;
      if(ev.kind==='goal'){
        drawStar(rx,X,Y,12,5.5,5);rx.fillStyle='#ffd84d';rx.fill();rx.strokeStyle='#3d2900';rx.lineWidth=1.5;rx.stroke();
      }else{
        rx.strokeStyle=col;rx.lineWidth=3;rx.beginPath();rx.arc(X,Y,11,0,Math.PI*2);rx.stroke();
        rx.fillStyle='#fff';rx.beginPath();rx.arc(X,Y,3.5,0,Math.PI*2);rx.fill();
      }
      rx.font='700 11px system-ui,sans-serif';
      const lbl=`${ev.kind==='goal'?'GOAL':'SHOT'}${ev.shooter?' · '+ev.shooter:''}`;
      rx.strokeStyle='rgba(8,20,28,.92)';rx.lineWidth=3.5;rx.strokeText(lbl,X-14,Y-16);
      rx.fillStyle=ev.kind==='goal'?'#ffe580':'#f1f5f9';
      rx.fillText(lbl,X-14,Y-16);
    }else if((ev.kind==='zone_entry'||ev.kind==='zone_exit')&&showCross&&ev.x!=null&&ev.y!=null){
      const X=px(ev.x),Y=py(ev.y),isEntry=ev.kind==='zone_entry';
      rx.globalAlpha=alpha*0.9;
      rx.fillStyle=isEntry?'#34d399':'#94a3b8';rx.strokeStyle='#091922';rx.lineWidth=1.5;
      priorDiamond(rx,X,Y,7);rx.fill();rx.stroke();
      rx.font='600 10px ui-monospace,monospace';rx.fillStyle=isEntry?'#a7f3d0':'#cbd5e1';
      rx.fillText(`${isEntry?'ENTRY':'EXIT'}${ev.subkind?' ('+ev.subkind+')':''}`,X+10,Y+3);
    }else if(ev.kind==='turnover'&&showCross&&ev.x!=null&&ev.y!=null){
      const X=px(ev.x),Y=py(ev.y);
      rx.globalAlpha=alpha*0.95;rx.strokeStyle='#f97316';rx.lineWidth=2.6;
      rx.beginPath();rx.moveTo(X-6,Y-6);rx.lineTo(X+6,Y+6);rx.moveTo(X+6,Y-6);rx.lineTo(X-6,Y+6);rx.stroke();
      rx.font='700 10px ui-monospace,monospace';
      rx.strokeStyle='rgba(8,20,28,.9)';rx.lineWidth=3;rx.strokeText('Turnover',X+9,Y+4);
      rx.fillStyle='#fdba74';rx.fillText('Turnover',X+9,Y+4);
    }
  }
  rx.restore();
}
function drawRefDot(ctx,X,Y,r,interpolated){
  ctx.save();
  if(interpolated)ctx.globalAlpha=0.58;
  ctx.beginPath();ctx.arc(X,Y,r,0,Math.PI*2);ctx.clip();
  ctx.fillStyle='#f8fafc';ctx.fillRect(X-r,Y-r,r*2,r*2);
  ctx.fillStyle='#111827';
  const sw=2.3;
  for(let dx=-r;dx<r;dx+=sw*2)ctx.fillRect(X+dx,Y-r,sw,r*2);
  ctx.restore();
  ctx.save();
  ctx.beginPath();ctx.arc(X,Y,r,0,Math.PI*2);
  ctx.strokeStyle=interpolated?'#cbd5e1':'#e2e8f0';
  ctx.lineWidth=interpolated?1.8:1.3;
  if(interpolated)ctx.setLineDash([2,2]);
  ctx.stroke();
  ctx.restore();
}
function trackMatchesOwner(t,own){
  if(!own||own.owner_prob==null||own.owner_prob<0.4)return false;
  if(own.owner_player_id&&t.identity&&String(t.identity.player_id)===String(own.owner_player_id))return true;
  if(own.owner_entity_id&&String(own.owner_entity_id).endsWith('_'+t.id))return true;
  return false;
}
function drawRink(fi,i){
  rx.clearRect(0,0,rc.width,rc.height);
  drawRinkSurface();
  drawAttackDirections(fi);
  drawBundleOverlays(fi);
  const trails=document.getElementById('trails').checked, showVel=document.getElementById('vel').checked;
  const showNames=!document.body.classList.contains('bundle-mode')||document.getElementById('names_view').checked;
  const showOwnerHalo=document.getElementById('puck_owner_view').checked;
  const showHeight=document.getElementById('puck_height_view').checked;
  const own=D.ownership_by_frame&&D.ownership_by_frame[fi];
  rx.font='11px monospace';
  if(document.getElementById('xy_view').checked){
    for(const b of (D.by_frame[fi]||[])){
      if(b.x==null||b.y==null)continue;
      if(b.xf!=null&&b.yf!=null){rx.strokeStyle='#36e6ff';rx.globalAlpha=.7;rx.beginPath();rx.arc(px(b.xf),py(b.yf),5,0,Math.PI*2);rx.stroke();rx.beginPath();rx.moveTo(px(b.xf),py(b.yf));rx.lineTo(px(b.x),py(b.y));rx.stroke();}
      rx.fillStyle='#ff4fd8';rx.globalAlpha=.85;rx.beginPath();rx.arc(px(b.x),py(b.y),4,0,Math.PI*2);rx.fill();rx.globalAlpha=1;
    }
  }
  for(const e of HV_EXT)if(e.drawRink)e.drawRink(fi);
  if(document.getElementById('puck_view').checked&&D.puck_track){
    const p=puckByFi[fi];
    if(p&&p.x!=null&&p.y!=null){
      if(document.getElementById('puck_trail').checked){
        rx.save();rx.strokeStyle='#ff9c2e';rx.globalAlpha=.5;rx.lineWidth=2;rx.beginPath();let started=false;
        for(let k=Math.max(0,i-45);k<=i;k++){const q=puckByFi[D.frame_indices[k]];if(!q||q.x==null||q.y==null){started=false;continue;}const X=px(q.x),Y=py(q.y);if(!started){rx.moveTo(X,Y);started=true;}else rx.lineTo(X,Y);}rx.stroke();rx.restore();
      }
      const X=px(p.x),Y=py(p.y);
      const zft=(showHeight&&p.z_ft!=null&&Number(p.z_ft)>=0.25)?Number(p.z_ft):0;
      const lift=zft>0?Math.min(28,zft*4.5):0;
      const rad=zft>0?Math.min(10.5,7+zft*0.35):7;
      rx.save();
      if(lift>0){
        rx.fillStyle='rgba(0,0,0,.42)';rx.beginPath();rx.ellipse(X,Y,6,3.2,0,0,Math.PI*2);rx.fill();
        rx.strokeStyle='rgba(255,191,114,.55)';rx.lineWidth=1.2;rx.setLineDash([2,2]);
        rx.beginPath();rx.moveTo(X,Y);rx.lineTo(X,Y-lift);rx.stroke();rx.setLineDash([]);
      }
      const PY=Y-lift;
      rx.strokeStyle='#ff9c2e';rx.fillStyle='#ff9c2e';rx.lineWidth=3;rx.beginPath();rx.arc(X,PY,rad,0,Math.PI*2);if(p.state==='coasted')rx.stroke();else{rx.fill();rx.strokeStyle='#1a1005';rx.lineWidth=1.5;rx.stroke();}
      if(showVel&&(p.vx||p.vy)){rx.strokeStyle='#ff9c2e';rx.globalAlpha=.75;rx.beginPath();rx.moveTo(X,PY);rx.lineTo(X+p.vx*((rc.width-32)/D.rink.length)*.12,PY+p.vy*((rc.height-32)/D.rink.width)*.12);rx.stroke();}
      rx.globalAlpha=1;rx.fillStyle='#ffbf72';rx.fillText(`puck ${p.state||'tracked'}${zft>0?' · '+zft.toFixed(1)+'ft':''}`,X+10,PY-8);rx.restore();
    }
  }
  if(document.getElementById('prior_view').checked&&D.prior_inferred){
    const p=priorByFi[fi];
    if(p&&p.x!=null&&p.y!=null){
      const X=px(p.x),Y=py(p.y);rx.save();priorPaint(rx,p,X,Y,8);
      // tie-line to the reference puck makes the error visible as a length, not a guess
      const e=puckReference(fi);
      if(e&&e.x!=null&&e.y!=null){rx.strokeStyle=priorLabelColor(fi,p);rx.globalAlpha=.55;rx.lineWidth=1.5;rx.setLineDash([4,3]);rx.beginPath();rx.moveTo(X,Y);rx.lineTo(px(e.x),py(e.y));rx.stroke();rx.setLineDash([]);rx.globalAlpha=1;}
      rx.fillStyle=priorLabelColor(fi,p);rx.fillText(priorLabel(fi,p),X+10,Y+10);rx.restore();
    }
  }
  if(document.getElementById('latent_view').checked&&D.latent_inferred){
    const p=latentByFi[fi];
    if(p&&p.x!=null&&p.y!=null){
      const X=px(p.x),Y=py(p.y);rx.save();latentPaint(rx,p,X,Y,8);
      const e=puckReference(fi);
      if(e&&e.x!=null&&e.y!=null){rx.strokeStyle=priorLabelColor(fi,p);rx.globalAlpha=.55;rx.lineWidth=1.5;rx.setLineDash([2,4]);rx.beginPath();rx.moveTo(X,Y);rx.lineTo(px(e.x),py(e.y));rx.stroke();rx.setLineDash([]);rx.globalAlpha=1;}
      rx.fillStyle=priorLabelColor(fi,p);rx.fillText(latentLabel(fi,p),X+10,Y-10);rx.restore();
    }
  }
  if(document.getElementById('puck_dets_view').checked&&(D.puck_track||puckPredictions)){
    const frame=puckDetectionFrame(fi),minimum=puckOverlayMinScore();
    if(frame){
      rx.save();rx.strokeStyle='#22d3ee';rx.fillStyle='#8be9f7';rx.lineWidth=2;rx.font='10px monospace';
      for(let rank=0;rank<(frame.rink_candidates||[]).length;rank++){
        const p=frame.rink_candidates[rank];if(p.x==null||p.y==null||Number(p.score||0)<minimum)continue;
        const X=px(p.x),Y=py(p.y);rx.beginPath();rx.arc(X,Y,5,0,Math.PI*2);rx.stroke();rx.fillText(`#${p.rank||rank+1}`,X+7,Y+4);
      }
      rx.restore();
    }
  }
  for(const t of D.tracks){
    const f=t.byFi[fi]; if(!f)continue;
    if(nonPlayer(t))continue;  // a not-on-ice object must never be an ice-view dot
    // (track-level only: hiding dots on single-frame detection verdicts made
    // players flicker out for a frame — the chimera splitters now own the
    // merged-track case; per-detection verdicts stay visible in raw mode)
    const side=(t.identity&&t.identity.team_side)||t.team, isRef=side==='ref';
    const col=isRef?'#cbd5e1':teamColor(side), ok=identityShownAt(t,fi);
    if(trails){rx.strokeStyle=col;rx.globalAlpha=isRef?0.24:0.35;rx.lineWidth=1.5;rx.beginPath();let s=false;
      for(let k=Math.max(0,i-15);k<=i;k++){const g=t.byFi[D.frame_indices[k]];if(!g){s=false;continue;}const X=px(g[1]),Y=py(g[2]);if(!s){rx.moveTo(X,Y);s=true;}else rx.lineTo(X,Y);}
      rx.stroke();rx.globalAlpha=1;}
    const X=px(f[1]),Y=py(f[2]);
    if(showOwnerHalo&&trackMatchesOwner(t,own)){
      rx.save();rx.strokeStyle='#ffd84d';rx.lineWidth=2.8;rx.globalAlpha=.92;rx.beginPath();rx.arc(X,Y,12,0,Math.PI*2);rx.stroke();
      rx.strokeStyle='rgba(255,216,77,.28)';rx.lineWidth=5;rx.beginPath();rx.arc(X,Y,15,0,Math.PI*2);rx.stroke();rx.restore();
    }
    if(selectedTrackId!=null&&t.id===selectedTrackId){
      rx.save();rx.strokeStyle='#ffffff';rx.lineWidth=2.5;rx.beginPath();rx.arc(X,Y,11,0,Math.PI*2);rx.stroke();rx.restore();
    }
    if(isRef){
      drawRefDot(rx,X,Y,7,!!f[5]);
    }else{
      rx.beginPath();rx.arc(X,Y,6,0,7);
      if(f[5]){rx.strokeStyle=col;rx.lineWidth=2;rx.stroke();}else{rx.fillStyle=col;rx.fill();}
    }
    if(f[6]){rx.strokeStyle='#ffd23f';rx.lineWidth=2;rx.beginPath();rx.arc(X,Y,10,0,7);rx.stroke();}
    if(showVel&&(f[3]||f[4])){rx.strokeStyle=col;rx.globalAlpha=isRef?0.45:0.7;rx.beginPath();rx.moveTo(X,Y);rx.lineTo(X+f[3]*((rc.width-32)/D.rink.length)*0.35,Y+f[4]*((rc.height-32)/D.rink.width)*0.35);rx.stroke();rx.globalAlpha=1;}
    const isSel=selectedTrackId!=null&&t.id===selectedTrackId;
    const hideRefNum=isRef&&!isSel&&!document.body.classList.contains('show-dev');
    if((showNames||isSel)&&!hideRefNum){
      const txt=ok?label(t):(isRef?('ref #'+t.id):('#'+t.id));
      rx.save();rx.strokeStyle='rgba(8,20,28,.86)';rx.lineWidth=3;rx.lineJoin='round';rx.strokeText(txt,X+8,Y-7);
      rx.fillStyle=ok?'#e6ebf2':'#8a94a5';rx.fillText(txt,X+8,Y-7);rx.restore();
    }
  }
}
function nfmt(v,d=2){return v==null?'-':Number(v).toFixed(d);}
function esc(v){return String(v==null?'-':v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');}
function updateFrameStats(fi){
  const c=D.camera_by_frame[fi]||{};
  const state=c.smoothed?(c.interpolated?'smoothed/interpolated':'smoothed solve'):'raw solve';
  document.getElementById('frame_stats').textContent=`camera ${state} | gate ${c.gate?'PASS':'OUT'} (raw ${c.gate_raw?'PASS':'OUT'}) | fov ${nfmt(c.fov,2)} deg | chamfer ${nfmt(c.chamfer,2)} px | prior delta ${nfmt(c.prior_dev,2)} px | feature groups ${c.num_features??0} | ${c.solve_mode||'-'}`;
}
function inspectBox(b){
  selectedBox=b;const t=b&&b.t!=null?byId[b.t]:null,id=t&&t.identity,c=D.camera_by_frame[actualFi]||{};
  const probs=t&&t.clf&&t.clf.probs;
  let cropHtml = '';
  if(cropPredictions){
    const boxes=D.by_frame[actualFi]||[];
    const idx=boxes.indexOf(b);
    if(idx!==-1 && idx < cropPredictions.length){
      const pred=cropPredictions[idx];
      cropHtml = `<div class="card" style="border-left-color:#f026d3"><b>One-shot crop model</b><code>sweater #${pred.number} @ ${nfmt(pred.conf,3)}<br>team ${esc(pred.team)} @ ${nfmt(pred.team_conf,3)}<br>top3:<br>${pred.top3.map(p=>`#${p[0]} (${nfmt(p[1],3)})`).join('<br>')}</code></div>`;
    }
  }
  document.getElementById('inspector').innerHTML=`
    <div class="card"><b>Track + identity</b><code>track ${esc(b.t)}<br>${esc(id&&id.name)} ${id&&id.sweater!=null?'#'+id.sweater:''}<br>team ${esc((id&&id.team_side)||(t&&t.team))}<br>assign ${nfmt(id&&id.assign_confidence,3)} | coverage ${nfmt(id&&id.join_coverage,3)} | purity ${nfmt(id&&id.join_purity,3)}</code></div>
    <div class="card"><b>Person detector</b><code>confidence ${nfmt(b.conf,3)}<br>bbox ${b.b.map(v=>nfmt(v,1)).join(', ')}</code></div>
    <div class="card"><b>Team + non-player</b><code>team ${esc(b.team)} @ ${nfmt(b.team_conf,3)}<br>raw detection ${esc(b.clf)}<br>pooled track ${esc(t&&t.clf&&t.clf.pred)}<br>H/A/ref/not ${probs?probs.map(v=>nfmt(v,3)).join(' / '):'-'}</code></div>
    <div class="card"><b>XY crop model</b><code>source ${esc(b.xy_source)}<br>raw foot ${nfmt(b.u,1)}, ${nfmt(b.v,1)}<br>model ${nfmt(b.um,1)}, ${nfmt(b.vm,1)}<br>sigma ${b.sigma?b.sigma.map(v=>nfmt(v,1)).join(' x '):'-'} px<br>raw rink ${nfmt(b.xf,1)}, ${nfmt(b.yf,1)}<br>model rink ${nfmt(b.x,1)}, ${nfmt(b.y,1)}</code></div>
    <div class="card"><b>Camera at frame ${actualFi}</b><code>${c.smoothed?'smoothed':'raw'}${c.interpolated?' + interpolated':''}${c.trust?` | trust: ${c.trust}`:''}<br>gate ${c.gate?'PASS':'OUT'} | raw ${c.gate_raw?'PASS':'OUT'}<br>fov ${nfmt(c.fov,2)} deg | roll ${nfmt(c.roll,2)} deg<br>target ${c.target?c.target.map(v=>nfmt(v,1)).join(', '):'-'}<br>chamfer ${nfmt(c.chamfer,2)} px</code></div>
    ${cropHtml}`;
  drawBoxes(actualFi);
}
bc.addEventListener('click',event=>{
  if(!D||actualFi==null)return;const r=bc.getBoundingClientRect(),x=(event.clientX-r.left)*bc.width/r.width,y=(event.clientY-r.top)*bc.height/r.height;
  const hits=(D.by_frame[actualFi]||[]).filter(b=>x>=b.b[0]&&x<=b.b[2]&&y>=b.b[1]&&y<=b.b[3]).sort((a,b)=>(a.b[2]-a.b[0])*(a.b[3]-a.b[1])-(b.b[2]-b.b[0])*(b.b[3]-b.b[1]));
  if(hits.length){selectedTrackId=hits[0].t!=null?hits[0].t:null;inspectBox(hits[0]);drawRink(actualFi,+scrub.value);}
});
function inspectTrack(t,fi){
  if(!t||!D)return;
  selectedTrackId=t.id;selectedBox=null;
  const f=t.byFi[fi],id=t.identity,own=D.ownership_by_frame&&D.ownership_by_frame[fi],c=D.camera_by_frame[fi]||{};
  const xFt=f?((f[1]-1200)/12):null,yFt=f?((510-f[2])/12):null;
  const vxFt=f&&f[3]!=null?(f[3]/12):null,vyFt=f&&f[4]!=null?(-f[4]/12):null;
  const spdFt=(vxFt!=null&&vyFt!=null)?Math.hypot(vxFt,vyFt):null;
  const spdMph=spdFt!=null?(spdFt*0.681818):null;
  const isOwner=trackMatchesOwner(t,own);
  const side=(id&&id.team_side)||t.team;
  const teams=(bundleOverview&&bundleOverview.teams)||{};
  const teamTag=side==='ref'?'Official':((teams[side]&&teams[side].abbrev)||side||'-');
  const posStr=id&&id.position?` (${esc(id.position)})`:'';
  const clk=D.clock_by_frame&&D.clock_by_frame[fi];
  const displayName=id&&id.name?id.name:(side==='ref'?'Official':'Track #'+t.id);
  document.getElementById('inspector').innerHTML=`
    <div class="card"><b>${side==='ref'?'Official':'Player'}</b><code>${esc(displayName)} ${id&&id.sweater!=null?'#'+id.sweater:''}${posStr}<br>role ${esc(teamTag)} · track #${esc(t.id)}<br>assign ${nfmt(id&&id.assign_confidence,3)} | cov ${nfmt(id&&id.join_coverage,2)} | pur ${nfmt(id&&id.join_purity,2)}</code></div>
    <div class="card"><b>Ice position (NHL ft)</b><code>x ${nfmt(xFt,1)} ft · y ${nfmt(yFt,1)} ft<br>speed ${spdFt!=null?`${spdFt.toFixed(1)} ft/s (${spdMph.toFixed(1)} mph)`:'-'}<br>state ${f?(f[5]?'interpolated':'observed'):'off-frame'}${f&&f[6]?' · ambiguous':''}</code></div>
    <div class="card"><b>Possession at frame ${fi}</b><code>${own&&own.owner_name?`${esc(own.owner_name)} (${Math.round((own.owner_prob||0)*100)}%)`:'none'}${isOwner?' · <b>CARRIER</b>':''}<br>control ${own&&own.control_name?`${esc(own.control_name)} (${Math.round((own.control_prob||0)*100)}%)`:'-'}<br>turnover risk ${own&&own.turnover_prob!=null?Math.round(own.turnover_prob*100)+'%':'-'}</code></div>
    <div class="card"><b>Game clock &amp; camera</b><code>${clk?`P${clk.period??'?'} ${clk.clock||'--:--'}`:'frame '+fi}<br>camera ${c.gate?'valid':'out'} · fov ${nfmt(c.fov,1)} deg<br>frames in segment: ${t.frames.length}</code></div>`;
}
rc.addEventListener('click',event=>{
  if(!D||!D.frame_indices||!D.frame_indices.length)return;
  const fi=actualFi??D.frame_indices[+scrub.value];
  const r=rc.getBoundingClientRect(),x=(event.clientX-r.left)*rc.width/r.width,y=(event.clientY-r.top)*rc.height/r.height;
  let best=null,bestD=22;
  for(const t of D.tracks){
    if(nonPlayer(t))continue;
    const f=t.byFi[fi];if(!f)continue;
    const d=Math.hypot(px(f[1])-x,py(f[2])-y);
    if(d<bestD){bestD=d;best=t;}
  }
  if(best){inspectTrack(best,fi);drawRink(fi,+scrub.value);}
  else if(selectedTrackId!=null){selectedTrackId=null;drawRink(fi,+scrub.value);}
});
function initBundleOverview(ov){
  bundleOverview=ov;
  document.body.classList.add('bundle-mode');
  document.body.classList.toggle('no-video',!ov.has_video);
  const home=(ov.teams&&ov.teams.home&&ov.teams.home.abbrev)||'HOME';
  const away=(ov.teams&&ov.teams.away&&ov.teams.away.abbrev)||'AWAY';
  document.getElementById('bundle_matchup_pills').innerHTML=
    `<span class="team-pill away"><i style="color:#5b8dff">●</i> ${esc(away)}</span><span style="color:#7e91a6;font-size:12px">@</span><span class="team-pill home"><i style="color:#ff5b5b">●</i> ${esc(home)}</span>`;
  document.getElementById('bundle_meta_pill').textContent=
    `Game ${ov.game_id}${ov.schema_version?' · schema '+ov.schema_version:''}${ov.has_video?' · with video':' · rink-only'}`;
  const warnEl=document.getElementById('bundle_warn_banner');
  if(ov.video_warning){warnEl.textContent='Video warning: '+ov.video_warning;warnEl.hidden=false;}else{warnEl.hidden=true;}
  renderBundleMetrics(ov);
  renderEventChips(ov);
  renderEventList();
  if(D&&actualFi!=null){updateBundleFrameUI(actualFi);drawRink(actualFi,+scrub.value);}
}
function fmtMinSec(sec){
  if(sec==null||!Number.isFinite(Number(sec)))return '-';
  const s=Math.max(0,Math.round(Number(sec)));
  return `${Math.floor(s/60)}:${String(s%60).padStart(2,'0')}`;
}
function renderBundleMetrics(ov){
  const el=document.getElementById('bundle_metrics_bar');
  const m=ov.metrics||{},cov=ov.coverage||{},cnt=ov.counts||{};
  const home=(ov.teams&&ov.teams.home&&ov.teams.home.abbrev)||'HOME';
  const away=(ov.teams&&ov.teams.away&&ov.teams.away.abbrev)||'AWAY';
  const cards=[];
  const zt=m.zone_time&&m.zone_time.team_view;
  if(zt){
    const h=zt.home||{},a=zt.away||{};
    const hOz=h.offensive_sec??h.oz_sec,hNz=h.neutral_sec??h.nz_sec,hDz=h.defensive_sec??h.dz_sec;
    const aOz=a.offensive_sec??a.oz_sec,aNz=a.neutral_sec??a.nz_sec,aDz=a.defensive_sec??a.dz_sec;
    cards.push(`<div class="metric-card"><b>Zone Time (OZ / NZ / DZ)</b>
      <div class="metric-row"><span>${esc(away)}</span><span>${fmtMinSec(aOz)} / ${fmtMinSec(aNz)} / ${fmtMinSec(aDz)}</span></div>
      <div class="metric-row"><span>${esc(home)}</span><span>${fmtMinSec(hOz)} / ${fmtMinSec(hNz)} / ${fmtMinSec(hDz)}</span></div></div>`);
  }
  const pos=m.possession&&m.possession.team_stats;
  if(pos){
    const h=pos.home||pos[home]||{},a=pos.away||pos[away]||{};
    const hs=h.controlled_s??h.controlled_sec,as=a.controlled_s??a.controlled_sec;
    const tot=(Number(hs)||0)+(Number(as)||0);
    const hp=tot>0?` (${Math.round(100*Number(hs||0)/tot)}%)`:'';
    const ap=tot>0?` (${Math.round(100*Number(as||0)/tot)}%)`:'';
    cards.push(`<div class="metric-card"><b>Controlled Possession</b>
      <div class="metric-row"><span>${esc(away)}</span><span>${fmtMinSec(as)}${ap}</span></div>
      <div class="metric-row"><span>${esc(home)}</span><span>${fmtMinSec(hs)}${hp}</span></div></div>`);
  }
  const sumDict=d=>d&&typeof d==='object'?(d.total!=null?d.total:Object.values(d).reduce((s,v)=>s+(Number(v)||0),0)):null;
  const ent=m.zone_entries&&m.zone_entries.by_team_5v5,ex=m.zone_exits&&m.zone_exits.by_team_5v5;
  if(ent||ex){
    const entH=sumDict(ent&&(ent[home]||ent.home)),entA=sumDict(ent&&(ent[away]||ent.away));
    const exH=sumDict(ex&&(ex[home]||ex.home)),exA=sumDict(ex&&(ex[away]||ex.away));
    cards.push(`<div class="metric-card"><b>5v5 Entries / Exits</b>
      <div class="metric-row"><span>${esc(away)}</span><span>${entA??'-'} entries · ${exA??'-'} exits</span></div>
      <div class="metric-row"><span>${esc(home)}</span><span>${entH??'-'} entries · ${exH??'-'} exits</span></div></div>`);
  }
  cards.push(`<div class="metric-card"><b>Bundle Events &amp; Coverage</b>
    <div class="metric-row"><span>Goals / Shots</span><span>${cnt.goal||0} / ${(cnt.goal||0)+(cnt.shot||0)}${cov.shots!=null?' ('+cov.shots_covered+'/'+cov.shots+' tracked)':''}</span></div>
    <div class="metric-row"><span>Passes / Turnovers</span><span>${cnt.pass||0} / ${cnt.turnover||0}</span></div>
    <div class="metric-row"><span>Entries / Exits</span><span>${cnt.zone_entry||0} / ${cnt.zone_exit||0}</span></div></div>`);
  const topPlayers=((m.possession&&m.possession.players)||[]).filter(p=>p&&p.controlled_s!=null&&!p.goalie)
    .slice().sort((a,b)=>Number(b.controlled_s)-Number(a.controlled_s)).slice(0,3);
  if(topPlayers.length){
    cards.push(`<div class="metric-card"><b>Top Possession Leaders</b>${topPlayers.map(p=>
      `<div class="metric-row"><span>#${esc(p.sweater)} ${esc(p.name)}</span><span>${fmtMinSec(p.controlled_s)}</span></div>`).join('')}</div>`);
  }
  el.innerHTML=cards.join('');
}
const EV_CATS=[
  ['all','All'],['goal','Goals'],['shot','Shots'],['pass','Passes'],
  ['zone_entry','Entries'],['zone_exit','Exits'],['turnover','Turnovers']
];
const EV_BADGE={goal:'GOAL',shot:'SHOT',pass:'PASS',zone_entry:'ENTRY',zone_exit:'EXIT',turnover:'TO'};
function renderEventChips(ov){
  const cnt=ov.counts||{},total=(ov.events||[]).length;
  const host=document.getElementById('event_chips');
  host.innerHTML=EV_CATS.map(([k,lbl])=>{
    const n=k==='all'?total:(cnt[k]||0);
    if(k!=='all'&&n===0)return '';
    return `<button type="button" class="ev-chip${eventCat===k?' active':''}" data-cat="${k}">${lbl} (${n})</button>`;
  }).join('');
  host.querySelectorAll('.ev-chip').forEach(btn=>{
    btn.onclick=()=>{eventCat=btn.dataset.cat;renderEventChips(bundleOverview);renderEventList();};
  });
}
function renderEventList(){
  const list=document.getElementById('event_list');
  if(!bundleOverview){list.innerHTML='<div class="ev-empty">No game events in this bundle.</div>';return;}
  const q=(document.getElementById('event_search').value||'').trim().toLowerCase();
  const notableOnly=document.getElementById('event_notable_only').checked;
  filteredEvents=(bundleOverview.events||[]).filter(ev=>{
    if(eventCat!=='all'&&ev.category!==eventCat)return false;
    if(notableOnly&&!ev.highlight)return false;
    if(q){
      const hay=`${ev.title||''} ${ev.subtitle||''} ${ev.team_abbrev||''} p${ev.period??''} ${ev.clock||''}`.toLowerCase();
      if(!hay.includes(q))return false;
    }
    return true;
  });
  document.getElementById('event_count_label').textContent=`${filteredEvents.length} shown`;
  if(!filteredEvents.length){list.innerHTML='<div class="ev-empty">No matching events.</div>';return;}
  const cap=400,slice=filteredEvents.slice(0,cap);
  list.innerHTML=slice.map((ev,idx)=>{
    const teamTag=ev.team_abbrev?`<span style="color:${teamColor(ev.team_side)};font-weight:700">${esc(ev.team_abbrev)}</span> `:'';
    const act=ev.id===activeEventId?' active':'';
    return `<div class="ev-item${act}" data-idx="${idx}"><div class="ev-time">P${ev.period??'?'} ${esc(ev.clock||'--:--')}<br>seg ${ev.segment}</div><div class="ev-main"><div class="ev-title"><span class="ev-badge ${ev.category}">${EV_BADGE[ev.category]||ev.category}</span>${teamTag}${esc(ev.title)}</div>${ev.subtitle?`<div class="ev-sub">${esc(ev.subtitle)}</div>`:''}</div></div>`;
  }).join('')+(filteredEvents.length>cap?`<div class="ev-empty">Showing first ${cap} of ${filteredEvents.length} — filter or search to narrow.</div>`:'');
  list.querySelectorAll('.ev-item').forEach(el=>{
    el.onclick=()=>{const ev=filteredEvents[+el.dataset.idx];if(ev)jumpToEvent(ev);};
  });
}
function jumpToEvent(ev){
  if(!ev)return;
  activeEventId=ev.id;
  const targetFi=ev.fi!=null?Number(ev.fi):null;
  if(D&&Number(D.segment)===Number(ev.segment)&&D.frame_indices&&D.frame_indices.length){
    const idx=targetFi!=null?nearestIndex(targetFi):0;
    scrub.value=idx;show(idx,true);
  }else{
    segSel.value=String(ev.segment);
    loadSeg(Number(ev.segment),targetFi);
  }
  highlightActiveEventRow();
}
function highlightActiveEventRow(){
  const items=document.querySelectorAll('#event_list .ev-item');
  items.forEach(el=>{
    const ev=filteredEvents[+el.dataset.idx];
    const isAct=!!(ev&&ev.id===activeEventId);
    el.classList.toggle('active',isAct);
  });
}
function updateBundleFrameUI(fi){
  if(!D)return;
  if(document.body.classList.contains('bundle-mode')){
    const clk=D.clock_by_frame&&D.clock_by_frame[fi];
    const p=clk&&clk.period!=null?clk.period:(segs.find(s=>Number(s.segment)===Number(D.segment))||{}).period;
    document.getElementById('bundle_clock').textContent=`P${p??'-'} ${(clk&&clk.clock)||'--:--'}`;
    const own=D.ownership_by_frame&&D.ownership_by_frame[fi];
    const pill=document.getElementById('owner_pill');
    if(own&&own.owner_name&&own.owner_prob!=null&&own.owner_prob>=0.4){
      const side=own.owner_team||'';
      pill.className='owner-pill'+(side?' '+side:'');
      const toTag=(own.turnover_prob!=null&&own.turnover_prob>=0.5)?` · TO ${Math.round(own.turnover_prob*100)}%`:'';
      pill.textContent=`Possession: ${own.owner_name} (${Math.round(own.owner_prob*100)}%)${toTag}`;
    }else{
      pill.className='owner-pill';
      pill.textContent='Possession: loose / none';
    }
  }
  if(selectedTrackId!=null&&byId[selectedTrackId]){inspectTrack(byId[selectedTrackId],fi);}
}
function clearHrnet(){
  if(hrnetTimer){clearTimeout(hrnetTimer);hrnetTimer=null;}
  if(segCachedTimer){clearTimeout(segCachedTimer);segCachedTimer=null;}
  segOverlayToken++;
  segPlaybackGeneration++;segPlaybackCache.clear();segPlaybackPending.clear();segPlaybackQueue=[];
  hrnetFrame=null;segOverlay.style.display='none';segOverlay.removeAttribute('src');delete segOverlay.dataset.frame;
  const legend=document.getElementById('feature_legend');if(legend)legend.innerHTML='';
  const status=document.getElementById('model_status');if(status)status.textContent='cached layers ready';
}
function fmtDuration(seconds){
  if(seconds==null||!Number.isFinite(seconds))return '-';
  seconds=Math.max(0,Math.round(seconds));
  if(seconds<60)return seconds+'s';
  const minutes=Math.floor(seconds/60),rest=seconds%60;
  return minutes<60?`${minutes}m ${rest}s`:`${Math.floor(minutes/60)}h ${minutes%60}m`;
}
function drawSegCache(status){
  const canvas=document.getElementById('seg_cache_bar'),ctx=canvas.getContext('2d'),coverage=status.coverage||[];
  ctx.clearRect(0,0,canvas.width,canvas.height);ctx.fillStyle='#1b2330';ctx.fillRect(0,0,canvas.width,canvas.height);
  for(let i=0;i<coverage.length;i++){
    const x0=Math.floor(i*canvas.width/coverage.length),x1=Math.ceil((i+1)*canvas.width/coverage.length);
    const value=Math.max(0,Math.min(1,Number(coverage[i])||0));
    ctx.fillStyle=`rgba(57,240,140,${0.18+0.82*value})`;ctx.fillRect(x0,0,Math.max(1,x1-x0),canvas.height);
  }
  if(status.playhead!=null&&D&&D.frame_indices&&D.frame_indices.length){
    const i=nearestIndex(status.playhead),x=Math.round(i*canvas.width/Math.max(1,D.frame_indices.length-1));
    ctx.fillStyle='#ffd23f';ctx.fillRect(Math.max(0,x-1),0,3,canvas.height);
  }
  const state=status.enabled?'running':'off',rate=status.rate_fps?` · ${status.rate_fps} frames/s`:'',eta=status.eta_sec!=null?` · ETA ${fmtDuration(status.eta_sec)}`:'';
  const errors=status.errors?` · ${status.errors} errors (toggle to retry)`:'';
  document.getElementById('seg_cache_status').textContent=`${state} · ${status.cached}/${status.frame_count} cached · ${status.workers} workers · ${status.inflight} in flight${rate}${eta}${errors}`;
}
async function pollSegmentationStatus(){
  if(D&&!document.body.classList.contains('no-video')){
    const segment=D.segment;
    try{const res=await fetch(`/segmentation-status?seg=${segment}&variant=solve`);if(res.ok&&D&&D.segment===segment)drawSegCache(await res.json());}catch(_error){}
  }
  segStatusTimer=setTimeout(pollSegmentationStatus,1000);
}
async function setSegmentationEnabled(enabled){
  if(!D)return;
  const segment=D.segment,fi=actualFi??D.frame_indices[0];
  document.getElementById('seg_cache_status').textContent=enabled?'starting workers...':'stopping after in-flight frames...';
  try{
    const res=await fetch(`/segmentation-control?enabled=${enabled?1:0}&seg=${segment}&variant=solve&i=${fi}`);
    if(!res.ok)throw new Error(await res.text());
    if(D&&D.segment===segment)drawSegCache(await res.json());
  }catch(error){document.getElementById('seg_cache_status').textContent='cache error: '+error.message;}
  if(enabled)scheduleHrnet();
}
function steerSegmentation(){
  if(segSteerTimer||!D||actualFi==null||!document.getElementById('seg_view').checked)return;
  segSteerTimer=setTimeout(()=>{
    segSteerTimer=null;if(!D||actualFi==null||!document.getElementById('seg_view').checked)return;
    fetch(`/segmentation-playhead?seg=${D.segment}&variant=solve&i=${actualFi}`).catch(()=>{});
  },100);
}
function trimSegPlaybackCache(){
  while(segPlaybackCache.size>SEG_PLAYBACK_CACHE_CAP){
    const oldest=segPlaybackCache.keys().next().value;
    if(oldest===actualFi){const keep=segPlaybackCache.get(oldest);segPlaybackCache.delete(oldest);segPlaybackCache.set(oldest,keep);continue;}
    segPlaybackCache.delete(oldest);
  }
}
function renderSegPlaybackFrame(fi,i=nearestIndex(fi)){
  if(!D||!document.getElementById('seg_view').checked)return;
  const cached=segPlaybackCache.get(fi);
  if(cached&&cached.complete&&cached.naturalWidth){
    segPlaybackCache.delete(fi);segPlaybackCache.set(fi,cached);
    segOverlay.onload=null;segOverlay.src=cached.src;segOverlay.style.opacity=Number(document.getElementById('seg_opacity').value)/100;
    segOverlay.style.display='block';segOverlay.dataset.frame=String(fi);hrnetFrame=fi;
  }else{
    segOverlay.style.display='none';delete segOverlay.dataset.frame;hrnetFrame=null;
  }
  queueSegPlaybackFrame(fi,true);
  for(let offset=1;offset<=SEG_PLAYBACK_AHEAD&&i+offset<D.frame_indices.length;offset++)queueSegPlaybackFrame(D.frame_indices[i+offset],false);
}
function queueSegPlaybackFrame(fi,priority){
  if(!D||segPlaybackCache.has(fi)||segPlaybackPending.has(fi))return;
  const existing=segPlaybackQueue.indexOf(fi);
  if(existing>=0){if(priority){segPlaybackQueue.splice(existing,1);segPlaybackQueue.unshift(fi);}return;}
  if(priority)segPlaybackQueue.unshift(fi);else segPlaybackQueue.push(fi);
  pumpSegPlaybackQueue();
}
function pumpSegPlaybackQueue(){
  while(D&&segPlaybackActive<SEG_PLAYBACK_LOADERS&&segPlaybackQueue.length){
    const fi=segPlaybackQueue.shift();if(segPlaybackCache.has(fi)||segPlaybackPending.has(fi))continue;
    const generation=segPlaybackGeneration,segment=D.segment,img=new Image();
    segPlaybackPending.add(fi);segPlaybackActive++;img.decoding='async';
    const done=success=>{
      if(generation===segPlaybackGeneration)segPlaybackPending.delete(fi);
      segPlaybackActive=Math.max(0,segPlaybackActive-1);
      if(success&&generation===segPlaybackGeneration&&D&&D.segment===segment){
        segPlaybackCache.set(fi,img);trimSegPlaybackCache();
        if(actualFi===fi&&document.getElementById('seg_view').checked)renderSegPlaybackFrame(fi);
      }
      pumpSegPlaybackQueue();
    };
    img.onload=()=>done(true);img.onerror=()=>done(false);
    img.src=`/hrnet-cached-image?seg=${segment}&i=${fi}&variant=solve`;
  }
}
function showHrnetMeta(m,fi,variant){
  if(!D||D.segment!==m.segment||actualFi!==fi||!document.getElementById('seg_view').checked)return;
  const token=++segOverlayToken;hrnetFrame=fi;
  segOverlay.onload=()=>{if(token===segOverlayToken&&hrnetFrame===fi&&document.getElementById('seg_view').checked){segOverlay.style.display='block';segOverlay.dataset.frame=String(fi);}};
  segOverlay.src=m.overlay_url;segOverlay.style.opacity=Number(document.getElementById('seg_opacity').value)/100;
  document.getElementById('feature_legend').innerHTML=m.features.map(f=>`<span><i class="swatch" style="background:${FEATURECOL[f.name]||'#ccc'}"></i>${f.name.replaceAll('_',' ')} ${Number(f.coverage*100).toFixed(2)}%</span>`).join('');
  const checkpoint=m.checkpoint.split(/[\\/]/).slice(-2,-1)[0];document.getElementById('model_status').textContent=`${variant==='solve'?'solve HRNet':'HRNet v2'} | ${m.channels}ch | ${m.inference_ms}ms | ${checkpoint} | frame ${fi}`;
}
async function showCachedHrnet(fi){
  if(!D||!document.getElementById('seg_view').checked)return false;
  const segment=D.segment;
  try{
    const res=await fetch(`/hrnet-cached?seg=${segment}&i=${fi}&variant=solve`);
    if(res.status===204)return false;if(!res.ok)throw new Error(await res.text());
    const meta=await res.json();if(D&&D.segment===segment&&actualFi===fi)showHrnetMeta(meta,fi,'solve');return true;
  }catch(_error){return false;}
}
function scheduleHrnet(){
  if(hrnetTimer)clearTimeout(hrnetTimer);
  if(!D||actualFi==null||!document.getElementById('seg_view').checked)return;
  steerSegmentation();
  renderSegPlaybackFrame(actualFi);
  if(!video.paused){if(segCachedTimer){clearTimeout(segCachedTimer);segCachedTimer=null;}return;}
  if(segCachedTimer)clearTimeout(segCachedTimer);
  segCachedTimer=setTimeout(()=>{segCachedTimer=null;if(actualFi!=null)showCachedHrnet(actualFi);},0);
  const fi=actualFi;hrnetTimer=setTimeout(()=>{hrnetTimer=null;if(actualFi===fi&&video.paused)runHrnet('solve');},250);
}
function clearPuckResults(){
  const panel=document.getElementById('puck_results');panel.hidden=true;
  document.getElementById('puck_results_grid').innerHTML='';
}
function renderPuckResults(result){
  const peaks=result&&result.peaks||[],minimum=puckOverlayMinScore();
  const visible=peaks.filter(p=>Number(p.score||0)>=minimum).length;
  document.getElementById('puck_results_title').textContent=`Puck __PUCK_VERSION__ · frame ${result.frame_index} · all ${peaks.length} peaks`;
  document.getElementById('puck_results_note').textContent=`overlay showing ${visible}`;
  document.getElementById('puck_results_grid').innerHTML=peaks.map((p,index)=>{
    const score=Number(p.score||0),rink=p.x==null?'no camera XY':`${Number(p.x).toFixed(1)}, ${Number(p.y).toFixed(1)} in${p.on_ice===false?' · off ice':''}`;
    return `<div class="puck-result ${score<0.1?'below':''}"><b>#${p.rank||index+1}</b><div class="puck-score"><i style="width:${Math.min(100,score*100)}%"></i><b>${score.toFixed(5)}</b></div><span>px ${Number(p.u).toFixed(1)}, ${Number(p.v).toFixed(1)} · ${rink}</span></div>`;
  }).join('');
  document.getElementById('puck_results').hidden=false;
}
async function runPuckModel(){
  if(!D||actualFi==null)return;
  const button=document.getElementById('run_puck_model'),segment=D.segment,fi=actualFi;
  video.pause();button.disabled=true;document.getElementById('model_status').textContent=`running puck __PUCK_VERSION__ on frame ${fi}...`;
  try{
    const res=await fetch(`/puck-model?seg=${segment}&i=${fi}`);if(!res.ok)throw new Error(await res.text());
    const result=await res.json();
    if(!D||D.segment!==segment||actualFi!==fi){document.getElementById('model_status').textContent=`puck result ready for frame ${fi}`;return;}
    puckPredictions=result;document.getElementById('puck_dets_view').checked=true;renderPuckResults(result);
    document.getElementById('model_status').textContent=`puck __PUCK_VERSION__ completed · ${result.peaks.length} peaks`;
    drawBoxes(fi);drawRink(fi,+scrub.value);
  }catch(error){document.getElementById('model_status').textContent='puck model error: '+error.message;}
  finally{button.disabled=false;}
}
async function copyLocation(){
  if(!D)return;
  const fi=actualFi??D.frame_indices[+scrub.value],clip=D.clip_id||(segs.find(s=>Number(s.segment)===Number(D.segment))||{}).clip_id||String(D.segment);
  const value=`${clip} frame ${fi}`,button=document.getElementById('copy_location');
  let copied=false;
  try{if(navigator.clipboard){await navigator.clipboard.writeText(value);copied=true;}}catch(_error){}
  if(!copied){
    const area=document.createElement('textarea');area.value=value;area.style.position='fixed';area.style.opacity='0';document.body.appendChild(area);area.select();
    copied=document.execCommand('copy');area.remove();
  }
  const original='Copy clip + frame';button.textContent=copied?'Copied!':'Copy failed';setTimeout(()=>{button.textContent=original;},1200);
}
async function runCropModel(){
  if(!D||actualFi==null)return;
  const button=document.getElementById('run_crop_model');
  button.disabled=true;
  document.getElementById('model_status').textContent=`running crop model on frame ${actualFi}...`;
  try{
    const res=await fetch(`/crop-model?seg=${D.segment}&i=${actualFi}`);
    if(!res.ok)throw new Error(await res.text());
    cropPredictions=await res.json();
    document.getElementById('model_status').textContent=`crop model completed for frame ${actualFi}`;
    drawBoxes(actualFi);
    if(selectedBox){
      const boxes=D.by_frame[actualFi]||[];
      const idx=boxes.indexOf(selectedBox);
      if(idx!==-1)inspectBox(selectedBox);
    }
  }catch(error){document.getElementById('model_status').textContent='crop model error: '+error.message;}
  finally{button.disabled=false;}
}
async function runHrnet(variant){
  if(!D||actualFi==null||hrnetBusy)return;if(hrnetTimer){clearTimeout(hrnetTimer);hrnetTimer=null;}hrnetBusy=true;video.pause();const fi=actualFi,segment=D.segment;
  const buttons=[document.getElementById('hrnet_solve'),document.getElementById('hrnet_v2')];buttons.forEach(b=>b.disabled=true);
  document.getElementById('model_status').textContent=`running ${variant==='solve'?'solve HRNet':'HRNet v2'} on frame ${fi}...`;
  try{
    const res=await fetch(`/hrnet?seg=${segment}&i=${fi}&variant=${variant}`);if(!res.ok)throw new Error(await res.text());const m=await res.json();
    if(!D||D.segment!==segment||actualFi!==fi){document.getElementById('model_status').textContent=`result cached for frame ${fi}`;return;}
    showHrnetMeta(m,fi,variant);
  }catch(error){document.getElementById('model_status').textContent='HRNet error: '+error.message;}
  finally{hrnetBusy=false;buttons.forEach(b=>b.disabled=false);}
}
function nearestIndex(fi){
  let lo=0,hi=D.frame_indices.length;
  while(lo<hi){const mid=(lo+hi)>>1;if(D.frame_indices[mid]<fi)lo=mid+1;else hi=mid;}
  if(lo<=0)return 0;if(lo>=D.frame_indices.length)return D.frame_indices.length-1;
  return fi-D.frame_indices[lo-1]<=D.frame_indices[lo]-fi?lo-1:lo;
}
function syncPresentedFrame(mediaTime,timeKind='pts'){
  if(!D||!V)return;
  // 'pts' times (requestVideoFrameCallback) are the presented frame's LEFT
  // edge: round() absorbs container rounding. 'interval' times (currentTime
  // after our center-seek, or the playback clock) lie strictly inside the
  // frame's span: floor() is the correct containment semantics - round()
  // would push a center time to the NEXT frame.
  const t=(mediaTime-V.media_start_sec)*V.output_fps;
  const outputFrame=Math.max(0,timeKind==='pts'?Math.round(t):Math.floor(t+1e-6));
  const sourceFrame=V.first_frame+outputFrame*V.stride;
  const i=nearestIndex(sourceFrame),fi=D.frame_indices[i];
  if(pendingSeekI!=null){
    if(i!==pendingSeekI)return;   // stale pre-seek frame: do not fight the scrub
    pendingSeekI=null;
  }
  if(actualFi!==fi){cropPredictions=null;puckPredictions=null;clearPuckResults();}
  actualFi=fi; scrub.value=i;
  if(hrnetFrame!=null&&hrnetFrame!==fi)segOverlay.style.display='none';
  document.getElementById('tlabel').textContent=frameTimeLabel(fi);
  updateFrameStats(fi);updateBundleFrameUI(fi);drawBoxes(fi); drawRink(fi,i);scheduleHrnet();
}
function videoFrameLoop(_now,metadata){
  syncPresentedFrame(metadata.mediaTime);
  video.requestVideoFrameCallback(videoFrameLoop);
}
if('requestVideoFrameCallback' in video)video.requestVideoFrameCallback(videoFrameLoop);
else video.addEventListener('timeupdate',()=>syncPresentedFrame(video.currentTime,'interval'));
// A seek can land on a slightly different presentable frame than requested
// (frame-exact transcode boundaries); reconcile rather than staying pended.
video.addEventListener('seeked',()=>{pendingSeekI=null;syncPresentedFrame(video.currentTime,'interval');});
video.addEventListener('play',()=>{pendingSeekI=null;});
// loadSeg tears the media element down, which resets playbackRate to 1, so the
// chosen speed is re-applied for every clip rather than silently snapping back
const speedSel=document.getElementById('speed');
function applySpeed(){video.playbackRate=Number(speedSel.value)||1;}
speedSel.onchange=applySpeed;
video.addEventListener('loadedmetadata',()=>{
  video.loop=true; video.currentTime=V?V.media_start_sec:0;
  applySpeed();
  videoStatus.className='ready';
  if(pendingJumpFi!=null&&D&&D.frame_indices&&D.frame_indices.length){
    const i=nearestIndex(pendingJumpFi);pendingJumpFi=null;scrub.value=i;show(i,true);
  }else if(deepLinkPending&&D&&String(D.segment)===String(deepLink.seg)){
    deepLinkPending=false;
    const fi=deepLink.fi!=null?+deepLink.fi:(deepLink.t!=null?Math.round(+deepLink.t*D.fps):null);
    if(fi!=null){const i=nearestIndex(fi);scrub.value=i;show(i,true);}
  }
});
video.addEventListener('error',()=>{
  if(!video.getAttribute('src'))return;
  const code=video.error?video.error.code:'?';
  videoStatus.className='';
  videoStatus.textContent='Video load error (code '+code+'): '+video.getAttribute('src');
});
video.addEventListener('play',()=>{document.getElementById('play').textContent='Pause';});
video.addEventListener('pause',()=>{document.getElementById('play').textContent='Play';scheduleHrnet();});
// Without a recording (a bundle opened alone) the rink steps at the sampled frame rate,
// paced by animation frames (there is no video clock to follow).
let plainRun=null;
function togglePlain(){const btn=document.getElementById('play');
  if(plainRun){cancelAnimationFrame(plainRun.id);plainRun=null;btn.textContent='Play';return;}
  if(!D)return;const fps=(D.fps&&D.stride)?D.fps/D.stride:15;btn.textContent='Pause';
  plainRun={t0:performance.now(),start:+scrub.value,id:0};
  const step=now=>{if(!plainRun)return;
    const k=plainRun.start+Math.floor((now-plainRun.t0)/1000*fps*(Number(speedSel.value)||1));
    if(k>=+scrub.max){scrub.value=scrub.max;show(+scrub.value,true);togglePlain();return;}
    if(k!==+scrub.value){scrub.value=k;show(k,true);}
    plainRun.id=requestAnimationFrame(step);};
  plainRun.id=requestAnimationFrame(step);}
document.getElementById('play').onclick=()=>{if(!V){togglePlain();return;}if(video.paused)video.play();else video.pause();};
document.getElementById('copy_location').onclick=copyLocation;
scrub.oninput=()=>{if(plainRun)togglePlain();video.pause();show(+scrub.value,true);};
for(const id of ['trails','puck_trail','puck_view','prior_view','puck_dets_view','vel','clfview','tracks_view','dets_view','xy_view','camera_view','puck_owner_view','events_overlay_view','crossings_overlay_view','puck_height_view','names_view'])document.getElementById(id).onchange=()=>show(+scrub.value,false);
document.getElementById('puck_conf_filter').onchange=()=>{if(puckPredictions)renderPuckResults(puckPredictions);show(+scrub.value,false);};
document.getElementById('bundle_dev_toggle').onclick=()=>{
  const on=document.body.classList.toggle('show-dev');
  document.getElementById('bundle_dev_toggle').textContent=on?'Hide dev tools':'Dev tools';
};
document.getElementById('toggle_bundle_stats').onclick=()=>{document.body.classList.toggle('show-stats');};
document.getElementById('toggle_event_panel').onclick=()=>{document.body.classList.toggle('hide-events');};
document.getElementById('event_search').oninput=renderEventList;
document.getElementById('event_notable_only').onchange=renderEventList;
document.addEventListener('keydown',e=>{
  const tag=(e.target&&e.target.tagName)||'';
  if(tag==='INPUT'||tag==='SELECT'||tag==='TEXTAREA')return;
  if(e.code==='Space'){e.preventDefault();document.getElementById('play').click();}
  else if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
    if(!D||!D.frame_indices||!D.frame_indices.length)return;
    e.preventDefault();if(plainRun)togglePlain();video.pause();
    const step=(e.shiftKey?15:1)*(e.key==='ArrowRight'?1:-1);
    const next=Math.max(0,Math.min(+scrub.max,+scrub.value+step));
    scrub.value=next;show(next,true);
  }else if((e.key==='['||e.key===']')&&filteredEvents.length){
    e.preventDefault();
    const cur=filteredEvents.findIndex(ev=>ev.id===activeEventId);
    const next=e.key===']'?(cur<0?0:(cur+1)%filteredEvents.length):(cur<=0?filteredEvents.length-1:cur-1);
    jumpToEvent(filteredEvents[next]);
  }
});
document.getElementById('seg_view').onchange=event=>{if(event.target.checked)setSegmentationEnabled(true);else{setSegmentationEnabled(false);clearHrnet();}};
document.getElementById('hrnet_solve').onclick=()=>{document.getElementById('seg_view').checked=true;setSegmentationEnabled(true);runHrnet('solve');};
document.getElementById('hrnet_v2').onclick=()=>{document.getElementById('seg_view').checked=true;setSegmentationEnabled(true);runHrnet('v2');};
document.getElementById('run_crop_model').onclick=runCropModel;
document.getElementById('run_puck_model').onclick=runPuckModel;
document.getElementById('hrnet_clear').onclick=()=>{document.getElementById('seg_view').checked=false;setSegmentationEnabled(false);clearHrnet();};
document.getElementById('seg_opacity').oninput=event=>{segOverlay.style.opacity=Number(event.target.value)/100;};
pollSegmentationStatus();
__EXT_SCRIPT__
</script></body></html>"""


class _MultiGamePool:
    """Thread-safe LRU cache of loaded full-game viewers for ``--multi`` mode."""

    def __init__(
        self,
        base_directory: str | Path,
        *,
        hrnet_v2_model: str | None = None,
        puck_model: str = str(PRODUCTION_PUCK_CHECKPOINT),
        seg_workers: int = 1,
        seg_cache_frames: int = 1000,
        fast_seek: bool = False,
        camera_dir: str | None = None,
        inferred_min_prob: float | None = None,
        max_games: int = 3,
    ) -> None:
        self.base_directory = str(base_directory)
        self.hrnet_v2_model = hrnet_v2_model
        self.puck_model = puck_model
        self.seg_workers = seg_workers
        self.seg_cache_frames = seg_cache_frames
        self.fast_seek = fast_seek
        self.camera_dir = camera_dir
        self.inferred_min_prob = inferred_min_prob
        self.max_games = max(1, int(max_games))
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, tuple[type, _SegmentationPrefetcher]] = OrderedDict()
        self._crop_runner = _CropModelRunner(Path(self.base_directory))
        self._puck_runner = _PuckModelRunner(self.puck_model)

    def available_games(self) -> list[dict[str, object]]:
        base = Path(self.base_directory)
        found: list[dict[str, object]] = []
        if not base.exists():
            return found
        for season_dir in sorted(base.iterdir(), reverse=True):
            name = season_dir.name
            if not (season_dir.is_dir() and len(name) == 9 and name[4] == "-" and name[:4].isdigit()):
                continue
            groot = season_dir / "fullseason" / "intermediate" / "identity" / "games"
            if not groot.is_dir():
                continue
            for gdir in sorted(groot.iterdir(), reverse=True):
                if not (gdir.is_dir() and len(gdir.name) == 10 and gdir.name.isdigit()):
                    continue
                tdir = gdir / "tracks"
                if tdir.is_dir() and any(tdir.glob("*_seg*.tracks.json")):
                    found.append({"game_id": gdir.name, "season": name})
        return found

    def handler_for(self, game_id: str):
        if not (len(game_id) == 10 and game_id.isdigit()):
            raise KeyError(f"invalid game id {game_id!r}")
        with self._lock:
            entry = self._cache.get(game_id)
            if entry is not None:
                self._cache.move_to_end(game_id)
                return entry[0]
        season = int(game_id[:4])
        gt = GameTracks(
            game_id,
            season,
            self.base_directory,
            camera_dir=self.camera_dir,
            inferred_min_prob=self.inferred_min_prob,
        )
        first_data = gt.segment_data(sorted(gt.seg_paths)[0])
        proxies = _VideoProxyCache(gt, fast_seek=self.fast_seek)
        hrnet_model = self.hrnet_v2_model
        if not hrnet_model:
            from deephockeyvision.rink.feature_seg import production_checkpoint

            candidate = Path(production_checkpoint(season, self.base_directory))
            if not candidate.exists() and first_data:
                solve_checkpoint = first_data.get("models", {}).get("hrnet_solve")
                if solve_checkpoint:
                    sibling = Path(solve_checkpoint).parent.parent / "hrnet_w18_v2_9ch" / "best.pt"
                    if sibling.exists():
                        candidate = sibling
            hrnet_model = str(candidate)
        hrnet = _HrnetFrameCache(gt, hrnet_model)
        segmentation = _SegmentationPrefetcher(
            gt, hrnet, workers=self.seg_workers, cache_cap=self.seg_cache_frames
        )
        handler_cls = _make_handler(
            gt,
            proxies,
            hrnet,
            segmentation,
            self._crop_runner,
            self._puck_runner,
            base_prefix=f"/game/{game_id}",
        )
        evicted: list[_SegmentationPrefetcher] = []
        with self._lock:
            if game_id in self._cache:
                segmentation.close()
                self._cache.move_to_end(game_id)
                return self._cache[game_id][0]
            self._cache[game_id] = (handler_cls, segmentation)
            while len(self._cache) > self.max_games:
                _, (_, old_seg) = self._cache.popitem(last=False)
                evicted.append(old_seg)
        for old_seg in evicted:
            old_seg.close()
        return handler_cls

    def close(self) -> None:
        with self._lock:
            items = list(self._cache.values())
            self._cache.clear()
        for _, seg in items:
            seg.close()


def _make_multi_handler(pool: _MultiGamePool):
    class MultiHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _dispatch(self, method: str) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/" and method == "GET":
                games = pool.available_games()
                items = "".join(
                    f'<li><a href="/game/{g["game_id"]}/">{g["game_id"]}</a> <span>({g["season"]})</span></li>'
                    for g in games
                )
                body = (
                    "<!DOCTYPE html><html><head><meta charset='utf-8'>"
                    "<title>Production Track Viewer</title>"
                    "<style>body{font-family:system-ui,sans-serif;background:#0b1020;color:#e5e7eb;"
                    "margin:24px auto;max-width:720px;padding:0 16px}a{color:#60a5fa;text-decoration:none}"
                    "a:hover{text-decoration:underline}li{margin:6px 0}span{color:#94a3b8;font-size:.9em}</style>"
                    f"</head><body><h1>Processed Games ({len(games)})</h1><ul>{items}</ul></body></html>"
                ).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/games" and method == "GET":
                body = json.dumps(pool.available_games()).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            parts = path.split("/", 3)
            if len(parts) >= 3 and parts[1] == "game" and parts[2]:
                game_id = parts[2]
                if len(parts) == 3:
                    loc = f"/game/{game_id}/" + (f"?{parsed.query}" if parsed.query else "")
                    self.send_response(HTTPStatus.FOUND)
                    self.send_header("Location", loc)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                subpath = "/" + parts[3]
                try:
                    delegate_cls = pool.handler_for(game_id)
                except Exception as exc:  # noqa: BLE001
                    msg = f"game {game_id} unavailable: {exc}".encode("utf-8")
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(msg)))
                    self.end_headers()
                    if method == "GET":
                        self.wfile.write(msg)
                    return
                saved = self.path
                self.path = subpath + (f"?{parsed.query}" if parsed.query else "")
                try:
                    fn = delegate_cls.do_GET if method == "GET" else delegate_cls.do_HEAD
                    self._serve_file = delegate_cls._serve_file.__get__(self, MultiHandler)
                    self._send = delegate_cls._send.__get__(self, MultiHandler)
                    fn(self)
                finally:
                    self.path = saved
                return
            self.send_response(HTTPStatus.NOT_FOUND)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", "9")
            self.end_headers()
            if method == "GET":
                self.wfile.write(b"not found")

        def do_GET(self):
            self._dispatch("GET")

        def do_HEAD(self):
            self._dispatch("HEAD")

    return MultiHandler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Production track viewer: full games or output bundles.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--game", help="Full-game id under identity/games/<game>/tracks.")
    source.add_argument("--multi", action="store_true",
                        help="Serve all processed full games under /game/<game_id>/ with an LRU cache.")
    source.add_argument("--bundle",
                        help="An output bundle (bundle.export): a run folder, or a game folder (its newest run).")
    parser.add_argument("--video", default=None,
                        help="[bundle] The recording the bundle was made from; without it only the rink is drawn.")
    parser.add_argument(
        "--inferred-min-prob",
        type=float,
        default=None,
        help="Show only inferred puck points at or above this confidence. Default: "
             "the source's own recommended cut (a bundle records one).",
    )
    parser.add_argument(
        "--camera-dir",
        default=None,
        help="[full game] Substitute per-frame camera/gate/trust fields from "
             "this camera artifact dir (e.g. camera_smoothed_trust_v001) — "
             "rink overlay + camera card reflect it; baked player XY does not.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address; use 0.0.0.0 for local-network access.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--fast-seek", action="store_true",
                        help="Build segment video proxies with a keyframe "
                             "INPUT seek instead of exact frame-number "
                             "selection from frame 0. First view of a "
                             "late full-game segment drops from minutes of "
                             "decode to seconds, but overlay/frame alignment "
                             "is APPROXIMATE (typically within ~3 source "
                             "frames — the exact bias the 2026-08-11 fix "
                             "removed). Event eyeballing only; never "
                             "frame-grade puck QA. Cached separately from "
                             "exact proxies.")
    parser.add_argument("--season-start", type=int, default=t_config.DEFAULT_SEASON_START)
    parser.add_argument("--base-directory", default=str(t_config.DEFAULT_BASE_DIRECTORY))
    parser.add_argument("--hrnet-v2-model", default=None, help="Current 9-channel HRNet; default: production checkpoint.")
    parser.add_argument(
        "--puck-model",
        default=str(PRODUCTION_PUCK_CHECKPOINT),
        help=(
            "Puck checkpoint for the current-frame inspection button; "
            f"defaults to production {PRODUCTION_PUCK_VERSION}."
        ),
    )
    parser.add_argument(
        "--seg-workers",
        type=int,
        default=2,
        help="Background HRNet segmentation worker processes (default: 2; GPU-memory bound).",
    )
    parser.add_argument(
        "--seg-cache-frames",
        type=int,
        default=2000,
        help="Maximum complete segmentation frames retained in the temporary viewer cache.",
    )
    from deephockeyvision.visualization import viewer_extensions

    extensions = viewer_extensions.load()
    for ext in extensions:  # an extension may add a source and its options
        hook = getattr(ext, "add_arguments", None)
        if hook:
            hook(parser, source)
    args = parser.parse_args(argv)

    if args.multi:
        pool = _MultiGamePool(
            args.base_directory,
            hrnet_v2_model=args.hrnet_v2_model,
            puck_model=args.puck_model,
            seg_workers=args.seg_workers,
            seg_cache_frames=args.seg_cache_frames,
            fast_seek=args.fast_seek,
            camera_dir=args.camera_dir,
            inferred_min_prob=args.inferred_min_prob,
        )
        server = ThreadingHTTPServer((args.host, args.port), _make_multi_handler(pool))
        display_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
        print(
            f"[game_viewer] multi-game mode: {len(pool.available_games())} games · "
            f"bind={args.host} open=http://{display_host}:{args.port}/  (Ctrl-C to stop)",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pool.close()
        return 0

    if args.game:
        gt = GameTracks(
            args.game,
            args.season_start,
            args.base_directory,
            camera_dir=args.camera_dir,
            inferred_min_prob=args.inferred_min_prob,
        )
    elif args.bundle:
        from deephockeyvision.visualization.bundle_source import BundleTracks

        gt = BundleTracks(args.bundle, args.video, inferred_min_prob=args.inferred_min_prob)
        if gt.video_warning:
            print(f"[game_viewer] WARNING: {gt.video_warning}", flush=True)
    else:
        gt = next((made for made in (getattr(ext, "make_source", lambda *_: None)(args, parser)
                                     for ext in extensions) if made is not None), None)
        if gt is None:
            parser.error("give --game or --bundle")
    first_data = gt.segment_data(sorted(gt.seg_paths)[0])  # warm video_path/frame_size
    proxies = _VideoProxyCache(gt, fast_seek=args.fast_seek)
    if args.fast_seek:
        print("[game_viewer] FAST-SEEK proxies: frame alignment approximate "
              "(~3 source frames); not for frame-grade puck QA", flush=True)
    if not args.hrnet_v2_model:
        from deephockeyvision.rink.feature_seg import production_checkpoint

        candidate = Path(production_checkpoint(args.season_start, args.base_directory))
        # The 2025 game artifact deliberately used the validated 2024-trained
        # models. There is no duplicated 2025 checkpoint tree, so resolve v2
        # beside the exact solve checkpoint recorded in the payload.
        if not candidate.exists() and first_data:
            solve_checkpoint = first_data.get("models", {}).get("hrnet_solve")
            if solve_checkpoint:
                sibling = Path(solve_checkpoint).parent.parent / "hrnet_w18_v2_9ch" / "best.pt"
                if sibling.exists():
                    candidate = sibling
        args.hrnet_v2_model = str(candidate)
    hrnet = _HrnetFrameCache(gt, args.hrnet_v2_model)
    segmentation = _SegmentationPrefetcher(
        gt,
        hrnet,
        workers=args.seg_workers,
        cache_cap=args.seg_cache_frames,
    )
    crop_runner = _CropModelRunner(Path(args.base_directory))
    puck_runner = _PuckModelRunner(args.puck_model)
    print(f"[game_viewer] {gt.game_id}: {len(gt.seg_paths)} segments, first_video={gt.video_path}", flush=True)
    print(
        f"[game_viewer] segmentation: {segmentation.workers} workers, "
        f"cache cap {segmentation.cache_cap} frames (starts only when enabled)",
        flush=True,
    )
    server = ThreadingHTTPServer(
        (args.host, args.port),
        _make_handler(gt, proxies, hrnet, segmentation, crop_runner, puck_runner),
    )
    display_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    print(f"[game_viewer] bind={args.host} open=http://{display_host}:{args.port}/  (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        segmentation.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
