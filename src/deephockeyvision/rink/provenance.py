"""Content-based provenance for production camera artifacts.

Paths and directory names are descriptive, not identity: a checkpoint can be
replaced in place and a resumable run can otherwise keep using the old output.
These helpers stamp the inputs that materially define a camera artifact and
provide a stable fingerprint for downstream stages to pin.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


CAMERA_PIPELINE_CONTRACT = "rink_batch_camera_v2"
# v2 (2026-11-15): the smoother core's corrected backward gain. v1
# cameras are the previous generation; production builders refuse them.
CAMERA_SMOOTHER_CONTRACT = "camera_smooth_p1_v2"
CAMERA_SOLVE_COMPONENT_CONTRACT = "camera_solve_component_v2"
CAMERA_PLAYERS_COMPONENT_CONTRACT = "camera_players_component_v2"
CAMERA_XY_COMPONENT_CONTRACT = "camera_xy_component_v1"
DEFAULT_EVIDENCE_CONTRACT = "rink_camera_evidence_v1"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Source files edited without any change in behaviour: their hash now -> the
# hash they had before, so fingerprints that pin them, and the stored products
# recorded under those fingerprints, stay current. An entry is added only when
# the edit is proven behaviour-free (comments and docstrings only, checked by
# comparing the code with docstrings blanked; or a move checked by rerunning
# the stages). Any later edit changes the hash and falls out of this table.
SOURCE_SHA256_EQUIVALENTS: dict[str, str] = {
    # tracking/camera_trust.py: hashes itself through source_sha256 now
    "d7c69a311f0e02c43ce21968297fdfc059d117c1b28d6c30a2009edbb2958b7d":
        "2bbdda896b039a487853af6e77579a031bf9cf974fdc8cbe8b370b8ffe769371",
    # tracking/camera_trust.py: comments and docstrings reworded for the public release
    "d4be20c723526ebd7f5b8281685c6ad660674c2246d40424c33bfd0eed735fd9":
        "2bbdda896b039a487853af6e77579a031bf9cf974fdc8cbe8b370b8ffe769371",
    # detection/gpu_preprocess.py: comments and docstrings reworded for the public release
    "7a059d0e873057f1b384bf13ebdf1addf6fff384148b7412f4c3edd6915eda65":
        "486fbe70db43b852f44d846b2a888c0ae6ee5d0b8653e5967099711846f3fd81",
    # detection/gpu_preprocess.py: preprocessing moved into inputs(); each image made contiguous on an
    # Apple GPU only (its resize misread every image after the first in a batch). CUDA output identical
    # (80 frames, 769 boxes, byte-equal); the CPU runs the same operations. No MPS product is kept.
    "c2f16ad574e791a9d6bcb13986d8c6ef04a7cc166505baca953decc764deb765":
        "486fbe70db43b852f44d846b2a888c0ae6ee5d0b8653e5967099711846f3fd81",
    # possession/decoder.py: private clip loading moved out, neutral names; outputs identical (public release)
    "faa38d332131ee275c7a35e77f3170e2aa76de1a3c57bfc76dfbaf1987feac96":
        "278ef5a9a3c227ee7d692bb059953dc85cee0bea1c274a8bcca66bdfe65fd4a6",
    # possession/heuristic.py: private clip loading moved out, neutral names; outputs identical (public release)
    "a1596188989fbe139cac3a8678d822b17eb7eb19399088ed54c46d98448b44cd":
        "c3d63d6e113bb2c7fac40bb99cfae971f1de82485e29bc198f0ebb44c354b138",
    # possession/gapfill.py: private clip loading moved out, neutral names; outputs identical (public release)
    "1aa27eccfb71bdf40b6215daa6269834bf934e022411e384175f3efd53417489":
        "798f3238fc7f033a266222e14086f9cebacae1d3a03e6d9891025d475af62519",
    # possession/config.py: private clip loading moved out, neutral names; outputs identical (public release)
    "8bf08ddaae03bfcd654ce703356096b85239a1406e6d95ffe4f4923c9cc5868d":
        "955ed9e8c6cce466f7edbfc5b6c829f6bebaae0b85f40179e4a63f75da18db56",
    # possession/occupancy_who.py: private clip loading moved out, neutral names; outputs identical (public release)
    "973fae307bcffc6398eed76ef20bc1040eebbb7f401a12fa5666a7d05a786a61":
        "6599e15fe512312b7657ce06035e4401e3b90d274ad28023d77e33b8f87b3daa",
    # possession/motion_control.py: private clip loading moved out, neutral names; outputs identical (public release)
    "229acf5d6bb887944f5695f1f711248cd914acd20885d45df0417e8140d4485c":
        "419ea3091fdb73c1c7b03ad4a01823a986337bf7b386cea8d672881e9033c1a3",
    # possession/decoder.py: skips a hashed file an inference-only install lacks (same output here)
    "06c1382ab42ace4a443c7e1a18f6129d778b1cfa1240cab4f15d42ee88e30fe9":
        "278ef5a9a3c227ee7d692bb059953dc85cee0bea1c274a8bcca66bdfe65fd4a6",
    # possession/decoder.py: hashes its sources through source_sha256 now
    "053112e650036fc0d506e962286032f61d7ecbf86c3f77d6931feff27f1a0190":
        "6468414a03747488899f280d9883e97a87efd6e8b28c165097abd33a85b7f954",
}


def source_sha256(path: str | Path) -> str:
    """sha256 identifying a Python source file's code, the same on every machine.

    The bytes are read with Unix line endings (checkouts differ: this machine
    may convert to CRLF, others do not) and with the package name as it was
    before the rename from ``hockeyvision`` to ``deephockeyvision``
    (2026-11-26). Fingerprints that pin code by hashing it (the person
    detector's adapter, camera trust, the possession decoder) would otherwise
    change with every import line, and every stored product built on identical
    code would look stale. Any other edit still changes the hash.
    """
    data = (Path(path).read_bytes().replace(b"\r\n", b"\n")
            .replace(b"deephockeyvision", b"hockeyvision"))
    digest = hashlib.sha256(data).hexdigest()
    return SOURCE_SHA256_EQUIVALENTS.get(digest, digest)


def _json_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def stamp(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a copy with a self-verifying canonical JSON fingerprint."""
    out = dict(payload)
    out.pop("fingerprint", None)
    out["fingerprint"] = _json_sha256(out)
    return out


def is_valid_stamp(payload: object) -> bool:
    if not isinstance(payload, dict) or not payload.get("fingerprint"):
        return False
    unsigned = dict(payload)
    fingerprint = str(unsigned.pop("fingerprint"))
    return fingerprint == _json_sha256(unsigned)


def file_reference(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    source = Path(path)
    return {
        "path": str(source),
        "sha256": sha256_file(source) if source.is_file() else None,
    }


def detector_reference(model):
    from deephockeyvision.detection.person_detector import model_reference
    return model_reference(str(model))


def camera_pipeline_provenance(
    *,
    feature_seg_checkpoint: str | Path,
    stride: int,
    bundle_frames: int,
    window_mode: str,
    max_frames: int | None,
    yolo_model: str | Path,
    team_classify: bool,
    team_model: str | Path | None,
    xy_model: str | Path | None,
    arena_centers_enabled: bool,
    chunk_frames: int = 0,
    evidence_topology: str = "local",
    evidence_contract: str = DEFAULT_EVIDENCE_CONTRACT,
    evidence_config_fingerprint: str | None = None,
) -> dict[str, Any]:
    settings = {
        "stride": int(stride),
        "bundle_frames": int(bundle_frames),
        "window_mode": str(window_mode),
        "max_frames": max_frames,
        "yolo_model": detector_reference(yolo_model),
        "team_classify": bool(team_classify),
        "team_model": file_reference(team_model) if team_classify else None,
        "xy_model": file_reference(xy_model),
        "arena_centers_enabled": bool(arena_centers_enabled),
        "evidence": {
            "contract": str(evidence_contract),
            "topology": str(evidence_topology),
            "config_fingerprint": evidence_config_fingerprint,
        },
    }
    # Only stamped when chunked solving is ON, so every sequential artifact's
    # fingerprint stays bit-identical to pre-chunking builds.
    if chunk_frames and chunk_frames > 1:
        settings["chunk_frames"] = int(chunk_frames)
    return stamp(
        {
            "contract": CAMERA_PIPELINE_CONTRACT,
            "feature_seg": file_reference(feature_seg_checkpoint),
            "settings": settings,
        }
    )


def camera_component_fingerprints(
    *,
    feature_seg_checkpoint: str | Path,
    stride: int,
    bundle_frames: int,
    window_mode: str,
    max_frames: int | None,
    yolo_model: str | Path,
    team_classify: bool,
    team_model: str | Path | None,
    xy_model: str | Path | None,
    arena_centers_enabled: bool,
    chunk_frames: int = 0,
    evidence_topology: str = "local",
    evidence_contract: str = DEFAULT_EVIDENCE_CONTRACT,
    evidence_config_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Per-component fingerprints so consumers can rebuild ONLY what changed.

    Version 2 records the evidence topology/config.  That deliberately
    invalidates v1 artifacts when production adopts the shared actor: even a
    topology-only change must not silently mix generations in one directory.
    Partition:

    * ``solve`` — everything the camera geometry depends on (feature-seg
      checkpoint, solve settings, arena centres). Puck consumers pin THIS:
      they read camera geometry, never player enrichments.
    * ``players`` — detection/team fields (YOLO + team model).
    * ``xy`` — the player-XY refinement enrichment (``u_model``/``v_model``/
      ``sigma_px`` + the model-point projection). A change here is
      enrichable in place: no re-solve, no re-detection.
    """
    solve_settings = {
        "stride": int(stride),
        "bundle_frames": int(bundle_frames),
        "window_mode": str(window_mode),
        "max_frames": max_frames,
        "arena_centers_enabled": bool(arena_centers_enabled),
        "evidence": {
            "contract": str(evidence_contract),
            "topology": str(evidence_topology),
            "config_fingerprint": evidence_config_fingerprint,
        },
    }
    if chunk_frames and chunk_frames > 1:  # absent for sequential runs (bit-identical stamps)
        solve_settings["chunk_frames"] = int(chunk_frames)
    return {
        "solve": stamp(
            {
                "contract": CAMERA_SOLVE_COMPONENT_CONTRACT,
                "feature_seg": file_reference(feature_seg_checkpoint),
                "settings": solve_settings,
            }
        ),
        "players": stamp(
            {
                "contract": CAMERA_PLAYERS_COMPONENT_CONTRACT,
                "yolo_model": detector_reference(yolo_model),
                "team_classify": bool(team_classify),
                "team_model": file_reference(team_model) if team_classify else None,
                "evidence": {
                    "contract": str(evidence_contract),
                    "topology": str(evidence_topology),
                    "config_fingerprint": evidence_config_fingerprint,
                },
            }
        ),
        "xy": stamp(
            {
                "contract": CAMERA_XY_COMPONENT_CONTRACT,
                "xy_model": file_reference(xy_model),
            }
        ),
    }


def camera_smoother_provenance(
    *,
    source_camera_fingerprint: str,
    config: dict[str, Any],
    game_lock: bool,
    game_lock_members: list[str],
) -> dict[str, Any]:
    from deephockeyvision.tracking.robust_smoother import backward_gain

    payload = {
        "contract": CAMERA_SMOOTHER_CONTRACT,
        "source_camera_fingerprint": str(source_camera_fingerprint),
        "config": config,
        "game_lock": bool(game_lock),
        "game_lock_members": sorted(str(member) for member in game_lock_members),
        # The backward gain decides the generation, so it is part of
        # the fingerprint every consumer pins.
        "rts_backward_gain": backward_gain(),
    }
    return stamp(payload)


def camera_output_fingerprint(payload: dict[str, Any]) -> str | None:
    """Fingerprint consumers must pin: smoother when present, else raw camera."""
    smoother = (payload.get("camera_smooth") or {}).get("provenance")
    if is_valid_stamp(smoother):
        return str(smoother["fingerprint"])
    raw = payload.get("camera_provenance")
    if is_valid_stamp(raw):
        return str(raw["fingerprint"])
    return None
