"""Shared, truth-free production possession decoder and checkpoint contract.

Goal-clip emission, evaluation and full-game assembly call this implementation.
The heuristic decoder itself is unchanged.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from deephockeyvision.model_registry import models_dir
from deephockeyvision.possession.heuristic import V0, attach_teams, clip_stream
from deephockeyvision.rink.provenance import source_sha256

GAPFILL_CKPT_DIR = models_dir() / "possession"


def load_gapfill(checkpoint_dir: Path = GAPFILL_CKPT_DIR):
    """The v001 gap-filler, read from plain arrays (``.npz``; no pickle).
    The ``.joblib`` beside it is the training output; ``tree_ensemble``
    converted it with bit-identical probabilities."""
    from deephockeyvision.tree_ensemble import load_one
    from deephockeyvision.possession.gapfill_model import CONFIRM_MARGIN, CONFIRM_THETA, FEATURES

    path = checkpoint_dir / "gapfill_v001.npz"
    meta = json.loads((checkpoint_dir / "gapfill_v001.json").read_text(encoding="utf-8"))
    if (meta["decoder_spec_sha"] != V0.sha() or meta["features"] != FEATURES
            or meta["theta"] != CONFIRM_THETA or meta["margin"] != CONFIRM_MARGIN):
        raise ValueError("Gap-filler checkpoint is incompatible with the production decoder")
    meta = {**meta, "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return load_one(path), meta


def load_gapfill_map(checkpoint_dir: Path = GAPFILL_CKPT_DIR):
    """The map-aware gap-filler (v002), PRODUCTION since 2026-11-16:
    v001's features plus what the occupancy map says about
    each candidate. It was trained on streams that already carry the
    ``occupancy_who`` rule's samples, so it is valid only on frames assembled
    with that rule at the same operating point; segments without maps keep
    v001. Read from plain arrays like v001."""
    from deephockeyvision.tree_ensemble import load_one
    from deephockeyvision.possession.gapfill_model import CONFIRM_MARGIN, CONFIRM_THETA, FEATURES_V2
    from deephockeyvision.possession.occupancy_who import WHO_V1

    path = checkpoint_dir / "gapfill_v002.npz"
    meta = json.loads((checkpoint_dir / "gapfill_v002.json").read_text(encoding="utf-8"))
    if (meta["decoder_spec_sha"] != V0.sha() or meta["features"] != FEATURES_V2
            or meta["theta"] != CONFIRM_THETA or meta["margin"] != CONFIRM_MARGIN
            or meta["who_rule"] != WHO_V1.manifest()):
        raise ValueError("Map-aware gap-filler checkpoint is incompatible with the production decoder or who rule")
    meta = {**meta, "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return load_one(path), meta


def provenance(gapfill_meta: dict | None, *, motion_control: bool = False,
               occupancy_who: dict | None = None) -> dict:
    root = Path(__file__).parent
    files = ("decoder.py", "heuristic.py", "gapfill.py", "config.py")
    if occupancy_who is not None:
        files += ("occupancy_who.py",)
    result = {
        "algo": "heuristic_v0_gapfill_production" if gapfill_meta else "heuristic_v0_production",
        "config_sha": V0.sha(),
        "gapfill": gapfill_meta,
        # gapfill.py holds training code and is absent from an inference-only install
        "source_sha256": {name: source_sha256(root / name) for name in files if (root / name).exists()},
    }
    if occupancy_who is not None:
        # tracker-silent frames carry puck samples from the occupancy maps
        result["occupancy_who"] = occupancy_who
    if motion_control:
        from deephockeyvision.possession.motion_control import MOTION_V1
        result["algo"] += "_motion_experimental"
        result["motion_control"] = {**MOTION_V1.manifest(), "config_sha": MOTION_V1.sha()}
        result["source_sha256"]["motion_control.py"] = source_sha256(root / "motion_control.py")
    return result


def decode_segment(frames: list[dict], goalies: frozenset[str], *, gapfill_model=None,
                   motion_control: bool = False, gapfill_map_model=None) -> dict:
    """Decode without truth; fill counts count retained frames after the dwell guard.

    ``gapfill_map_model`` (v002) replaces ``gapfill_model`` on a segment whose
    frames carry occupancy-map blocks; a segment without them is filled by
    ``gapfill_model`` exactly as before.
    """
    blocked = {i for i, f in enumerate(frames) if f.get("camera_trust") == "non_broadcast"}
    if blocked:
        # Do not let stale entity samples become evidence for either decoder.
        frames = [{**f, "entities": []} if i in blocked else f
                  for i, f in enumerate(frames)]
    pred = attach_teams(clip_stream(frames, spec=V0, goalies=goalies, goal_time=None), frames)
    pred["fill_frames"] = 0
    fill_indices = set()
    use_map = gapfill_map_model is not None and any(f.get("occupancy") for f in frames)
    if use_map:
        gapfill_model = gapfill_map_model
    if gapfill_model is not None and frames:
        from threadpoolctl import threadpool_limits
        from deephockeyvision.possession.gapfill_model import CONFIRM_MARGIN, CONFIRM_THETA, clip_rows, decide, filled_pred

        team_of = {str(e["player_id"]): e["team_abbrev"] for fr in frames
                   for e in fr["entities"] if e.get("type") == "skater"}
        X, _y, meta, _ft = clip_rows(frames, goalies, None, team_of, pred,
                                     **({"map_features": True} if use_map else {}))
        # Tiny per-clip batches otherwise fan out to all OpenMP cores on Windows.
        with threadpool_limits(limits=1):
            decisions = decide(gapfill_model, X, meta, CONFIRM_THETA, CONFIRM_MARGIN)
        filled = filled_pred(pred, decisions, team_of)
        fill_indices = {i for i, (a, b) in enumerate(zip(pred["frames"], filled["frames"]))
                        if a["state"] != b["state"] or a["player_id"] != b["player_id"]}
        filled["fill_frames"] = len(fill_indices)
        filled["gapfill_map"] = bool(use_map)
        pred = filled
    if motion_control:
        from deephockeyvision.possession.motion_control import apply_motion_guard
        guarded = apply_motion_guard(frames, pred, goalies)
        guarded["fill_frames"] = sum(
            (guarded["frames"][i]["state"], guarded["frames"][i]["player_id"])
            == (pred["frames"][i]["state"], pred["frames"][i]["player_id"])
            for i in fill_indices)
        pred = guarded
    if blocked:
        from deephockeyvision.possession.config import UNKNOWN, CONTROLLED, STEP_SEC
        from deephockeyvision.possession.heuristic import _segments

        rows = [{**f, "state": UNKNOWN, "player_id": None, "reason": "puck_dropout"}
                if i in blocked else dict(f) for i, f in enumerate(pred["frames"])]
        states = [(f["t"], f["state"], f["player_id"], f["reason"]) for f in rows]
        occupancy = Counter(f["state"] for f in rows)
        pred = attach_teams({**pred, "frames": rows, "segments": _segments(states),
            "occupancy_s": {k: round(v * STEP_SEC, 2) for k, v in sorted(occupancy.items())},
            "goalie_controlled_s": round(sum(STEP_SEC for f in rows
                if f["state"] == CONTROLLED and f["player_id"] in goalies), 2),
            "fill_frames": sum(i not in blocked and rows[i]["state"] == CONTROLLED
                               for i in fill_indices),
            "camera_blocked_frames": len(blocked),
        }, frames)
    return pred
