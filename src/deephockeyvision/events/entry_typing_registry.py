"""The serialized production entry-typing model.

`metrics.puck_entries` emits full-game entry claims with ``type=DK`` because
no typing model was ever serialized — typing only existed inside evaluation
harnesses that fit per fold. This registry holds ONE production artifact.

v002 (2026-08-19, promotion — the mixed-training confirmation
passed all seven bars): the v004 stage models fit once on **season-mixed**
2024-25 + 2025-26 HIGH+MEDIUM candidate-time rows (the diagnostics
isolated the v002-read transfer shrinkage as season distribution shift:
training effect +0.0431 CI-clean on identical rows), on the TRUST
cameras, with the inferred source + corroboration vetoes in detection
and the F_INFERRED typing columns. Detection/row construction go through
the SAME shared helpers as the confirmation runner (`detect_transfer` /
`build_rows` — the old private `_detect_v2` copy is retired), thresholds
from inner game-fold OOF on training rows only, UNKNOWN when a stage is
starved. Consumers resolve the artifact here, never by path.

Train/refresh:  python -m deephockeyvision.events.entry_typing_registry --train
The artifact records its own provenance (recipe, policy, cohort, git, puck
checkpoint) and `load_production_typing` fails closed on a version mismatch.
"""

from __future__ import annotations

import json
from pathlib import Path

from deephockeyvision.model_registry import models_dir  # noqa: E402

_MODELS_DIR = models_dir() / "entries"
PRODUCTION_TYPING_VERSION = "entry_typing_v002"
# Inference reads plain arrays (.npz trees + .json fields; no pickle). The
# .joblib is the training output, converted by `deephockeyvision.tree_ensemble`
# with bit-identical probabilities.
PRODUCTION_TYPING_PATH = _MODELS_DIR / f"{PRODUCTION_TYPING_VERSION}.npz"
PRODUCTION_TYPING_JOBLIB = _MODELS_DIR / f"{PRODUCTION_TYPING_VERSION}.joblib"


def load_production_typing(path: Path | None = None) -> dict:
    """The typing payload: its ``.json`` fields, each stage's ``model`` read
    from the ``.npz`` trees next to it."""
    from deephockeyvision import tree_ensemble

    p = Path(path) if path else PRODUCTION_TYPING_PATH
    payload = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
    models = tree_ensemble.load(p)
    if set(models) != set(payload["stages"]):
        raise ValueError(f"{p}: trees {sorted(models)} != stages {sorted(payload['stages'])}")
    for stage, entry in payload["stages"].items():
        entry["model"] = models[stage]
    if payload.get("version") != PRODUCTION_TYPING_VERSION:
        raise ValueError(
            f"typing artifact version {payload.get('version')!r} != "
            f"{PRODUCTION_TYPING_VERSION!r}")
    return payload


def type_from_features(typing_payload: dict, stage: str,
                       feats: dict | None) -> str:
    """'C' / 'D' / 'DK' — DK whenever evidence or a fitted stage is absent."""
    entry = typing_payload["stages"].get(stage)
    if entry is None or feats is None:
        return "DK"
    cols = entry["features"]
    if not all(k in feats for k in cols):
        return "DK"
    p = float(entry["model"].predict_proba(
        [[float(feats[k]) for k in cols]])[:, 1][0])
    return "D" if p >= entry["threshold"] else "C"
