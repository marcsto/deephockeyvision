"""Compatibility of finished full-game outputs. Never selects weights for inference.

Append a release to the affected stage, keeping previous rows immutable.
The keys are stage versions, independent of model package and schema versions.
An old checkpoint is usable only as part of a listed, coherent model set.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

# In insertion order. Pre-journal games are evaluated against the first row.
# Identity stores run IDs in segment headers. Puck and EntityPuck store digests.
HISTORY = {
    "identity": {
        "1.0.0": ("convnext_tiny_v6_frozen", "number_reader_v2"),
        "1.0.1": ("convnext_tiny_v6_frozen", "number_reader_v2"),  # record weight digests
    },
    "camera": {
        "1.0.0": (),
        # PlayerXY v003 (14-scalar 3D pinhole geometry, flip fix & RT-DETR multi-season model).
        "1.1.0": (),
        # Multi-season 32-arena HRNet-W18 camera pose & segmentation student (DeepHockeyVision-Camera 1.1.0).
        "1.2.0": (),
    },
    "tracks": {
        "1.0.0": (),
        # Shift-aware Stage-3 join, line-change chimera split, high-ev team-conflict override & collapsed-team recovery.
        "1.1.0": (),
        # Retire active tracks exceeding max_coast_sec before association across camera outages.
        "1.2.0": (),
    },
    "puck": {
        "1.0.0": ("fdd054338cf1e02ee3b4db21bc87d2f12f1a6444d10fdeff43d5e566f471498a",),
    },
    "entity_puck": {
        "1.0.0": (
            "655e17b8541296bcdf96e19540f05e42ebecab997bacc98111a3523945c0937c",
            "to_refiner_v001",
            "6e39d2db5ae98ec450af1db4cf9436bc4f353f8efefaf4e5c93a5725a2820e4d",
        ),
        # Retain the optional Traj3D height on full-game retracked frames.
        "1.1.0": (
            "655e17b8541296bcdf96e19540f05e42ebecab997bacc98111a3523945c0937c",
            "to_refiner_v001",
            "6e39d2db5ae98ec450af1db4cf9436bc4f353f8efefaf4e5c93a5725a2820e4d",
        ),
        # Guard 30 Hz entity_retrack off-peak skirt locks, slow blind coast bridges & weak coast tails.
        "1.2.0": (
            "655e17b8541296bcdf96e19540f05e42ebecab997bacc98111a3523945c0937c",
            "to_refiner_v001",
            "6e39d2db5ae98ec450af1db4cf9436bc4f353f8efefaf4e5c93a5725a2820e4d",
        ),
        # Gate dead-clock post-goal, pre-faceoff and stoppage tails in possession, turnovers and segment passes.
        "1.3.0": (
            "655e17b8541296bcdf96e19540f05e42ebecab997bacc98111a3523945c0937c",
            "to_refiner_v001",
            "6e39d2db5ae98ec450af1db4cf9436bc4f353f8efefaf4e5c93a5725a2820e4d",
        ),
        # Enforce single-consumption direct shot-assist credit, second-pass recovery & self-assist veto.
        "1.4.0": (
            "655e17b8541296bcdf96e19540f05e42ebecab997bacc98111a3523945c0937c",
            "to_refiner_v001",
            "6e39d2db5ae98ec450af1db4cf9436bc4f353f8efefaf4e5c93a5725a2820e4d",
        ),
        # Enforce physical crease-zone bounds on exact-frame goalie lookup in game_shots.
        "1.5.0": (
            "655e17b8541296bcdf96e19540f05e42ebecab997bacc98111a3523945c0937c",
            "to_refiner_v001",
            "6e39d2db5ae98ec450af1db4cf9436bc4f353f8efefaf4e5c93a5725a2820e4d",
        ),
    },
    "products": {
        "1.0.0": (),
        # Gate dead-clock post-goal, pre-faceoff and stoppage tails in full-game passes.
        "1.1.0": (),
        # Exclude shootouts from team totals and use goal strength for penalty attribution.
        "1.2.0": (),
    },
}


def current(stage: str) -> str:
    return next(reversed(HISTORY[stage]))


def parts(version: str) -> tuple[int, int, int]:
    if not re.fullmatch(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)", version):
        raise ValueError(f"Invalid stage version {version!r}")
    major, minor, patch = map(int, version.split("."))
    return major, minor, patch


def change(old: str, new: str) -> str:
    a, b = parts(old), parts(new)
    if b <= a:
        raise ValueError(f"Stage version must increase from {old} to {new}")
    return next(kind for kind, x, y in zip(("major", "minor", "patch"), a, b) if y != x)


def validate(targets: dict[str, tuple], history=None) -> None:
    """Check the release manifest against the actual production defaults."""
    history = HISTORY if history is None else history
    if history.keys() != targets.keys():
        raise ValueError("Missing or unknown stage in version history")
    for stage, rows in history.items():
        previous = None
        for version, models in rows.items():
            parts(version)
            if len(models) != len(targets[stage]) or any(
                not isinstance(m, str) or m in ("", "none", "unknown", "no-provenance") for m in models
            ):
                raise ValueError(f"Invalid model identifiers for {stage} {version}")
            if stage in ("puck", "entity_puck") and any(
                not re.fullmatch("[0-9a-f]{64}", value) for value in (models[0], models[-1])
            ):
                raise ValueError(f"Invalid model digest for {stage} {version}")
            if previous and change(previous, version) == "patch" and models != rows[previous]:
                raise ValueError(f"A patch cannot replace {stage} models")
            previous = version
        if not previous or rows[previous] != targets[stage]:
            raise ValueError(f"Record the production {stage} model set in stage_versions.HISTORY")


@dataclass(frozen=True)
class Comparison:
    recorded: str
    target: str
    status: str

    @property
    def usable(self) -> bool:
        return self.status != "STALE"

    @property
    def note(self) -> str:
        return f"{self.recorded} -> {self.target}"


def compare(stage: str, recorded: str | None, actual: tuple = (), target: tuple = ()) -> Comparison:
    """No inferred ranges, downgrade acceptance or mixing individually allowed models."""
    rows = HISTORY[stage]
    latest = current(stage)
    old = next(iter(rows)) if recorded is None else recorded
    state = "STALE"
    if isinstance(old, str) and old in rows:
        if old == latest and actual == target:
            # Preserve exact checks for explicitly supplied targets and test deployments.
            state = "CURRENT"
        elif rows[latest] == target and rows[old] == actual:
            if parts(old)[0] == parts(latest)[0]:
                state = "CURRENT" if parts(old)[:2] == parts(latest)[:2] else "COMPATIBLE"
    return Comparison(str(old), latest, state)
