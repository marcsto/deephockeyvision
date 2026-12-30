"""production_checkpoint: training tree first, then the repo copy (a worker machine)."""
from pathlib import Path

import pytest

from deephockeyvision.rink import feature_seg


def _run_path(base: Path, season: int) -> Path:
    return (base / f"{season}-{season + 1}" / "fullseason" / "intermediate" / "temporal_alignment"
            / "feature_seg_runs" / feature_seg.PRODUCTION_RUN_TAG / "best.pt")


def test_training_tree_wins_over_repo_copy(tmp_path):
    trained = _run_path(tmp_path, 2024)
    trained.parent.mkdir(parents=True)
    trained.write_bytes(b"x")
    assert feature_seg.production_checkpoint(2026, tmp_path) == trained


def test_repo_copy_when_no_training_tree(tmp_path, monkeypatch):
    monkeypatch.delenv("HOCKEYVISION_CAMERA_V3_MULTISEASON", raising=False)
    repo_copy = (Path(feature_seg.__file__).resolve().parents[4] / "data" / "production_models" / "rink"
                 / f"{feature_seg.PRODUCTION_RUN_TAG}.pt")
    if not repo_copy.is_file():
        pytest.skip("repo copy not checked out")
    assert feature_seg.production_checkpoint(2026, tmp_path) == repo_copy
    monkeypatch.setenv("HOCKEYVISION_CAMERA_V3_MULTISEASON", "0")
    rollback_copy = (Path(feature_seg.__file__).resolve().parents[4] / "data" / "production_models" / "rink"
                     / f"{feature_seg.ROLLBACK_RUN_TAG}.pt")
    if rollback_copy.is_file():
        assert feature_seg.production_checkpoint(2026, tmp_path) == rollback_copy
