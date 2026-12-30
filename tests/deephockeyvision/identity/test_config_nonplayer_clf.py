"""production_nonplayer_clf: training run first, then the repo copy (a worker machine)."""
import pytest

from deephockeyvision.identity import config


def test_training_run_wins_over_repo_copy(tmp_path):
    trained = (tmp_path / "2024-2025" / "fullseason" / "intermediate" / "identity" / "runs"
               / config.PRODUCTION_NONPLAYER_CLF_RUN / "best.pt")
    trained.parent.mkdir(parents=True)
    trained.write_bytes(b"x")
    assert config.production_nonplayer_clf(tmp_path) == trained


def test_repo_copy_when_no_training_run(tmp_path):
    repo_copy = config.packaged_identity_dir() / f"{config.PRODUCTION_NONPLAYER_CLF_RUN}.pt"
    if not repo_copy.is_file():
        pytest.skip("repo copy not checked out")
    assert config.production_nonplayer_clf(tmp_path) == repo_copy
