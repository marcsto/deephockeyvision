"""The production player-XY checkpoint is one file for every season and both orchestrators."""
import pytest

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.playerxy import config as xy_config


def test_every_season_resolves_the_committed_production_checkpoint(tmp_path, monkeypatch):
    monkeypatch.delenv("HOCKEYVISION_PLAYERXY_V003", raising=False)
    default = t_config.DEFAULT_SEASON_START
    resolved = xy_config.production_xy_checkpoint(default, tmp_path)
    assert xy_config.PRODUCTION_XY_VERSION == "v003"
    assert resolved.name == "v003.pt"
    # a per-season path made every other season's goal-clip run fail (2026-11-15): same bytes everywhere
    assert xy_config.production_xy_checkpoint(default + 1, tmp_path) == resolved
    assert xy_config.production_xy_checkpoint(default + 2, tmp_path / "elsewhere") == resolved

    monkeypatch.setenv("HOCKEYVISION_PLAYERXY_V003", "0")
    rollback = xy_config.production_xy_checkpoint(default, tmp_path)
    assert rollback.name == "v002.pt"
    assert rollback.parent == resolved.parent

    if not resolved.is_file():
        pytest.skip("model weights not installed (run `deephockeyvision models --download`)")

    from deephockeyvision.playerxy.model import load_checkpoint

    model, _ = load_checkpoint(resolved, device="cpu")
    assert model.n_scalars == 14 and model.scalar_version == "v2"


def test_both_orchestrators_use_the_same_resolver():
    from deephockeyvision.tracking import production_game_run as game_run

    assert game_run._xy_model(2025, t_config.DEFAULT_BASE_DIRECTORY) == xy_config.production_xy_checkpoint(
        2025, t_config.DEFAULT_BASE_DIRECTORY)
    assert not hasattr(game_run, "XY_MODEL")
