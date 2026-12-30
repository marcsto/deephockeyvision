"""Path helpers and constants for the player-identity area.

Raw NHL data (shifts, boxscores, rosters) lives under the season's
``fullseason`` directory; identity-pipeline intermediates go to
``fullseason/intermediate/identity/``. The frozen test-game list is checked
into the repo under ``data/`` (it is a project artifact, not derived data).
"""

from __future__ import annotations

from pathlib import Path

from deephockeyvision.alignment.temporal import config as t_config

IDENTITY_DIRNAME = "identity"
SHIFTS_DIRNAME = "shifts"
BOXSCORES_DIRNAME = "boxscores"
ROSTERS_DIRNAME = "rosters"

TEST_GAMES_FILENAME = "identity_test_games_v001.json"

REGULATION_PERIOD_SEC = 1200.0
REGULAR_SEASON_OT_PERIOD_SEC = 300.0


def game_id_from_clip_id(clip_id: str) -> str:
    """``2024010001_1037`` -> ``2024010001`` (clip ids are ``<gameId>_<n>``)."""
    game_id = str(clip_id).split("_", 1)[0]
    if len(game_id) != 10 or not game_id.isdigit():
        raise ValueError(f"clip_id {clip_id!r} does not start with a 10-digit game id")
    return game_id


def shifts_path(
    game_id: str,
    season_start: int = t_config.DEFAULT_SEASON_START,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
) -> Path:
    return t_config.fullseason_dir(season_start, base_directory) / SHIFTS_DIRNAME / f"{game_id}.json"


def boxscore_path(
    game_id: str,
    season_start: int = t_config.DEFAULT_SEASON_START,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
) -> Path:
    return t_config.fullseason_dir(season_start, base_directory) / BOXSCORES_DIRNAME / f"{game_id}.json"


def rosters_dir(
    season_start: int = t_config.DEFAULT_SEASON_START,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
) -> Path:
    return t_config.fullseason_dir(season_start, base_directory) / ROSTERS_DIRNAME


def team_roster_path(
    team_abbrev: str,
    season_start: int = t_config.DEFAULT_SEASON_START,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
) -> Path:
    return rosters_dir(season_start, base_directory) / f"{team_abbrev}_roster.json"


def all_roster_path(
    season_start: int = t_config.DEFAULT_SEASON_START,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
) -> Path:
    return rosters_dir(season_start, base_directory) / "all_roster.json"


def bios_path(
    season_start: int = t_config.DEFAULT_SEASON_START,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
) -> Path:
    """NHL stats-API skater bios (covers players who changed teams mid-season)."""
    return t_config.fullseason_dir(season_start, base_directory) / "bios.json"


def bios_goalies_path(
    season_start: int = t_config.DEFAULT_SEASON_START,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
) -> Path:
    return t_config.fullseason_dir(season_start, base_directory) / "bios_goalies.json"


def identity_intermediate_dir(
    season_start: int = t_config.DEFAULT_SEASON_START,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
) -> Path:
    return (
        t_config.fullseason_dir(season_start, base_directory)
        / t_config.INTERMEDIATE_DIRNAME
        / IDENTITY_DIRNAME
    )


# Production crop-net checkpoint: 5-class team head (home/away/ref/
# not-on-ice/camera), identity heads frozen == v2. The training run's copy lives
# in the 2024-2025 identity runs tree (the fallback below) whatever seasons it
# was trained on; the shipping copy is the fp16 repo pack.
# v5_frozen PROMOTED 2026-09-01: mixed 24-25 + 25-26 season training
# (crop top-1 .914/.9165), all four gates green — 25-26 val40 +.157 CI-clean,
# 24-25 val40 + e2e non-inferior, consumer read wrong-name .0858→.0083 /
# WHO .697→.935.
# v6_frozen PROMOTED 2026-11-21 (together with
# evidence_split BOUNDARY_RULE "gap_aware"): 3-season training (+ 2026-27
# non-test games). Frozen 2026 test 94.70→98.16% right (number changed
# 88.3→96.7, never seen 84.3→99.9), 25-26 val40 99.73→99.77, 24-25 val40
# 99.41→99.29 (CI −0.53..+0.23), e2e fast recall .8637→.8675. v5_frozen = rollback.
PRODUCTION_IDENTITY_RUN = "convnext_tiny_v6_frozen"
IDENTITY_TRAINING_SEASON = 2024


def packaged_identity_dir() -> Path:
    """The shipping identity models: ``<models>/identity`` (``model_registry.models_dir()``,
    by default the repo's ``data/production_models``)."""
    from deephockeyvision.model_registry import models_dir

    return models_dir() / "identity"


def production_checkpoint(base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY) -> Path:
    """Path to the production identity crop-net checkpoint (``best.pt``).

    Prefers the packaged repo copy, ``data/production_models/identity/<run>/best.pt``
    (fp16 storage written by ``identity.pack_checkpoint``; ``infer.load`` casts it
    back to fp32, val40 read identical), and falls back to the training run under
    ``base_directory`` when the repo copy is absent. Both keep the ``<run>/best.pt``
    layout because ``production_game_run`` reads the run name from the path.
    """
    packaged = packaged_identity_dir() / PRODUCTION_IDENTITY_RUN / "best.pt"
    if packaged.is_file():
        return packaged
    return (
        identity_intermediate_dir(IDENTITY_TRAINING_SEASON, base_directory)
        / "runs"
        / PRODUCTION_IDENTITY_RUN
        / "best.pt"
    )


# Standalone non-player classifier that vetoes ref/not-on-ice
# tracklets — beats the legacy TFLite veto on the per-detection deploy eval.
PRODUCTION_NONPLAYER_CLF_RUN = "npclf_v1"


def production_nonplayer_clf(base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY) -> Path:
    """Path to the production standalone non-player classifier (``best.pt``).

    The training run under ``base_directory`` wins; on a machine without that
    tree (a GTX 1080 Ti worker machine) the byte-identical repo copy
    ``data/production_models/identity/npclf_v1.pt`` is used instead.
    """
    trained = (
        identity_intermediate_dir(IDENTITY_TRAINING_SEASON, base_directory)
        / "runs"
        / PRODUCTION_NONPLAYER_CLF_RUN
        / "best.pt"
    )
    packaged = packaged_identity_dir() / f"{PRODUCTION_NONPLAYER_CLF_RUN}.pt"
    return packaged if not trained.is_file() and packaged.is_file() else trained


# Digit reader (v1 promoted 2026-11-17; v2 promoted 2026-12-09 with 3-season training + jersey-color
# invariance augmentation): reads the sweater number from the number band so players the crop net
# never trained on (new players, number changes) can be named. Repo copy only (fp16, ~56 MB).
PRODUCTION_NUMBER_READER_RUN = "number_reader_v2"


def production_number_reader() -> Path:
    return packaged_identity_dir() / PRODUCTION_NUMBER_READER_RUN / "best.pt"


def repo_data_dir() -> Path:
    """The repo-root ``data/`` directory (this file is ``src/deephockeyvision/identity/``)."""
    return Path(__file__).resolve().parents[3] / "data"


def test_games_path() -> Path:
    return repo_data_dir() / TEST_GAMES_FILENAME


def test_games_path_for_season(season_start: int) -> Path:
    """Frozen test-game list for a season. 2024 keeps the original filename
    (identity_test_games_v001.json); later seasons are suffixed, e.g.
    identity_test_games_2025_v001.json."""
    if season_start == 2024:
        return test_games_path()
    return repo_data_dir() / f"identity_test_games_{season_start}_v001.json"
