"""Committed per-arena camera centres: season fallback + loud failure on a new arena."""

from __future__ import annotations

import json

import pytest

from deephockeyvision.rink import arena_centers
from deephockeyvision.rink.arena_centers import (
    MissingArenaCenterError,
    available_seasons,
    center_for_clip,
    repo_centers_dir,
    resolve_center,
)


@pytest.fixture(autouse=True)
def _clear_cache():
    arena_centers._load_season.cache_clear()
    yield
    arena_centers._load_season.cache_clear()


def _write(directory, season_start, arenas):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"arena_centers_{season_start}-{season_start + 1}.json"
    path.write_text(json.dumps({"season_start": season_start, "arenas": arenas}), encoding="utf-8")
    return path


def test_uses_the_requested_season_when_present(tmp_path):
    _write(tmp_path, 2024, {"CGY": {"status": "ok", "center_inches": [1, 2, 3]}})
    _write(tmp_path, 2025, {"CGY": {"status": "ok", "center_inches": [9, 9, 9]}})
    assert resolve_center("CGY", 2025, directory=tmp_path) == ((9.0, 9.0, 9.0), 2025)


def test_falls_back_to_previous_season_when_file_missing(tmp_path):
    """A brand-new season works immediately using last season's mounts."""
    _write(tmp_path, 2024, {"CGY": {"status": "ok", "center_inches": [1, 2, 3]}})
    assert resolve_center("CGY", 2026, directory=tmp_path) == ((1.0, 2.0, 3.0), 2024)


def test_falls_back_per_arena_when_this_season_lacks_that_arena(tmp_path):
    _write(tmp_path, 2024, {"OTT": {"status": "ok", "center_inches": [4, 5, 6]}})
    _write(tmp_path, 2025, {"CGY": {"status": "ok", "center_inches": [9, 9, 9]}})
    # OTT missing from 2025 -> use 2024's; CGY still comes from 2025
    assert resolve_center("OTT", 2025, directory=tmp_path) == ((4.0, 5.0, 6.0), 2024)
    assert resolve_center("CGY", 2025, directory=tmp_path)[1] == 2025


def test_never_uses_a_future_season(tmp_path):
    _write(tmp_path, 2025, {"CGY": {"status": "ok", "center_inches": [9, 9, 9]}})
    with pytest.raises(MissingArenaCenterError):
        resolve_center("CGY", 2024, directory=tmp_path)


def test_failed_calibration_is_not_used(tmp_path):
    _write(tmp_path, 2025, {"CGY": {"status": "insufficient_frames"}})
    with pytest.raises(MissingArenaCenterError):
        resolve_center("CGY", 2025, directory=tmp_path)


def test_new_arena_raises_with_actionable_message(tmp_path):
    """A newly added team/arena must fail loudly, not silently take a global default."""
    _write(tmp_path, 2025, {"CGY": {"status": "ok", "center_inches": [9, 9, 9]}})
    with pytest.raises(MissingArenaCenterError) as exc:
        resolve_center("XYZ", 2025, directory=tmp_path)
    msg = str(exc.value)
    assert "XYZ" in msg
    assert "arena_center_calibration" in msg          # tells you the command to run
    assert "2025-2026" in msg                          # tells you what was searched
    assert "abbrev" in msg                             # warns about the abbrev-vs-building caveat


def test_unknown_clip_metadata_returns_none_rather_than_raising(tmp_path):
    """Ad-hoc clips with no play-by-play shouldn't be fatal; only KNOWN arenas raise."""
    assert center_for_clip("9999999999_1", 2025, tmp_path, directory=tmp_path) is None


def test_committed_calibration_is_present_and_loadable():
    """The real repo file must exist — it is expensive to recompute and easy to lose."""
    seasons = available_seasons()
    if not seasons:
        pytest.skip("arena calibration files not installed (run `deephockeyvision models --download`)")
    center, season = resolve_center("CGY", max(seasons))
    assert len(center) == 3 and all(isinstance(c, float) for c in center)
