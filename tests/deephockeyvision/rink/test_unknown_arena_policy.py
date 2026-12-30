"""Unknown arena => derive the mount by bundle adjustment, don't hard-fail.

This is what makes neutral-site games (Global Series) and non-NHL footage work with no
calibration at all. Hard failure is reserved for the case where bundling is disabled, and
even then the message must name BOTH remedies.
"""

from __future__ import annotations

import json
import types

import pytest

from deephockeyvision.rink import arena_centers as ac
from deephockeyvision.rink.game_batch import _resolve_arena_center


@pytest.fixture(autouse=True)
def _clear_cache():
    ac._load_season.cache_clear()
    yield
    ac._load_season.cache_clear()


def _args(tmp_path, bundle_frames, game="2025020001", arena="MUN"):
    pbp = tmp_path / "2025-2026" / "fullseason" / "play_by_play"
    pbp.mkdir(parents=True, exist_ok=True)
    (pbp / f"{game}.json").write_text(json.dumps({"homeTeam": {"abbrev": arena}}), encoding="utf-8")
    cal_dir = tmp_path / "centers"
    cal_dir.mkdir(parents=True, exist_ok=True)
    (cal_dir / "arena_centers_2025-2026.json").write_text(
        json.dumps({"arenas": {"CGY": {"status": "ok", "center_inches": [1, 2, 3]}}}), encoding="utf-8"
    )
    return types.SimpleNamespace(
        arena_centers=str(cal_dir / "arena_centers_2025-2026.json"),
        no_arena_centers=False, bundle_frames=bundle_frames,
        game=game, season_start=2025, base_directory=str(tmp_path),
    )


def test_unknown_arena_falls_back_to_bundle_when_enabled(tmp_path, capsys):
    """A Global-Series/neutral-site game must still process, deriving its own mount."""
    assert _resolve_arena_center(_args(tmp_path, bundle_frames=24)) is None
    out = capsys.readouterr().out
    assert "MUN" in out and "bundle adjustment" in out


def test_unknown_arena_raises_only_when_bundling_disabled(tmp_path):
    with pytest.raises(ac.MissingArenaCenterError) as exc:
        _resolve_arena_center(_args(tmp_path, bundle_frames=0))
    assert exc.value.arena == "MUN"          # structured, not parsed from the message


def test_error_message_offers_both_remedies(tmp_path):
    with pytest.raises(ac.MissingArenaCenterError) as exc:
        _resolve_arena_center(_args(tmp_path, bundle_frames=0))
    msg = str(exc.value)
    assert "--bundle-frames" in msg                 # 1. derive from the footage
    assert "arena_center_calibration" in msg        # 2. calibrate + commit
    assert "neutral-site" in msg


def test_known_arena_still_uses_its_calibration(tmp_path):
    args = _args(tmp_path, bundle_frames=24, arena="CGY")
    assert _resolve_arena_center(args) == (1.0, 2.0, 3.0)
