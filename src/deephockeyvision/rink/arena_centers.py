"""Per-arena, per-season broadcast camera mount positions — the solver's centre prior.

The camera solve only weakly observes position from a single frame, so it leans on a centre
prior. Using ONE global constant for every arena is wrong by up to ~450 inches (measured), and
that error propagates almost linearly (r=0.914) into pose-head disagreement, which the quality
gate then vetoes — i.e. whole arenas silently lose their cameras. These calibrated per-arena
centres replace that constant.

**Committed to source control** (``data/arena_centers/`` in a development checkout) rather
than living only on the intermediate data drive: they are expensive to recompute (a GPU sweep)
and losing them would silently degrade every future solve. Released installs read them from
``rink/arena_centers/`` in the models folder, where they ship with the model files.

Lookup rules:

* Arenas are keyed by home-team abbrev, per season (rinks get renovated — e.g. Utah).
* A season with no file, or a file missing one arena, falls back to the **newest earlier
  season** that has it. So a new season works immediately using last season's mounts.
* An arena in NO season raises :class:`MissingArenaCenterError` rather than silently using a
  global default, so a newly added team/arena is caught loudly.

Known limitation: keyed on team abbrev, so a team that keeps its abbrev but moves buildings
would silently reuse the old mount until recalibrated.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

CENTERS_DIRNAME = "arena_centers"


class MissingArenaCenterError(RuntimeError):
    """No calibrated camera centre for an arena in any available season.

    Carries ``arena`` so callers can group/report without parsing the message. This is
    recoverable: with bundle adjustment enabled the mount can be derived from the footage
    itself, which is also what makes non-NHL video work.
    """

    def __init__(self, arena: str, message: str):
        super().__init__(message)
        self.arena = arena


def repo_centers_dir() -> Path:
    """The committed calibration: ``rink/arena_centers`` in the models folder when it holds
    one (a released install), else this checkout's ``data/arena_centers``."""
    from deephockeyvision.model_registry import models_dir

    released = models_dir() / "rink" / CENTERS_DIRNAME
    if any(released.glob("arena_centers_*.json")):
        return released
    return Path(__file__).resolve().parents[3] / "data" / CENTERS_DIRNAME


def season_label(season_start: int) -> str:
    return f"{season_start}-{season_start + 1}"


def centers_path(season_start: int, directory: Path | None = None) -> Path:
    return (directory or repo_centers_dir()) / f"arena_centers_{season_label(season_start)}.json"


@lru_cache(maxsize=8)
def _load_season(season_start: int, directory: str | None) -> dict[str, list[float]]:
    """Calibrated centres for one season ({} when the file is absent)."""
    path = centers_path(season_start, Path(directory) if directory else None)
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        arena: info["center_inches"]
        for arena, info in (payload.get("arenas") or {}).items()
        if info.get("status") == "ok" and info.get("center_inches")
    }


def available_seasons(directory: Path | None = None) -> list[int]:
    """Season starts that have a committed calibration file, newest first."""
    directory = directory or repo_centers_dir()
    if not directory.exists():
        return []
    seasons = []
    for path in directory.glob("arena_centers_*.json"):
        stem = path.stem.replace("arena_centers_", "")
        try:
            seasons.append(int(stem.split("-")[0]))
        except (ValueError, IndexError):
            continue
    return sorted(seasons, reverse=True)


def resolve_center(
    arena: str,
    season_start: int,
    *,
    directory: Path | None = None,
) -> tuple[tuple[float, float, float], int]:
    """Return ``(center_inches, season_used)`` for ``arena``, newest season <= ``season_start``.

    Raises :class:`MissingArenaCenterError` when no season has it — better a loud failure than
    a silently wrong global default for a brand-new arena.
    """
    directory = directory or repo_centers_dir()
    seasons = [s for s in available_seasons(directory) if s <= season_start]
    for season in seasons:
        centers = _load_season(season, str(directory))
        if arena in centers:
            return tuple(float(c) for c in centers[arena]), season
    searched = ", ".join(season_label(s) for s in seasons) or "(no calibration files found)"
    raise MissingArenaCenterError(
        arena,
        f"No calibrated camera centre for arena {arena!r} (season {season_label(season_start)}).\n"
        f"  Searched: {searched} in {directory}\n"
        f"  Two ways forward:\n"
        f"   1. Derive the mount from the footage itself — enable bundle adjustment\n"
        f"      (--bundle-frames N, on by default). This needs no calibration at all and is\n"
        f"      how non-NHL / neutral-site video works.\n"
        f"   2. Calibrate it once and commit it, so every future run reuses it:\n"
        f"        python -m deephockeyvision.rink.arena_center_calibration --season-start {season_start} \\\n"
        f"            --batch-dir <an existing rink_batch dir with clips from this arena> \\\n"
        f"            --model <feature_seg production checkpoint> --arenas {arena} \\\n"
        f"            --out {centers_path(season_start, directory)}\n"
        f"  NOTE: centres are keyed by team abbrev, so a team that keeps its abbrev but changes "
        f"building (or a neutral-site game) also needs option 1 or a recalibration."
    )


def center_for_clip(
    clip_or_game_id: str,
    season_start: int,
    base_directory: str | Path,
    *,
    directory: Path | None = None,
) -> tuple[tuple[float, float, float], int, str] | None:
    """``(center, season_used, arena)`` for a clip/game id, or None if its arena is unknown.

    Returning None (rather than raising) when the play-by-play is missing keeps ad-hoc runs on
    clips without metadata working; a KNOWN arena with no calibration still raises.
    """
    from deephockeyvision.alignment.temporal import config as t_config

    game_id = clip_or_game_id.split("_")[0]
    pbp = t_config.play_by_play_dir(season_start, base_directory) / f"{game_id}.json"
    if not pbp.exists():
        return None
    try:
        arena = json.loads(pbp.read_text(encoding="utf-8")).get("homeTeam", {}).get("abbrev")
    except Exception:  # noqa: BLE001 - a malformed pbp file shouldn't be fatal
        return None
    if not arena:
        return None
    center, season = resolve_center(arena, season_start, directory=directory)
    return center, season, arena
