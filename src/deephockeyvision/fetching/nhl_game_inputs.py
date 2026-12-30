"""Fetch a game's NHL inputs: shift chart + boxscore (and, on request, the play-by-play).

Writes into the season's ``fullseason`` layout so ``identity.shift_charts``
and ``identity.game_roster`` load them with just ``season_start=``:

    <base>/<season>/fullseason/shifts/<gameId>.json
    <base>/<season>/fullseason/boxscores/<gameId>.json

Run::

    python -m deephockeyvision.fetching.nhl_game_inputs --game-id 2025030127 --season-start 2025
"""

from __future__ import annotations

import argparse
import json
import sys

import requests

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.identity import config as i_config

SHIFTS_URL = "https://api.nhle.com/stats/rest/en/shiftcharts?cayenneExp=gameId={game_id}"
BOXSCORE_URL = "https://api-web.nhle.com/v1/gamecenter/{game_id}/boxscore"
PLAY_BY_PLAY_URL = "https://api-web.nhle.com/v1/gamecenter/{game_id}/play-by-play"


def fetch_game_inputs(game_id: str, season_start: int, base_directory=None, *,
                      overwrite: bool = False, feeds=("shifts", "boxscore")) -> dict:
    base_directory = base_directory or t_config.DEFAULT_BASE_DIRECTORY
    out = {}
    targets = {
        "shifts": (SHIFTS_URL, i_config.shifts_path(game_id, season_start, base_directory)),
        "boxscore": (BOXSCORE_URL, i_config.boxscore_path(game_id, season_start, base_directory)),
    }
    for name in feeds:
        url_template, path = targets[name]
        if path.exists() and not overwrite:
            out[name] = {"path": str(path), "status": "exists"}
            continue
        response = requests.get(url_template.format(game_id=game_id), timeout=30)
        response.raise_for_status()
        payload = response.json()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
        detail = len(payload.get("data", [])) if name == "shifts" else payload.get("gameState")
        out[name] = {"path": str(path), "status": "downloaded", "detail": detail}
    return out


def fetch_feeds(game_id: str, timeout: float = 20.0) -> dict:
    """The game's play-by-play, boxscore and shift chart as they stand now,
    in memory: ``{"pbp", "boxscore", "shifts"}``. Nothing is written. During
    a game the shift chart is often empty; ``shifts`` is then None."""
    out = {}
    for name, url in (("pbp", PLAY_BY_PLAY_URL), ("boxscore", BOXSCORE_URL), ("shifts", SHIFTS_URL)):
        response = requests.get(url.format(game_id=game_id), timeout=timeout)
        response.raise_for_status()
        out[name] = response.json()
    if not (out["shifts"] or {}).get("data"):
        out["shifts"] = None
    return out


def fetch_play_by_play(game_id: str, out_path) -> dict:
    """Download the game's play-by-play feed to ``out_path``; returns the feed."""
    from pathlib import Path

    response = requests.get(PLAY_BY_PLAY_URL.format(game_id=game_id), timeout=30)
    response.raise_for_status()
    feed = response.json()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(feed), encoding="utf-8")
    return feed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--game-id", required=True)
    parser.add_argument("--season-start", type=int, required=True)
    parser.add_argument("--base-directory", default=str(t_config.DEFAULT_BASE_DIRECTORY))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    result = fetch_game_inputs(args.game_id, args.season_start, args.base_directory, overwrite=args.overwrite)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
