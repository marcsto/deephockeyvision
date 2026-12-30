"""Per-game dressed roster with player attributes.

The boxscore (``boxscores/<gameId>.json``) is the source of truth for who
dressed (the ~20 per side that can appear on camera) with their game sweater
number and position. Team roster files (``rosters/<ABBREV>_roster.json``,
league-wide ``all_roster.json`` as fallback) contribute physical attributes:
height, weight, shoots/catches, birth date, headshot.

Attributes are optional — a missing roster entry yields ``None`` fields, never
a load failure (they only feed soft assignment cost terms).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.alignment.temporal.data_models import read_json
from deephockeyvision.identity import config as i_config

_ROSTER_GROUPS = ("forwards", "defensemen", "goalies")
_BOXSCORE_GROUPS = ("forwards", "defense", "goalies")
TEAM_SIDES = ("home", "away")


@dataclass(frozen=True)
class GamePlayer:
    player_id: int
    sweater_number: int
    position: str  # C / L / R / D / G (boxscore position)
    team_side: str  # 'home' | 'away'
    team_id: int
    team_abbrev: str
    name: str | None = None
    height_in: float | None = None
    weight_lb: float | None = None
    shoots_catches: str | None = None
    birth_date: str | None = None
    headshot_url: str | None = None

    @property
    def is_goalie(self) -> bool:
        return self.position == "G"


@dataclass
class GameRoster:
    game_id: str
    players: dict[int, GamePlayer]
    team_ids: dict[str, int]  # side -> NHL team id
    team_abbrevs: dict[str, str]  # side -> 'PIT'
    counts: dict[str, int] = field(default_factory=dict)

    # -- construction ---------------------------------------------------------
    @classmethod
    def from_payloads(
        cls,
        boxscore: Mapping[str, Any],
        attribute_pools: Iterable[Mapping[str, Any]] = (),
    ) -> "GameRoster":
        """Join a boxscore with roster payloads.

        Pools merge per *field*, earlier pools winning: a sparse row in an
        early pool (e.g. a traded player's null-height ``all_roster`` entry)
        does not block a later pool from filling the gaps.
        """
        attributes: dict[int, dict] = {}
        for pool in attribute_pools:
            for group in _ROSTER_GROUPS:
                for row in pool.get(group, []) or []:
                    player_id = row.get("id")
                    if player_id is None:
                        continue
                    merged = attributes.setdefault(int(player_id), {})
                    for key, value in row.items():
                        if value in (None, "") :
                            continue
                        if merged.get(key) in (None, ""):
                            merged[key] = value

        game_id = str(boxscore.get("id", ""))
        team_ids: dict[str, int] = {}
        team_abbrevs: dict[str, str] = {}
        players: dict[int, GamePlayer] = {}
        counts = {"dressed": 0, "with_attributes": 0}
        stats = boxscore.get("playerByGameStats", {})
        for side in TEAM_SIDES:
            team = boxscore.get(f"{side}Team", {}) or {}
            team_ids[side] = int(team.get("id", 0))
            team_abbrevs[side] = str(team.get("abbrev", ""))
            side_stats = stats.get(f"{side}Team", {}) or {}
            for group in _BOXSCORE_GROUPS:
                for row in side_stats.get(group, []) or []:
                    player_id = int(row["playerId"])
                    attrs = attributes.get(player_id, {})
                    counts["dressed"] += 1
                    if attrs:
                        counts["with_attributes"] += 1
                    players[player_id] = GamePlayer(
                        player_id=player_id,
                        sweater_number=int(row.get("sweaterNumber", -1)),
                        position=str(row.get("position", "")),
                        team_side=side,
                        team_id=team_ids[side],
                        team_abbrev=team_abbrevs[side],
                        name=_name_of(row, attrs),
                        height_in=_as_float(attrs.get("heightInInches")),
                        weight_lb=_as_float(attrs.get("weightInPounds")),
                        shoots_catches=attrs.get("shootsCatches") or None,
                        birth_date=attrs.get("birthDate"),
                        headshot_url=attrs.get("headshot"),
                    )
        return cls(game_id=game_id, players=players, team_ids=team_ids, team_abbrevs=team_abbrevs, counts=counts)

    @classmethod
    def load(
        cls,
        game_id: str,
        season_start: int = t_config.DEFAULT_SEASON_START,
        base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
        *,
        include_all_roster_fallback: bool = True,
    ) -> "GameRoster":
        boxscore = read_json(i_config.boxscore_path(game_id, season_start, base_directory))
        pools: list[Mapping[str, Any]] = []
        for side in TEAM_SIDES:
            abbrev = (boxscore.get(f"{side}Team", {}) or {}).get("abbrev")
            if not abbrev:
                continue
            path = i_config.team_roster_path(str(abbrev), season_start, base_directory)
            if path.exists():
                pools.append(read_json(path))
        if include_all_roster_fallback:
            all_path = i_config.all_roster_path(season_start, base_directory)
            if all_path.exists():
                pools.append(read_json(all_path))
            # Stats-API bios: the only source with height/weight for players
            # who left their team mid-season (their team-roster rows vanish
            # and their all_roster rows are null).
            for bios_path in (
                i_config.bios_path(season_start, base_directory),
                i_config.bios_goalies_path(season_start, base_directory),
            ):
                if bios_path.exists():
                    pools.append(bios_payload_to_pool(read_json(bios_path)))
        return cls.from_payloads(boxscore, pools)

    # -- queries ---------------------------------------------------------------
    def dressed(self, team_side: str | None = None) -> list[GamePlayer]:
        players = self.players.values()
        if team_side is not None:
            players = (p for p in players if p.team_side == team_side)
        return sorted(players, key=lambda p: (p.team_side, p.sweater_number))

    def goalies(self, team_side: str | None = None) -> list[GamePlayer]:
        return [p for p in self.dressed(team_side) if p.is_goalie]

    def by_sweater(self, team_side: str, sweater_number: int) -> GamePlayer | None:
        for player in self.players.values():
            if player.team_side == team_side and player.sweater_number == int(sweater_number):
                return player
        return None

    def get(self, player_id: int) -> GamePlayer | None:
        return self.players.get(int(player_id))

    def side_of_team_id(self, team_id: int) -> str | None:
        for side, tid in self.team_ids.items():
            if tid == int(team_id):
                return side
        return None

    def attribute_coverage(self) -> dict[str, float]:
        """Fraction of dressed players with each physical attribute present."""
        players = list(self.players.values())
        if not players:
            return {"height_in": 0.0, "weight_lb": 0.0, "shoots_catches": 0.0}
        n = len(players)
        return {
            "height_in": sum(p.height_in is not None for p in players) / n,
            "weight_lb": sum(p.weight_lb is not None for p in players) / n,
            "shoots_catches": sum(p.shoots_catches is not None for p in players) / n,
        }


def bios_payload_to_pool(payload: Mapping[str, Any]) -> dict:
    """Adapt a stats-API bios dump (``bios.json``) to the roster-pool schema."""
    rows = []
    for row in payload.get("data", []) or []:
        player_id = row.get("playerId")
        if player_id is None:
            continue
        rows.append(
            {
                "id": int(player_id),
                "heightInInches": row.get("height"),
                "weightInPounds": row.get("weight"),
                "shootsCatches": row.get("shootsCatches"),
                "birthDate": row.get("birthDate"),
            }
        )
    # Group split does not matter for attribute lookup; use one bucket.
    return {"forwards": rows, "defensemen": [], "goalies": []}


def _name_of(boxscore_row: Mapping[str, Any], attrs: Mapping[str, Any]) -> str | None:
    first = (attrs.get("firstName") or {}).get("default") if isinstance(attrs.get("firstName"), Mapping) else None
    last = (attrs.get("lastName") or {}).get("default") if isinstance(attrs.get("lastName"), Mapping) else None
    if first and last:
        return f"{first} {last}"
    name = boxscore_row.get("name")
    if isinstance(name, Mapping):
        return name.get("default")
    return name if isinstance(name, str) else None


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


@functools.lru_cache(maxsize=8192)
def goalie_player_ids(game_id: str, season_start: int = t_config.DEFAULT_SEASON_START,
                      base_directory: str = str(t_config.DEFAULT_BASE_DIRECTORY)) -> frozenset[str]:
    """Roster goalies of a game as player-id strings.

    ``game_id`` may be a clip or segment id (``<game>_<suffix>``). Empty when
    the game has no roster on disk — callers then leave tracks as they are.
    """
    try:
        roster = GameRoster.load(str(game_id).split("_", 1)[0], int(season_start), base_directory)
    except Exception:  # noqa: BLE001 - the roster is an enrichment, never a gate
        return frozenset()
    return frozenset(str(pid) for pid, player in roster.players.items() if player.is_goalie)


def stamp_goalie_flags(tracks: Iterable[dict], goalie_ids: Iterable) -> int:
    """Make ``identity.is_goalie`` explicit on every identified track; returns
    the number of goalie tracks.

    Possession (the gap-filler's goalie feature, goalie-controlled time) and
    zone-entry typing (goalie advance, deepest skater) read this flag from the
    track. The production identity joins did not write it between the v5
    identity tracks (2026-09) and 2026-11-15, so every consumer that loads a
    stored tracks payload stamps it from the roster first. Nothing is touched
    when ``goalie_ids`` is empty (no roster): an unknown stays unknown.
    """
    ids = {str(g) for g in goalie_ids}
    if not ids:
        return 0
    n = 0
    for track in tracks:
        ident = track.get("identity")
        if not ident or ident.get("player_id") is None:
            continue
        flag = bool(ident.get("is_goalie")) or str(ident["player_id"]) in ids
        ident["is_goalie"] = flag
        n += flag
    return n

