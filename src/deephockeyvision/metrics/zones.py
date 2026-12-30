"""Rink-zone geometry and the per-period defending-side model.

Physical zones are fixed thirds of the rink in the canonical inches/top-left
frame (x in ``[0, 2400]``): ``left`` / ``neutral`` / ``right`` split at the
blue lines (900, 1500). Which team's *defensive* zone a physical side is
depends on the period: teams switch ends every period, and the NHL
play-by-play records ``homeTeamDefendingSide`` ("left"/"right") per play in
the same left/right sense as our x axis (verified empirically: identified
goalie tracks sit on the recorded defending side, at the goal lines).

Overtime: playoff OT periods are full periods and keep alternating ends.
Regular-season OT (period 4) uses the same ends as period 2 (NHL rule 84.2).
Both cases equal simple parity — period N shares period 1's ends when N is
odd and flips when N is even — which is the fallback when a period has no
play-by-play rows. Shootouts are not zone play and are excluded.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.identity.config import REGULAR_SEASON_OT_PERIOD_SEC, REGULATION_PERIOD_SEC

SIDE_LEFT = "left"
SIDE_NEUTRAL = "neutral"
SIDE_RIGHT = "right"

ZONE_DEFENSIVE = "defensive"
ZONE_NEUTRAL = "neutral"
ZONE_OFFENSIVE = "offensive"

DEFAULT_ZONE_THRESHOLDS: tuple[float, float] = tuple(t_config.RINK_BLUE_LINE_X_INCHES)

GAME_TYPE_REGULAR = 2
GAME_TYPE_PLAYOFF = 3


def classify_side_x(x_in: float, thresholds: tuple[float, float] = DEFAULT_ZONE_THRESHOLDS) -> str:
    """Physical rink third for an x position (inches, ``[0, 2400]``)."""
    left, right = thresholds
    if x_in < left:
        return SIDE_LEFT
    if x_in > right:
        return SIDE_RIGHT
    return SIDE_NEUTRAL


def _clock_to_sec(text) -> float | None:
    """``"MM:SS"`` play-by-play clock → seconds (``None`` if absent or malformed)."""
    try:
        minutes, seconds = str(text).split(":")
        return 60.0 * int(minutes) + int(seconds)
    except (ValueError, AttributeError):
        return None


def _flip(side: str) -> str:
    return SIDE_RIGHT if side == SIDE_LEFT else SIDE_LEFT


@dataclass(frozen=True)
class PeriodInfo:
    number: int
    period_type: str  # "REG" | "OT" | "SO"
    length_sec: float
    start_sec: float  # absolute game seconds at period start
    home_defending_side: str | None  # "left" | "right" | None if unrecorded
    # Clock actually played. Only overtime differs from ``length_sec``: it ends
    # at the goal (a playoff OT period is scheduled for 20:00 and may last 3).
    # ``None`` = the full length. Rates and coverage divide by THIS; the
    # timeline (``start_sec`` + ``length_sec``) stays nominal.
    played_sec: float | None = None

    @property
    def played_length_sec(self) -> float:
        if self.played_sec is None:
            return self.length_sec
        return float(min(self.length_sec, max(self.played_sec, 0.0)))


@dataclass
class GamePeriods:
    """Per-period end assignment and period timeline for one game."""

    game_id: str
    game_type: int
    home_abbrev: str
    away_abbrev: str
    periods: dict[int, PeriodInfo] = field(default_factory=dict)

    @classmethod
    def from_play_by_play(cls, pbp: dict) -> "GamePeriods":
        game_type = int(pbp.get("gameType", GAME_TYPE_REGULAR))
        sides: dict[int, str] = {}
        types: dict[int, str] = {}
        last_clock: dict[int, float] = {}   # latest timeInPeriod seen, per period
        for play in pbp.get("plays", []):
            desc = play.get("periodDescriptor") or {}
            number = desc.get("number")
            if number is None:
                continue
            number = int(number)
            types.setdefault(number, str(desc.get("periodType", "REG")))
            elapsed = _clock_to_sec(play.get("timeInPeriod"))
            if elapsed is not None:
                last_clock[number] = max(last_clock.get(number, 0.0), elapsed)
            side = play.get("homeTeamDefendingSide")
            if side in (SIDE_LEFT, SIDE_RIGHT):
                recorded = sides.setdefault(number, side)
                if recorded != side:
                    raise ValueError(
                        f"period {number} has conflicting homeTeamDefendingSide values"
                    )
        game = cls(
            game_id=str(pbp.get("id", "")),
            game_type=game_type,
            home_abbrev=str((pbp.get("homeTeam") or {}).get("abbrev", "home")),
            away_abbrev=str((pbp.get("awayTeam") or {}).get("abbrev", "away")),
        )
        start = 0.0
        for number in sorted(types):
            period_type = types[number]
            length = game._period_length_sec(period_type)
            game.periods[number] = PeriodInfo(
                number=number,
                period_type=period_type,
                length_sec=length,
                start_sec=start,
                home_defending_side=sides.get(number),
                # overtime is sudden death: its last recorded play is its end
                played_sec=last_clock.get(number) if period_type == "OT" else None,
            )
            start += length
        return game

    def played_clock_sec(self) -> float:
        """Clock actually played in the countable periods — the denominator
        of every per-60 rate and coverage share."""
        return float(sum(info.played_length_sec for number, info in self.periods.items()
                         if self.is_countable(number)))

    def _period_length_sec(self, period_type: str) -> float:
        if period_type == "SO":
            return 0.0
        if period_type == "OT" and self.game_type != GAME_TYPE_PLAYOFF:
            return REGULAR_SEASON_OT_PERIOD_SEC
        return REGULATION_PERIOD_SEC

    def _period_type(self, period: int) -> str:
        info = self.periods.get(period)
        if info is not None:
            return info.period_type
        if period <= 3:
            return "REG"
        if self.game_type != GAME_TYPE_PLAYOFF and period >= 5:
            return "SO"
        return "OT"

    def is_countable(self, period: int) -> bool:
        """True when the period is zone play (shootouts are not)."""
        return self._period_type(period) != "SO"

    def period_start_sec(self, period: int) -> float:
        info = self.periods.get(period)
        if info is not None:
            return info.start_sec
        # Extrapolate past the recorded periods (defensive; PBP normally has all).
        start = 0.0
        for number in range(1, period):
            start += self._period_length_sec(self._period_type(number))
        return start

    def home_defending_side(self, period: int) -> str:
        """Recorded side for the period, else parity from the nearest recorded one.

        Parity (odd periods share period 1's ends, even periods flip) is exact
        for regulation, playoff OT (ends alternate every period), and
        regular-season OT (period 4 uses period 2's ends, rule 84.2).
        """
        info = self.periods.get(period)
        if info is not None and info.home_defending_side is not None:
            return info.home_defending_side
        for anchor in sorted(self.periods.values(), key=lambda p: abs(p.number - period)):
            if anchor.home_defending_side is None or anchor.period_type == "SO":
                continue
            same_parity = (period - anchor.number) % 2 == 0
            return anchor.home_defending_side if same_parity else _flip(anchor.home_defending_side)
        raise ValueError(f"no defending-side information for game {self.game_id}")

    def side_defended_by(self, period: int, team: str) -> str:
        """Physical side ("left"/"right") the team defends in the period."""
        home_side = self.home_defending_side(period)
        return home_side if team == "home" else _flip(home_side)

    def zone_for_team(
        self,
        period: int,
        x_in: float,
        team: str,
        thresholds: tuple[float, float] = DEFAULT_ZONE_THRESHOLDS,
    ) -> str:
        """Team-relative zone of an x position during a period."""
        side = classify_side_x(x_in, thresholds)
        if side == SIDE_NEUTRAL:
            return ZONE_NEUTRAL
        return ZONE_DEFENSIVE if side == self.side_defended_by(period, team) else ZONE_OFFENSIVE

    def end_owner(self, period: int, side: str) -> str | None:
        """Which team ("home"/"away") defends a physical side; None for neutral."""
        if side == SIDE_NEUTRAL:
            return None
        return "home" if self.side_defended_by(period, "home") == side else "away"
