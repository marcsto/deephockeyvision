"""Absolute game seconds from period and time remaining.

Moved verbatim from another module on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations



def _period_length_s(period: int, game_type: int) -> int:
    if period <= 3:
        return 1200
    if game_type == 2:
        return 300 if period == 4 else 0  # period 5 in regular season = shootout
    return 1200  # playoff overtimes are full periods


def _absolute_second(period: int, remaining_s: int, game_type: int) -> float | None:
    """Absolute game seconds, or None when the clock is not a real instant.

    Fails closed on invalid clocks (period out of range, negative time, or a
    time-remaining above the period length) so a caller that forgets to
    filter cannot reproduce the original defect: a "period 3, 20:48" row
    otherwise yields a plausible-looking second inside an intermission.
    """
    if period is None or remaining_s is None:
        return None
    if period < 1 or period > 9 or remaining_s < 0:
        return None
    length = _period_length_s(period, game_type)
    if length == 0:
        return None  # shootout: not zone play
    if remaining_s > length:
        return None
    start = sum(_period_length_s(p, game_type) for p in range(1, period))
    return start + (length - remaining_s)
