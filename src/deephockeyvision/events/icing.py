"""Icing windows and goal-depth constants used to type zone exits.

Moved verbatim from ``deephockeyvision.events.exit_possession_labels`` on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations



GOAL_DEPTH_IN = 1380.0     # far goal line, both sides (blue 900/1500)


ICING_WINDOW_S = 8.0       # icing whistle lags the chip


def _game_type(game_id: str) -> int:
    try:
        return int(str(game_id)[4:6])
    except Exception:  # noqa: BLE001
        return 2


def icing_abs_times(plays: list, game_type: int) -> list[float]:
    """Absolute game-seconds of every icing stoppage in a PBP payload."""
    from deephockeyvision.events.period_clock import _absolute_second

    out = []
    for p in plays or []:
        if p.get("typeDescKey") != "stoppage":
            continue
        if "icing" not in str((p.get("details") or {}).get("reason") or ""):
            continue
        period = (p.get("periodDescriptor") or {}).get("number")
        rem = p.get("timeRemaining")
        try:
            mm, ss = str(rem).split(":")
            rem_s = int(mm) * 60 + int(ss)
        except Exception:  # noqa: BLE001
            continue
        t = _absolute_second(period, rem_s, game_type)
        if t is not None:
            out.append(t)
    return out
