"""Game situation (strength) intervals for zone-exit claims.

Moved verbatim from ``deephockeyvision.events.exit_features`` on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations

from deephockeyvision.events.period_clock import _absolute_second, _period_length_s


EXIT_FEATURES_VERSION = "exit_features_v001"


FIVE_V_FIVE = "1551"


def _situations(pbp: dict, game_type: int):
    times, codes, faceoffs = [], [], []
    for play in pbp.get("plays") or []:
        per = (play.get("periodDescriptor") or {}).get("number")
        rem = play.get("timeRemaining")
        if per is None or rem is None:
            continue
        try:
            m, s = rem.split(":")
            t = _absolute_second(per, int(m) * 60 + int(s), game_type)
        except Exception:  # noqa: BLE001
            continue
        if t is None:
            continue
        sit = play.get("situationCode")
        if sit is not None:
            times.append(t)
            codes.append(sit)
        if play.get("typeDescKey") == "faceoff":
            faceoffs.append(t)
    order = sorted(range(len(times)), key=lambda i: times[i])
    return [times[i] for i in order], [codes[i] for i in order], sorted(faceoffs)
