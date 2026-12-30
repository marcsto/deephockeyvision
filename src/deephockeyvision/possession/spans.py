"""Looking up the labelled state span that covers an instant.

Moved verbatim from ``deephockeyvision.possession.scorecard`` on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations



def _span_at(spans: list[dict], t: float) -> dict | None:
    for s in spans:
        if s["t0"] - 1e-9 <= t < s["t1"]:
            return s
    return None
