"""Separate located possession changes from unresolved observation gaps.

This does not change the frozen heuristic, possession states, or silver truth.
A change of endpoint team across unknown time implies at least one change,
but cannot identify a unique loss instant, losing player, or intervening path.
"""

from __future__ import annotations

import math

EVENT_EVIDENCE_VERSION = "possession_event_evidence_v001"


def partition_events(events: list[dict]) -> tuple[list[dict], list[dict]]:
    attributed, uncertain = [], []
    for event in events:
        if "no_call_gap_s" not in event:
            raise ValueError("Possession event lacks observation-gap evidence; re-decode it")
        row = dict(event)
        gap = float(row["no_call_gap_s"])
        if (not all(math.isfinite(float(row[k])) for k in ("no_call_gap_s", "gap_s", "t_loss"))
                or gap < 0 or gap > row["gap_s"] + 1e-6):
            raise ValueError("Invalid no-call duration or event times")
        row["attribution_status"] = "unresolved_gap" if gap > 0 else "sequence_supported"
        row["time_interval_sec"] = [row["t_loss"], round(row["t_loss"] + row["gap_s"], 3)]
        (uncertain if gap > 0 else attributed).append(row)
    return attributed, uncertain


def attributed_stream(pred: dict) -> dict:
    """Score only attributed events; uncertainty remains visible as abstention.

    Truth is never filtered. Precision gains cannot conceal recall loss.
    State/WHO scoring is identical to the full stream.
    """
    events, uncertain = partition_events(pred["events"])
    return {**pred, "events": events, "uncertain_transfers": uncertain,
            "event_evidence_version": EVENT_EVIDENCE_VERSION}
