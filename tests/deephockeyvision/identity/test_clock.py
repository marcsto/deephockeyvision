import json

import pytest

from deephockeyvision.identity.clock import resolve_clock


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def base(tmp_path):
    fullseason = tmp_path / "2024-2025" / "fullseason"
    obs = [
        {"video_time_sec": t, "raw_time_seconds": 893 - t, "candidate_time_seconds": None}
        for t in range(0, 12)
    ]
    # OCR spikes must be rejected.
    obs[3]["raw_time_seconds"] = 55
    obs[7]["raw_time_seconds"] = None  # falls back to candidate (also junk)
    obs[7]["candidate_time_seconds"] = 550
    _write(
        fullseason / "intermediate" / "temporal_alignment" / "clock_ocr" / "2024020049_526.json",
        {"status": "ok", "observations": obs},
    )
    _write(
        fullseason / "play_by_play" / "2024020049.json",
        {
            "gameType": 2,
            "plays": [
                {"eventId": 526, "periodDescriptor": {"number": 2, "periodType": "REG"}},
                {"eventId": 900, "periodDescriptor": {"number": 4, "periodType": "OT"}},
            ],
        },
    )
    _write(
        fullseason / "intermediate" / "temporal_alignment" / "clock_ocr" / "2024020049_900.json",
        {"status": "ok", "observations": obs},
    )
    return tmp_path


def test_resolve_clock_regulation(base):
    clock = resolve_clock("2024020049_526", base_directory=base)
    assert clock.valid
    assert clock.period == 2
    assert clock.period_length_sec == 1200.0
    assert clock.remaining_at(0.0) == pytest.approx(893.0, abs=0.5)
    assert clock.elapsed_at(3.0) == pytest.approx(1200 - 890, abs=0.5)
    assert clock.inliers == 10  # two junk observations rejected


def test_resolve_clock_regular_season_ot(base):
    clock = resolve_clock("2024020049_900", base_directory=base)
    assert clock.valid
    assert clock.period == 4
    assert clock.period_length_sec == 300.0


def test_resolve_clock_missing_inputs(base):
    clock = resolve_clock("2024020049_777", base_directory=base)
    assert not clock.valid
    assert clock.notes
