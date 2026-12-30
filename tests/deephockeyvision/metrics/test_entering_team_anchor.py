"""entering_team_anchor joins puck and player samples that are one frame apart."""
from deephockeyvision.metrics.entry_typing import ProdPuck, entering_team_anchor


def _tracks(offset):
    frames = lambda x: [{"video_time_sec": round(10.0 + k / 15.0 + offset, 4), "x_in": x, "y_in": 450.0} for k in range(30)]
    return [{"team": "home", "frames": frames(1000.0)}, {"team": "away", "frames": frames(1200.0)}]


def _puck():
    return ProdPuck({"frames": [{"t": round(10.0 + k / 15.0, 4), "x": 1010.0, "y": 450.0, "state": "tracked"} for k in range(30)],
                     "segments": []})


def test_same_lattice():
    assert entering_team_anchor(_puck(), _tracks(0.0), 11.5, "home") == "attacking"
    assert entering_team_anchor(_puck(), _tracks(0.0), 11.5, "away") == "defending"


def test_one_frame_off_lattice_still_joins():
    assert entering_team_anchor(_puck(), _tracks(1 / 60.0), 11.5, "home") == "attacking"


def test_far_off_lattice_stays_unknown():
    assert entering_team_anchor(_puck(), _tracks(0.033), 11.5, "home") == "unknown"
