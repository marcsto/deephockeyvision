import pytest

from deephockeyvision.identity.game_roster import GameRoster


@pytest.fixture
def boxscore() -> dict:
    def stats_row(player_id, sweater, position):
        return {"playerId": player_id, "sweaterNumber": sweater, "position": position, "name": {"default": f"P. Player{player_id}"}}

    return {
        "id": 2024020007,
        "awayTeam": {"id": 5, "abbrev": "PIT"},
        "homeTeam": {"id": 7, "abbrev": "BUF"},
        "playerByGameStats": {
            "awayTeam": {
                "forwards": [stats_row(8471215, 71, "C")],
                "defense": [stats_row(8475208, 58, "D")],
                "goalies": [stats_row(8482446, 30, "G")],
            },
            "homeTeam": {
                "forwards": [stats_row(8484145, 9, "L")],
                "defense": [],
                "goalies": [stats_row(8480045, 1, "G")],
            },
        },
    }


@pytest.fixture
def roster_pool() -> dict:
    def roster_row(player_id, height, weight, shoots, first, last):
        return {
            "id": player_id,
            "heightInInches": height,
            "weightInPounds": weight,
            "shootsCatches": shoots,
            "firstName": {"default": first},
            "lastName": {"default": last},
            "birthDate": "1986-07-31",
            "headshot": f"https://assets.nhle.com/mugs/nhl/{player_id}.png",
        }

    return {
        "forwards": [roster_row(8471215, 75, 195, "L", "Evgeni", "Malkin")],
        "defensemen": [roster_row(8475208, 72, 191, "R", "Kris", "Letang")],
        "goalies": [],
    }


def test_join_and_attributes(boxscore, roster_pool):
    roster = GameRoster.from_payloads(boxscore, [roster_pool])
    assert roster.game_id == "2024020007"
    assert roster.team_abbrevs == {"home": "BUF", "away": "PIT"}
    assert roster.team_ids == {"home": 7, "away": 5}
    assert roster.counts == {"dressed": 5, "with_attributes": 2}

    malkin = roster.get(8471215)
    assert malkin is not None
    assert malkin.sweater_number == 71
    assert malkin.team_side == "away"
    assert malkin.height_in == 75.0
    assert malkin.weight_lb == 195.0
    assert malkin.shoots_catches == "L"
    assert malkin.name == "Evgeni Malkin"  # roster name preferred over boxscore abbreviation

    # No roster entry: attributes None, boxscore name kept.
    sabre = roster.get(8484145)
    assert sabre.height_in is None
    assert sabre.name == "P. Player8484145"


def test_pool_priority(boxscore, roster_pool):
    fallback = {
        "forwards": [{"id": 8471215, "heightInInches": 99, "weightInPounds": 999, "shootsCatches": "R"}],
        "defensemen": [],
        "goalies": [{"id": 8482446, "heightInInches": 76, "weightInPounds": 205, "shootsCatches": "L"}],
    }
    roster = GameRoster.from_payloads(boxscore, [roster_pool, fallback])
    assert roster.get(8471215).height_in == 75.0  # first pool wins
    assert roster.get(8482446).height_in == 76.0  # fallback fills the gap


def test_sparse_row_filled_by_later_pool(boxscore, roster_pool):
    # A traded player: all_roster has a null/empty row, bios has the real data.
    sparse = {
        "forwards": [{"id": 8484145, "heightInInches": None, "weightInPounds": None, "shootsCatches": ""}],
        "defensemen": [],
        "goalies": [],
    }
    bios_payload = {
        "data": [
            {"playerId": 8484145, "height": 73, "weight": 190, "shootsCatches": "R", "birthDate": "2003-01-01"}
        ]
    }
    from deephockeyvision.identity.game_roster import bios_payload_to_pool

    roster = GameRoster.from_payloads(boxscore, [roster_pool, sparse, bios_payload_to_pool(bios_payload)])
    player = roster.get(8484145)
    assert player.height_in == 73.0
    assert player.weight_lb == 190.0
    assert player.shoots_catches == "R"
    # And an all-empty attrs row alone must normalize '' -> None.
    roster2 = GameRoster.from_payloads(boxscore, [sparse])
    assert roster2.get(8484145).shoots_catches is None


def test_queries(boxscore, roster_pool):
    roster = GameRoster.from_payloads(boxscore, [roster_pool])
    assert [p.player_id for p in roster.goalies("home")] == [8480045]
    assert len(roster.dressed("away")) == 3
    assert roster.by_sweater("away", 71).player_id == 8471215
    assert roster.by_sweater("home", 71) is None
    assert roster.side_of_team_id(5) == "away"
    assert roster.side_of_team_id(99) is None

    coverage = roster.attribute_coverage()
    assert coverage["height_in"] == pytest.approx(2 / 5)
    assert coverage["shoots_catches"] == pytest.approx(2 / 5)
