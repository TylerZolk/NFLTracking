import pandas as pd
import pytest

from nfltrack import data, rosters

GAMES = """season,week,gameday,gametime,home_team,away_team
2021,3,2021-09-26,13:00,BUF,WAS
2021,3,2021-09-26,20:20,SF,GB
2021,4,2021-10-03,13:00,BUF,HOU
"""
PLAYERS = """week,team,status,jersey_number,full_name
3,BUF,ACT,17,Home Star
3,BUF,INA,1,Not Dressed
3,BUF,ACT,,No Number
4,BUF,ACT,99,Next Week
3,WAS,ACT,4,Away Star
3,GB,ACT,12,Other Game
"""


@pytest.fixture(autouse=True)
def tables(tmp_path, monkeypatch):
    """A small season on disk, so that nothing is downloaded."""
    (tmp_path / "tables").mkdir()
    (tmp_path / "tables" / "games.csv").write_text(GAMES)
    (tmp_path / "tables" / "roster_weekly_2021.csv").write_text(PLAYERS)
    homes = tmp_path / "homes.yaml"
    homes.write_text("known: BUF\nwrong: SF\n")
    monkeypatch.setattr(rosters, "DATA", tmp_path)
    monkeypatch.setattr(rosters, "HOMES", homes)
    monkeypatch.setattr(rosters, "start_time", lambda play: pd.Timestamp("2021-09-26 18:30Z"))
    for cached in (rosters._games, rosters._players):
        cached.cache_clear()
    yield
    for cached in (rosters._games, rosters._players):
        cached.cache_clear()


def test_home_first_and_only_those_dressed_that_week():
    assert rosters.rosters("known") == ({17: "Home Star"}, {4: "Away Star"})


def test_plays_we_were_not_told_about_have_no_rosters():
    assert rosters.rosters("new") is None


def test_a_wrong_home_team_is_noticed():
    with pytest.raises(KeyError, match="No single game at SF"):
        rosters.rosters("wrong")


def test_every_play_has_a_home_team():
    import yaml

    from nfltrack.cli import BASELINES

    homes = yaml.safe_load((BASELINES / "home_teams.yaml").read_text())
    splits = yaml.safe_load(data.SPLITS.read_text())
    assert set(homes) == {play for plays in splits.values() for play in plays}
    assert all(isinstance(team, str) for team in homes.values())  # A bare NO becomes False.
