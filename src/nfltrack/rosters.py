"""Who could be on the field: public game-day rosters, from the free nflverse data.

The NFL tracking also lists the players, but only the 22 who were in the play. Using that
would give away the answers.
"""

from __future__ import annotations

import urllib.request
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

from nfltrack.data import DATA, start_time

HOMES = Path(__file__).resolve().parents[2] / "configs" / "home_teams.yaml"
SOURCE = "https://github.com/nflverse/nflverse-data/releases/download"  # CC BY 4.0
LONGEST_GAME = pd.Timedelta(hours=5)


def _table(folder: str, name: str) -> pd.DataFrame:
    saved = DATA / "tables" / name
    if not saved.exists():
        saved.parent.mkdir(parents=True, exist_ok=True)
        part = saved.with_suffix(".part")
        urllib.request.urlretrieve(f"{SOURCE}/{folder}/{name}", part)
        part.replace(saved)
    return pd.read_csv(saved, low_memory=False)


@lru_cache(maxsize=1)
def _games() -> pd.DataFrame:
    games = _table("schedules", "games.csv")
    local = pd.to_datetime(games["gameday"] + " " + games["gametime"].fillna("13:00"))
    games["kickoff"] = local.dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    return games


@lru_cache(maxsize=4)
def _players(season: int) -> pd.DataFrame:
    return _table("weekly_rosters", f"roster_weekly_{season}.csv")


def game(home: str, when: pd.Timestamp) -> pd.Series:
    """The game being played at `home` at this moment."""
    games = _games()
    since = when - games["kickoff"]
    now = games[(games["home_team"] == home) & since.between(pd.Timedelta(0), LONGEST_GAME)]
    if len(now) != 1:
        raise KeyError(f"No single game at {home} on {when:%Y-%m-%d}")
    return now.iloc[0]


def rosters(play: str) -> tuple[dict[int, str], dict[int, str]] | None:
    """Number and name of everyone dressed for the two teams, or None if we were not told.

    Which of the two is in light jerseys is left for the numbers themselves to show.
    """
    home = yaml.safe_load(HOMES.read_text()).get(play)
    if home is None:
        return None
    this = game(home, start_time(play))
    players = _players(int(this["season"]))
    dressed = players[
        (players["week"] == this["week"])
        & (players["status"] == "ACT")
        & players["jersey_number"].notna()
    ]
    teams = [dressed[dressed["team"] == t] for t in (this["home_team"], this["away_team"])]
    if min(len(t) for t in teams) == 0:
        raise KeyError(f"No roster for {this['away_team']} at {this['home_team']}")
    numbers = [t["jersey_number"].astype(int) for t in teams]
    return tuple(
        dict(zip(n, t["full_name"], strict=True)) for n, t in zip(numbers, teams, strict=True)
    )
