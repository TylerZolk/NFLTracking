import numpy as np
import pandas as pd
import pytest

from nfltrack import linking
from nfltrack.appearance import COLOURS, KINDS
from nfltrack.jerseys import NUMBERS
from nfltrack.linking import cut, fill, find_players
from tests.test_teams import LOOK

T = np.arange(0, 6, 1 / 30)
FRAME = (T * 60).round().astype(int)


def person(track_id: int, x, y=20.0, outfit="white", kind="player") -> pd.DataFrame:
    """One tracked person. `outfit` may be a list with one for every moment."""
    rng = np.random.default_rng(track_id)
    outfits = np.broadcast_to(outfit, len(T))
    shade = np.array([LOOK[o] for o in outfits], float) + rng.normal(0, 6, (len(T), len(COLOURS)))
    out = pd.DataFrame(shade, columns=COLOURS)
    out = out.assign(frame=FRAME, t=T, track_id=track_id, x=x, y=y)
    out = out.assign(x1=50.0 * track_id, y1=0.0, x2=50.0 * track_id + 20, y2=40.0)
    for k in KINDS:
        out[k] = 0.94 if k == kind else 0.02
    return out


def crowd() -> list[pd.DataFrame]:
    """Five standing players a side, so that both teams' colours can be learnt."""
    light = [person(20 + i, 80.0 + 3 * i, 10.0) for i in range(5)]
    return light + [person(30 + i, 80.0 + 3 * i, 40.0, "navy") for i in range(5)]


def table(*people: pd.DataFrame) -> pd.DataFrame:
    out = pd.concat([*people, *crowd()]).sort_values(["track_id", "t"], ignore_index=True)
    return out.assign(detection=np.arange(len(out))[::-1])  # Not the row number.


def looks(tracks: pd.DataFrame, *seen: tuple) -> pd.DataFrame:
    """Readings from (track_id, seconds, number), each by a different person if not told."""
    rows = []
    for track_id, seconds, number, *person_ in seen:
        g = tracks[tracks["track_id"] == track_id]
        row = g.iloc[(g["t"] - seconds).abs().argmin()]
        rows.append({"detection": row["detection"], "view": "Endzone", "margin": 1.0})
        rows[-1] |= dict.fromkeys(NUMBERS, 0.0) | {"person": person_[0] if person_ else -1}
        if number is not None:
            rows[-1][f"n{number}"] = 0.95
    return pd.DataFrame(rows, columns=["detection", "view", "person", "margin", *NUMBERS])


def find(tracks: pd.DataFrame, *seen: tuple, rosters=None) -> pd.DataFrame:
    return find_players(tracks, cut(tracks), looks(tracks, *seen), rosters)


def who_is_at(found: pd.DataFrame, x, y=20.0) -> list[int]:
    """The ids of whoever is at this place, over the clip."""
    true = pd.DataFrame({"frame": FRAME, "tx": x, "ty": y})
    near = found.merge(true, on="frame")
    near = near[np.hypot(near["x"] - near["tx"], near["y"] - near["ty"]) < 0.3]
    return near.sort_values("t")["track_id"].tolist()


def test_cuts_both_tracks_where_they_touch():
    tracks = table(person(1, 50 + 2 * T), person(2, 62 - 2 * T))
    piece = pd.Series(cut(tracks)).groupby(tracks["track_id"]).nunique()
    assert piece[[1, 2]].tolist() == [2, 2]
    assert (piece[piece.index > 2] == 1).all()
    ends = tracks.groupby(cut(tracks))["t"].max()
    assert np.isclose(ends, 3.0, atol=0.05).sum() == 2


def test_cuts_a_track_beside_one_that_starts():
    late = person(2, 50.5)
    tracks = table(person(1, 50.0), late[late["t"] > 4])
    assert pd.Series(cut(tracks))[tracks["track_id"] == 1].nunique() >= 2


def test_cuts_at_a_gap():
    whole = person(1, 50.0)
    tracks = table(whole[(T < 2) | (T > 3)])
    assert pd.Series(cut(tracks))[tracks["track_id"] == 1].nunique() == 2


def test_everyone_is_found_once_with_the_right_team():
    found = find(table())
    assert found["track_id"].nunique() == 10
    assert set(found[found["y"] == 10]["team"]) == {"light"}
    assert set(found[found["y"] == 40]["team"]) == {"dark"}
    assert not found.duplicated(["track_id", "frame"]).any()


def test_joins_a_player_who_was_lost_for_a_moment():
    whole = person(1, 50 + 2 * T)
    tracks = table(whole[T < 2], whole[T > 3].assign(track_id=2))
    assert len(set(who_is_at(find(tracks), 50 + 2 * T))) == 1


def test_does_not_join_different_places():
    tracks = table(person(1, 30.0)[T < 2], person(2, 60.0)[T > 2.5])
    found = find(tracks)
    assert not set(who_is_at(found, 30.0)) & set(who_is_at(found, 60.0))


def swapped(second: str) -> tuple:
    """Two people run through each other after 3 seconds, and the tracker mixes them up.

    The first wears white. Returns the tracks and where each person really was.
    """
    a, b, late = 50 + 2 * T, 62 - 2 * T, T > 3
    one = person(1, np.where(late, b, a), 20.0, np.where(late, second, "white"))
    two = person(2, np.where(late, a, b), 20.0, np.where(late, "white", second))
    return table(one, two), a, b


def test_opponents_who_were_swapped_are_swapped_back():
    tracks, a, b = swapped("navy")
    found = find(tracks)
    away = (T < 2.8) | (T > 3.2)  # Where they meet it does not matter.
    for true, team in ((a, "light"), (b, "dark")):
        g = found[found["y"] == 20.0]
        g = g[away[g["frame"] // 2] & np.isclose(g["x"], true[g["frame"] // 2])]
        assert len(g) == away.sum()
        assert g["track_id"].nunique() == 1
        assert g["team"].unique().tolist() == [team]


def test_teammates_who_were_swapped_are_told_apart_by_their_numbers():
    tracks, a, b = swapped("white")
    seen = [(1, s, 55) for s in (0.5, 1, 1.5)] + [(1, s, 54) for s in (4, 4.5, 5)]
    seen += [(2, s, 54) for s in (0.5, 1, 1.5)] + [(2, s, 55) for s in (4, 4.5, 5)]
    found = find(tracks, *seen)
    for number, true in ((55, a), (54, b)):
        g = found[found["number"] == number]
        assert g["track_id"].nunique() == 1
        assert np.abs(g["x"].to_numpy() - true[g["frame"] // 2]).max() < 0.5


def test_two_teammates_cannot_wear_the_same_number_at_once():
    tracks = table(person(1, 40.0), person(2, 60.0))
    found = find(tracks, (1, 1, 12), (1, 2, 12), (2, 1, 12))
    numbers = found.groupby("x")["number"].first()
    assert (numbers[40.0], numbers[60.0]) == (12, -1)


def test_opponents_can():
    tracks = table(person(1, 40.0), person(2, 60.0, outfit="navy"))
    found = find(tracks, (1, 1, 12), (1, 2, 12), (2, 1, 12), (2, 2, 12))
    assert found[found["number"] == 12]["track_id"].nunique() == 2


ROSTERS = ({54: "Dark Dave", 7: "Dark Dan"}, {12: "Light Lee", 55: "Light Lou"})


def test_only_numbers_on_the_roster_count_and_bring_a_name():
    tracks = table(person(1, 40.0), person(2, 60.0, outfit="navy"))
    seen = [(1, 1, 12), (1, 2, 12), (1, 3, 72), (1, 4, 72), (1, 5, 72), (2, 1, 54), (2, 2, 54)]
    named = find(tracks, *seen, rosters=ROSTERS).groupby("x")[["number", "name"]].first()
    assert named.loc[40.0].tolist() == [12, "Light Lee"]
    assert named.loc[60.0].tolist() == [54, "Dark Dave"]


def test_the_closer_view_settles_who_went_where():
    # Two teammates meet and stand together, then leave in opposite directions.
    a = 50 + 2 * np.minimum(T, 2) + 3 * np.maximum(T - 4, 0)
    b = 58 - 2 * np.minimum(T, 2) - 3 * np.maximum(T - 4, 0)
    apart = (T < 1.9) | (T > 4.1)
    one, two = person(1, a, 20.0)[apart], person(2, b, 20.4)[apart]
    tracks = table(one, two)
    for swap in (False, True):
        seen = [(k, s, None, k) for k in (1, 2) for s in (1.2, 1.5, 1.8)]
        seen += [(k, s, None, 3 - k if swap else k) for k in (1, 2) for s in (4.2, 4.5, 4.8)]
        found = find(tracks, *seen)
        first = found[found["frame"] == 60].set_index("x")["track_id"]
        last = found[found["frame"] == 340].set_index("x")["track_id"]
        same = (
            first[first.index[first.index < 55]].iloc[0]
            == last[last.index[last.index > 55]].iloc[0]
        )
        assert same != swap


def test_a_number_seen_once_is_not_sure_enough_to_show():
    tracks = table(person(1, 40.0))
    assert set(find(tracks, (1, 1, 12))["number"]) == {-1}
    assert set(find(tracks, (1, 1, 12), (1, 2, 12))["number"]) == {-1, 12}
    argued = [(1, 1, 12), (1, 2, 12), (1, 3, 72)]
    assert set(find(tracks, *argued)["number"]) == {-1}


def test_a_referee_does_not_fill_an_empty_place():
    officials = [person(1 + i, 30.0 + 4 * i, 25.0, "stripes", "official") for i in range(3)]
    found = find(table(*officials))
    assert not (found["y"] == 25.0).any()


def test_never_more_than_eleven_a_side():
    extra = [person(1 + i, 30.0 + 3 * i, 25.0) for i in range(8)]
    found = find(table(*extra))
    assert found[found["team"] == "light"].groupby("frame").size().max() == 11


def test_numbers_are_given_up_if_there_is_no_time(monkeypatch):
    real, asked = linking._flow, []

    def slow(*args):
        asked.append(len(args[-1]))
        return None if len(args[-1]) > 2 else real(*args)

    monkeypatch.setattr(linking, "_flow", slow)
    found = find(table(person(1, 40.0)), (1, 1, 12), (1, 2, 12))
    assert asked[0] > 2 and asked[1:] == [2]
    assert found["track_id"].nunique() == 11
    assert (found["number"] == -1).all()


def test_fills_short_gaps_only():
    whole = person(1, 50 + 2 * T).assign(team="light", number=12, name="Lee", detection=5)
    seen = whole[(T < 1) | ((T > 1.5) & (T < 3)) | (T > 4.5)]
    out = fill(seen, 2)
    guessed = out[out["hidden"]]
    assert guessed["t"].between(1, 1.5).all()
    assert len(guessed) == pytest.approx(15, abs=1)
    assert guessed["x"].to_numpy() == pytest.approx(50 + 2 * guessed["t"].to_numpy(), abs=0.02)
    assert (guessed["number"] == 12).all() and (guessed["detection"] == -1).all()
    assert not out.duplicated(["track_id", "frame"]).any()
