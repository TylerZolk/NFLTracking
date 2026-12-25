import numpy as np
import pandas as pd

from nfltrack.appearance import COLOURS, KINDS
from nfltrack.teams import clearness, sort_people
from nfltrack.track import finish, rejoin

LOOK = {  # Brightness, then two hue numbers, for the helmet, jersey and legs.
    "white": [200, 128, 128, 5, 210, 128, 128, 5, 190, 128, 128, 5],
    "navy": [70, 130, 100, 5, 60, 130, 100, 5, 180, 128, 128, 5],
    "stripes": [60, 128, 128, 5, 130, 128, 128, 40, 40, 128, 128, 5],
    "coat": [90, 128, 128, 5, 40, 128, 128, 5, 50, 128, 128, 5],
}


def person(track_id, looks, kind="player", y=20.0, x=30.0, seconds=4.0, seed=0):
    """One tracked person. `looks` is a list of outfits, shared equally over the clip."""
    rng = np.random.default_rng(seed + track_id)
    t = np.arange(0, seconds, 1 / 30)
    which = np.minimum((t / seconds * len(looks)).astype(int), len(looks) - 1)
    shade = np.array([LOOK[k] for k in looks], float)[which] + rng.normal(0, 6, (len(t), 12))
    out = pd.DataFrame(shade, columns=COLOURS)
    out = out.assign(frame=(t * 60).round().astype(int), t=t, track_id=track_id, x=x, y=y)
    out = out.assign(x1=50.0 * track_id, y1=0.0, x2=50.0 * track_id + 20, y2=40.0)
    for k in KINDS:
        out[k] = 0.94 if k == kind else 0.02
    return out


def crowd():
    light = [person(i, ["white"], x=30 + 3 * i) for i in range(5)]
    dark = [person(i, ["navy"], x=30 + 3 * i) for i in range(5, 10)]
    officials = [person(i, ["stripes"], "official", x=30 + 3 * i) for i in range(10, 13)]
    return light + dark + officials


def teams_by_x(people):
    return people.groupby("x")["team"].agg(lambda s: "/".join(s.unique())).tolist()


def test_finds_both_teams_and_the_officials():
    out = sort_people(pd.concat(crowd()))
    assert teams_by_x(out) == ["light"] * 5 + ["dark"] * 5 + ["official"] * 3
    assert out["track_id"].nunique() == 13


def test_staff_on_the_sideline_do_not_become_a_team():
    # As many staff as players of either team, all dressed alike and taken for players.
    staff = [person(i, ["coat"], y=0.5, x=30 + 3 * i) for i in range(13, 25)]
    out = sort_people(pd.concat(crowd() + staff))
    assert teams_by_x(out)[:10] == ["light"] * 5 + ["dark"] * 5


def test_swapped_tracks_are_cut_and_put_back_together():
    a = person(13, ["white", "navy"], x=np.nan)
    b = person(14, ["navy", "white"], x=np.nan)
    # Two players stand 1 yard apart, and the tracker swaps them halfway.
    half = len(a) // 2
    a["x"], b["x"] = [90.0] * half + [91.0] * half, [91.0] * half + [90.0] * half
    out = finish(rejoin(sort_people(pd.concat([*crowd(), a, b]))))
    pair = out[out["x"] > 89]
    assert pair["track_id"].nunique() == 2
    for _, g in pair.groupby("track_id"):
        assert g["team"].nunique() == 1
        assert np.ptp(g["x"]) < 0.3
        assert np.ptp(g["t"]) > 3.5


def test_the_cable_camera_is_not_a_player_when_the_classifier_leans_that_way():
    camera = person(13, ["navy"], "camera", x=80.0).assign(player=0.38, camera=0.58)
    out = sort_people(pd.concat([*crowd(), camera]))
    assert out[out["x"] == 80.0]["team"].unique().tolist() == ["camera"]


def test_only_one_person_can_be_the_camera():
    camera = person(13, ["navy"], "camera", x=80.0)
    crouching = person(14, ["navy"], "camera", x=90.0).assign(player=0.38, camera=0.58)
    out = sort_people(pd.concat([*crowd(), camera, crouching]))
    assert out[out["x"] == 80.0]["team"].unique().tolist() == ["camera"]
    assert out[out["x"] == 90.0]["team"].unique().tolist() == ["dark"]


def test_a_brief_flash_of_the_wrong_colour_does_not_cut_a_track():
    odd = person(13, ["white"], x=80.0)
    odd.loc[50:53, COLOURS] = np.array(LOOK["navy"], float)
    out = sort_people(pd.concat([*crowd(), odd]))
    assert out[out["x"] == 80.0]["track_id"].nunique() == 1


def test_clearness_counts_only_people_in_front():
    boxes = pd.DataFrame(
        {"frame": 0, "x1": [0.0, 5, 100], "y1": [0.0, 10, 0], "x2": [10.0, 15, 110],
         "y2": [20.0, 30, 20]}
    )  # fmt: skip
    assert clearness(boxes).tolist() == [0.75, 1.0, 1.0]


def test_nobody_to_sort():
    nobody = person(0, ["white"]).iloc[:0]
    assert "team" in sort_people(nobody)
