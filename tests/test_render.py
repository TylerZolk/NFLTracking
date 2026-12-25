import numpy as np
import pandas as pd

from nfltrack import field
from nfltrack.render import TEAM_COLOURS, Dot, draw_field, play_frames, to_pixels


def test_dot_lands_where_the_player_is():
    image = draw_field([Dot(60, 20, team="light")])
    px, py = to_pixels(60, 20, 10.0)
    assert tuple(int(c) for c in image[py, px]) == TEAM_COLOURS["light"]


def test_y_zero_is_the_bottom_sideline():
    assert to_pixels(0, 0, 10)[1] > to_pixels(0, field.WIDTH, 10)[1]


def test_drawing_does_not_mark_the_shared_background():
    before = draw_field([])
    draw_field([Dot(60, 20, "12", 14.0, "dark")], caption="play")
    assert np.array_equal(before, draw_field([]))


def test_a_guessed_position_is_a_ring_and_has_no_box_on_the_video():
    row = {"frame": 0, "x": 60.0, "y": 20.0, "speed_mph": 5.0, "team": "light", "number": -1}
    row |= {"x1": 300.0, "y1": 200.0, "x2": 340.0, "y2": 280.0, "hidden": False}
    guess = row | dict.fromkeys(("x1", "y1", "x2", "y2"), np.nan) | {"hidden": True}
    clip = [(0, np.zeros((720, 1280, 3), np.uint8))]
    (seen,), (guessed,) = (play_frames(clip, pd.DataFrame([r]), 60.0, "play") for r in (row, guess))
    assert seen[:720].any() and not guessed[:720].any()
    ring = draw_field([Dot(60, 20, team="light", hidden=True)])
    px, py = to_pixels(60, 20, 10.0)
    assert not np.array_equal(ring, draw_field([]))
    assert tuple(int(c) for c in ring[py, px]) != TEAM_COLOURS["light"]
