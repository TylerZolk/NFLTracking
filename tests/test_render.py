import numpy as np

from nfltrack import field
from nfltrack.render import TEAM_COLOURS, Dot, draw_field, to_pixels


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
