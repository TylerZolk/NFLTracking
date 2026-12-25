import numpy as np
import pytest

from nfltrack.appearance import (
    COLOURS,
    KINDS,
    PEOPLE,
    colours,
    cut,
    fit_kinds,
    labelled_plays,
    labels,
)
from nfltrack.data import plays


def test_boxes_past_the_picture_edge_are_still_cut():
    image = np.zeros((100, 200, 3), np.uint8)
    crops = cut(image, [[-10, -10, 20, 30], [190, 90, 230, 140], [250, 50, 260, 80]])
    assert [c.shape for c in crops] == [(128, 64, 3)] * 3


@pytest.mark.parametrize("turf", [(60, 140, 60), (120, 60, 20)])
def test_jersey_colour_ignores_what_is_behind(turf):
    crop = np.full((128, 64, 3), turf, np.uint8)
    crop[:, 20:44] = (30, 30, 200)  # Someone in red, on grass and in a blue end zone.
    seen = dict(zip(COLOURS, colours(crop), strict=True))
    assert seen["body_a"] > 180
    assert seen["body_spread"] < 25


def test_learns_kinds_that_differ():
    rng = np.random.default_rng(0)
    kinds = np.repeat(np.arange(len(KINDS)), [200, 40, 10, 20])
    centres = rng.normal(0, 3, (len(KINDS), 30))
    model = fit_kinds(centres[kinds] + rng.normal(0, 1, (len(kinds), 30)), kinds)
    guess = model(centres[kinds] + rng.normal(0, 1, (len(kinds), 30)))
    assert guess.sum(axis=1) == pytest.approx(1)
    assert (guess.argmax(axis=1) == kinds).mean() > 0.95


def test_hand_labels_are_usable_and_never_from_test_plays():
    assert labelled_plays()
    assert not set(labelled_plays()) & set(plays("test"))
    for play in labelled_plays():
        table = labels(play)
        assert set(table["kind"]) <= set(KINDS)
        assert (table["x2"] > table["x1"]).all() and (table["y2"] > table["y1"]).all()
        assert (PEOPLE / f"{play}.csv").exists()
