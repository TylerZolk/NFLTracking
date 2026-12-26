from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from nfltrack import field
from nfltrack.calibrate import FieldMap, Lens
from nfltrack.detect import OVERLAP, tile_starts
from nfltrack.evaluate import align, evaluate
from nfltrack.track import feet, finish, link, rejoin
from tests.test_calibrate import SIZE, camera
from tests.test_evaluate import as_prediction

SPF = 1 / 59.94


def scene(n_frames: int = 90, seed: int = 0):
    """Ten running players seen by a panning camera, as detector boxes."""
    rng = np.random.default_rng(seed)
    start = np.array([(40 + 8 * (i % 5), 15 + 20 * (i // 5)) for i in range(10)], float)
    velocity = rng.uniform(-3, 3, (10, 2))
    maps, boxes, truth = {}, [], []
    for k in range(n_frames):
        frame, t = 2 * k, 2 * k * SPF
        maps[frame] = FieldMap(camera(pan=0.15 * k), Lens(0.015, *SIZE))
        spots = start + velocity * t
        for i, (u, v) in enumerate(maps[frame].to_image(spots)):
            boxes.append((frame, u - 9, v - 40, u + 9, v, 0.6))
            truth.append((t, i, *spots[i], np.linalg.norm(velocity[i]) * 3600 / 1760))
    detections = pd.DataFrame(boxes, columns=["frame", "x1", "y1", "x2", "y2", "confidence"])
    return detections, maps, pd.DataFrame(truth, columns=["t", "player_id", "x", "y", "speed_mph"])


def test_feet_are_the_bottom_centre():
    assert feet([[10, 20, 30, 80]]).tolist() == [[20, 80]]


def test_tracks_players_through_a_camera_pan():
    detections, maps, truth = scene()
    report = evaluate(truth, finish(rejoin(link(detections, maps, SPF))))
    assert report.coverage > 0.93  # The first few frames confirm each track.
    assert report.identity_switches == 0
    assert report.median_position_error_yd < 0.05
    assert report.median_speed_error_mph < 0.2


def test_people_beyond_the_sideline_are_ignored():
    detections, maps, _ = scene(30)
    outside = []
    for frame, view in maps.items():
        u, v = view.to_image([[60.0, -1.5]])[0]
        outside.append((frame, u - 9, v - 40, u + 9, v, 0.9))
    extra = pd.DataFrame(outside, columns=detections.columns)
    tracked = link(pd.concat([detections, extra]), maps, SPF)
    assert tracked["track_id"].nunique() == 10
    assert field.on_field(tracked[["x", "y"]].to_numpy(), 0.7).all()


def test_rejoins_a_player_hidden_for_a_moment():
    t = np.arange(0, 4, 1 / 30)
    seen = (t < 1.5) | (t > 2.2)
    g = pd.DataFrame({"t": t, "x": 30 + 5 * t, "y": 20.0})[seen]
    g["track_id"] = np.where(g["t"] < 1.5, 1, 2)
    assert rejoin(g)["track_id"].unique().tolist() == [1]


def test_does_not_join_different_places():
    t = np.arange(0, 4, 1 / 30)
    g = pd.DataFrame({"t": t, "x": np.where(t < 2, 30.0, 45.0), "y": 20.0})
    g["track_id"] = np.where(t < 2, 1, 2)
    assert rejoin(g)["track_id"].nunique() == 2


def test_brief_overlapping_tracks_do_not_follow_each_other():
    # Each ends within the allowed overlap of the other's start, so either could come first.
    t = np.arange(6) / 30
    a = pd.DataFrame({"t": t, "x": 30.0, "y": 20.0, "track_id": 1})
    b = pd.DataFrame({"t": t + 1 / 30, "x": 30.5, "y": 20.0, "track_id": 2})
    assert rejoin(pd.concat([a, b]))["track_id"].unique().tolist() == [1]


@pytest.mark.parametrize("low, high, size", [(0, 1920, 560), (100, 700, 420), (0, 300, 420)])
def test_tiles_cover_everything_and_overlap(low, high, size):
    starts = tile_starts(low, high, size)
    assert starts[0] == low
    assert starts[-1] + size >= high
    assert all(b - a <= size - OVERLAP for a, b in pairwise(starts))


@pytest.mark.parametrize("rotated, shift", [(False, 0.0), (True, 0.3), (False, -0.42)])
def test_alignment_recovers_direction_and_timing(rotated, shift):
    t = np.round(np.arange(80) / 10, 3)
    rng = np.random.default_rng(3)
    rows = []
    for p in range(12):
        # Players must change pace: at constant speed a time shift is invisible.
        phase, swing = rng.uniform(0, 6), rng.uniform(2, 5)
        x, y = 40 + 3 * p + swing * np.sin(t * 1.3 + phase), 5 + 3.6 * p + 2 * np.cos(t + phase)
        rows.append(pd.DataFrame({"t": t, "player_id": p, "x": x, "y": y, "speed_mph": 5.0}))
    truth = pd.concat(rows, ignore_index=True)
    predicted = as_prediction(truth).assign(t=truth["t"] - shift)
    if rotated:
        predicted["x"], predicted["y"] = 120 - predicted["x"], field.WIDTH - predicted["y"]
    how = align(truth, predicted)
    assert how.rotated == rotated
    assert how.shift_seconds == pytest.approx(shift, abs=0.03)
    assert how.typical_miss_yd < 0.15
