import numpy as np
import pytest

from nfltrack import field
from nfltrack.closeup import FIXED, PLACES, TALL, Camera, fit, lag_scores, place, search, turned

SIZE = (1280, 720)
END = Camera(160.0, 26.0, 34.0, np.pi, 0.33, np.log(4200.0), 0.0, *SIZE)


def crowd(seed: int = 0, count: int = 22) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(48, 72, count), rng.uniform(14, 40, count)])


def boxes_for(camera: Camera, spots: np.ndarray, seed: int = 0, noise: float = 2.0) -> np.ndarray:
    """Boxes a detector might give, for whoever is in the picture."""
    rng = np.random.default_rng(seed)
    feet, tall = camera.to_image(spots)
    feet = feet + rng.normal(0, noise, feet.shape)
    seen = ((feet > 0) & (feet < SIZE)).all(axis=1)
    feet, tall = feet[seen], tall[seen] * rng.uniform(0.85, 1.1, seen.sum())
    wide = tall * 0.4
    return np.column_stack(
        [feet[:, 0] - wide / 2, feet[:, 1] - tall, feet[:, 0] + wide / 2, feet[:, 1]]
    )


def off_by(camera: Camera, spots: np.ndarray) -> float:
    """Typical distance in yards between where people are and where `camera` puts them."""
    feet, _ = END.to_image(spots)
    return float(np.median(np.linalg.norm(camera.to_field(feet) - spots, axis=1)))


def test_pixels_and_field_agree():
    spots = crowd()
    assert END.to_field(END.to_image(spots)[0]) == pytest.approx(spots)


def test_height_in_the_picture_is_right():
    spot = np.array([[60.0, 26.0]])
    feet, tall = END.to_image(spot)
    away = np.array([[*spot[0], TALL]]) - [END.x, END.y, END.z]
    seen = away @ END.axes().T
    head = SIZE[1] / 2 + np.exp(END.zoom) * seen[0, 1] / seen[0, 2]
    assert feet[0, 1] - head == pytest.approx(tall[0], rel=0.05)


def test_finds_a_camera_from_the_people_in_view():
    spots = crowd()
    boxes = boxes_for(END, spots)
    # Three people the wide view missed, and two it saw but the closer view did not.
    extra = boxes_for(END, crowd(9, 3), 9)
    boxes = np.concatenate([boxes[2:], extra])
    found = search(spots, boxes, PLACES["Endzone"], SIZE)
    best = max((fit(c, spots, boxes) for c in found), key=lambda m: m.score)
    assert best.ok
    assert off_by(best.camera, spots) < 0.5


def test_too_few_people_is_not_a_match():
    spots = crowd(count=3)
    match = fit(END, spots, boxes_for(END, spots))
    assert not match.ok
    assert len(match.pairs) == 0


def test_follows_a_turning_camera():
    after = END.moved(END.values + [0, 0, 0, 0.02, -0.01, 0.05, 0])
    corners = np.array([[100, 100], [1100, 100], [1100, 600], [100, 600.0]])
    rays = END.rays(corners) @ after.axes().T
    moved = np.array(SIZE) / 2 + np.exp(after.zoom) * rays[:, :2] / rays[:, 2:]
    motion = field.fit_homography(corners, moved)
    assert turned(END, motion).values == pytest.approx(after.values, abs=1e-3)


def moving_scene(frames: int = 24):
    """Players running while the camera pans. The last frames show almost nobody."""
    rng = np.random.default_rng(1)
    start, velocity = crowd(1), rng.uniform(-0.5, 0.5, (22, 2))
    people, boxes, motion, cameras = {}, {}, {}, {}
    corners = np.array([[100, 100], [1100, 100], [1100, 600], [100, 600.0]])
    for k in range(frames):
        n = 6 * k
        cameras[n] = END.moved(END.values + [0, 0, 0, 0.002 * k, 0, 0, 0])
        people[n] = start + velocity * k
        boxes[n] = boxes_for(cameras[n], people[n], k)
        if k >= frames - 5:
            boxes[n] = boxes[n][:5]
        if k:
            rays = cameras[n - 6].rays(corners) @ cameras[n].axes().T
            moved = np.array(SIZE) / 2 + np.exp(END.zoom) * rays[:, :2] / rays[:, 2:]
            motion[n] = field.fit_homography(corners, moved)
    return people, boxes, motion, cameras


def test_places_every_frame_even_when_few_people_are_left():
    people, boxes, motion, cameras = moving_scene()
    out = place(people, boxes, motion, "Endzone", SIZE)
    assert set(out) == set(boxes)
    for n, match in out.items():
        middle = cameras[n].to_field([[640, 360]])
        assert np.linalg.norm(match.camera.to_field([[640, 360]]) - middle) < 1.5


def test_notices_views_that_are_out_of_step():
    people, boxes, motion, _ = moving_scene()
    matches = place(people, boxes, motion, "Endzone", SIZE)
    late = {n + 12: s for n, s in people.items()}  # The wide view shows it 12 frames later.
    choices = [0, 6, 12, 18]
    scores = lag_scores(late, boxes, matches, choices)
    assert choices[int(scores.argmax())] == 12


def test_a_fixed_camera_stays_put():
    spots = crowd()
    match = fit(END, spots, boxes_for(END, spots), FIXED)
    assert np.abs(match.camera.values[:3] - END.values[:3]).max() < 2
