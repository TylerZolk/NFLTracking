import numpy as np
import pytest

from nfltrack import field


def camera(pan: float = 0.0) -> np.ndarray:
    """Field-to-image homography for a camera high on the sideline, looking down."""
    height, distance, focal = 25.0, 40.0, 1400.0
    eye = np.array([60.0, -distance, height])
    forward = np.array([60.0 + pan, field.WIDTH / 2, 0.0]) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack([right, down, forward])
    k = np.array([[focal, 0, 640], [0, focal, 360], [0, 0, 1.0]])
    return k @ np.column_stack([rotation[:, 0], rotation[:, 1], -rotation @ eye])


FOUR = np.array([[50, field.HASH_NEAR], [70, field.HASH_NEAR], [50, field.WIDTH], [70, 0.0]])


def test_hash_marks_are_18_and_a_half_feet_apart():
    assert (field.HASH_FAR - field.HASH_NEAR) * 3 == pytest.approx(18.5)


@pytest.mark.parametrize("pan", [-20.0, 0.0, 20.0])
def test_field_to_image_and_back(pan):
    to_image = camera(pan)
    to_field = field.fit_homography(field.project(to_image, FOUR), FOUR)
    points = np.array(list(field.landmarks().values()))
    points = points[np.abs(points[:, 0] - 60 - pan) <= 25]
    assert len(points) > 20
    back = field.project(to_field, field.project(to_image, points))
    assert np.abs(back - points).max() < 0.01


def test_more_clicks_average_out_click_error():
    rng = np.random.default_rng(0)
    to_image = camera()
    points = np.array([p for p in field.landmarks().values() if 40 <= p[0] <= 80])
    clicks = field.project(to_image, points) + rng.normal(0, 1.5, (len(points), 2))
    to_field = field.fit_homography(clicks, points)
    error = np.linalg.norm(
        field.project(to_field, field.project(to_image, points)) - points, axis=1
    )
    assert np.median(error) < 0.25


def test_rejects_points_on_one_line():
    points = np.array([[50, 0.0], [50, 10], [50, 20], [50, 30], [50, 40]])
    with pytest.raises(ValueError, match="single line"):
        field.fit_homography(field.project(camera(), points), points)


def test_rejects_too_few_points():
    with pytest.raises(ValueError, match="at least 4"):
        field.fit_homography(FOUR[:3], FOUR[:3])


def test_on_field():
    points = [[60, 20], [-1, 20], [60, 54]]
    assert field.on_field(points).tolist() == [True, False, False]
    assert field.on_field(points, margin=2).tolist() == [True, True, True]
