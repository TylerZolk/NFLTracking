import cv2
import numpy as np
import pytest

from nfltrack import field
from nfltrack.calibrate import FieldMap, Lens, follow, refine, start, whiteness

SIZE = (1920, 1080)
SCALE = 16  # Pixels per yard in the painted top-down field.
PAD = 6  # Yards around the field, holding the white border.


def camera(pan: float = 0.0, zoom: float = 1.0) -> np.ndarray:
    """Field-to-image homography for a high camera that sees most of the field."""
    eye = np.array([60.0, -75.0, 45.0])
    forward = np.array([60.0 + pan, field.WIDTH / 2, 0.0]) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward])
    k = np.array([[1900 * zoom, 0, 960], [0, 1900 * zoom, 540], [0, 0, 1.0]])
    h = k @ np.column_stack([rotation[:, 0], rotation[:, 1], -rotation @ eye])
    return h / np.linalg.norm(h)


@pytest.fixture(scope="module")
def painted() -> np.ndarray:
    """A top-down field with turf texture, white lines and a white border."""
    w, h = int((field.LENGTH + 2 * PAD) * SCALE), int((field.WIDTH + 2 * PAD) * SCALE)
    rng = np.random.default_rng(0)
    speckle = cv2.GaussianBlur(rng.normal(0, 40, (h, w)).astype(np.float32), (0, 0), 3)
    image = np.clip(np.array([50, 120, 60]) + speckle[..., None] * 2, 0, 255).astype(np.uint8)

    def px(x, y):
        return round((x + PAD) * SCALE), round((y + PAD) * SCALE)

    white = (235, 240, 235)
    cv2.rectangle(image, px(-2, -2), px(field.LENGTH + 2, field.WIDTH + 2), white, 1)
    for a, b in (
        ((-2, -2), (122, 0)),
        ((-2, field.WIDTH), (122, field.WIDTH + 2)),
        ((-2, -2), (0, field.WIDTH + 2)),
        ((120, -2), (122, field.WIDTH + 2)),
    ):
        cv2.rectangle(image, px(*a), px(*b), white, -1)
    for x in field.YARD_LINES:
        cv2.line(image, px(x, 0), px(x, field.WIDTH), white, 3)
    return image


def view(curve: float = 0.0, **kwargs) -> FieldMap:
    return FieldMap(camera(**kwargs), Lens(curve, *SIZE))


def photograph(painted: np.ndarray, actual: FieldMap, seed: int = 0) -> np.ndarray:
    # For every image pixel, find which spot of the painted field it shows.
    u, v = np.meshgrid(np.arange(SIZE[0]), np.arange(SIZE[1]))
    yards = actual.to_field(np.column_stack([u.ravel(), v.ravel()]))
    spots = ((yards + PAD) * SCALE).astype(np.float32).reshape(SIZE[1], SIZE[0], 2)
    image = cv2.remap(painted, spots[..., 0], spots[..., 1], cv2.INTER_LINEAR)
    # Players standing on the lines hide some paint.
    rng = np.random.default_rng(seed)
    for x, y in actual.to_image(rng.uniform([25, 5], [95, 48], (22, 2))):
        cv2.ellipse(image, (int(x), int(y)), (9, 20), 0, 0, 360, (200, 200, 205), -1)
    noise = rng.normal(0, 4, image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8)


def worst_error_yards(estimate: FieldMap, actual: FieldMap) -> float:
    grid = np.array([(x, y) for x in range(20, 101, 10) for y in (5, 20, 35, 50)], float)
    return float(np.linalg.norm(estimate.to_field(actual.to_image(grid)) - grid, axis=1).max())


def test_lens_bend_undoes_straighten():
    points = np.array([[0, 0], [1919, 1079], [960, 540], [100, 900]], float)
    for curve in (-0.08, 0.0, 0.05):
        lens = Lens(curve, *SIZE)
        assert np.abs(lens.bend(lens.straighten(points)) - points).max() < 1e-6


@pytest.mark.parametrize("curve", [-0.04, 0.0, 0.03])
def test_rough_clicks_find_the_field_and_the_lens(painted, curve):
    actual = view(curve)
    rng = np.random.default_rng(1)
    points = np.array([(x, y) for x in (30.0, 60.0, 90.0) for y in (0.0, field.WIDTH)])
    clicks = actual.to_image(points) + rng.uniform(-6, 6, (len(points), 2))
    fit = start(whiteness(photograph(painted, actual)), points, clicks)
    assert fit.ok
    assert fit.map.lens.curve == pytest.approx(curve, abs=0.006)
    assert worst_error_yards(fit.map, actual) < 0.15


def test_error_reveals_a_wrong_lens(painted):
    """The reported error must not look good when the edges of the picture are off."""
    actual = view(-0.05)
    white = whiteness(photograph(painted, actual))
    flat = refine(white, view(0.0))
    right = refine(white, actual)
    assert worst_error_yards(flat.map, actual) > 0.3
    assert flat.error_px > 3 * right.error_px


def test_follows_a_panning_camera_without_drift(painted):
    actual = [view(-0.03, pan=0.5 * i, zoom=1 + 0.004 * i) for i in range(12)]
    whites = [whiteness(photograph(painted, c, i)) for i, c in enumerate(actual)]
    fits = follow(whites, 4, refine(whites[4], actual[4]))
    errors = [worst_error_yards(f.map, c) for f, c in zip(fits, actual, strict=True)]
    assert max(errors) < 0.15


def test_says_so_when_there_is_no_paint():
    assert not refine(np.full((1080, 1920), 40, np.uint8), view()).ok


def test_lens_curvature_is_measured_again_as_the_camera_zooms(painted):
    # Real lenses bend the picture less, or the other way, when zoomed out.
    steps = np.linspace(0, 1, 16)
    actual = [view(curve=0.0175 - 0.05 * s, pan=-8 + 4 * s, zoom=1.7 - 0.6 * s) for s in steps]
    whites = [whiteness(photograph(painted, a, seed=i)) for i, a in enumerate(actual)]
    known = np.array([[30, 0], [70, 0], [30, field.WIDTH], [70, field.WIDTH], [50, 0.0]])
    first = start(whites[0], known, actual[0].to_image(known))
    fits = follow(whites, 0, first)
    assert all(fit.ok for fit in fits)
    assert fits[-1].map.lens.curve == pytest.approx(actual[-1].lens.curve, abs=0.006)
    assert max(worst_error_yards(f.map, a) for f, a in zip(fits, actual, strict=True)) < 0.15


def test_curvature_stays_put_without_zooming(painted):
    actual = [view(curve=0.0175, pan=p) for p in (-4, -3, -2)]
    whites = [whiteness(photograph(painted, a, seed=i)) for i, a in enumerate(actual)]
    known = np.array([[30, 0], [80, 0], [30, field.WIDTH], [80, field.WIDTH], [50, 0.0]])
    fits = follow(whites, 0, start(whites[0], known, actual[0].to_image(known)))
    assert len({fit.map.lens.curve for fit in fits}) == 1
