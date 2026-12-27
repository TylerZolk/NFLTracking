import cv2
import numpy as np
import pytest
import torch

from nfltrack import data, field, locate, pipeline
from nfltrack.calibrate import FieldMap, Fit, Lens, whiteness
from nfltrack.cli import main
from tests.test_calibrate import PAD, SCALE, SIZE, painted, photograph, view  # noqa: F401

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="slow without a GPU")


@pytest.fixture(scope="module")
def numbered(painted) -> np.ndarray:  # noqa: F811
    """The painted field with its yard numbers, a little further in than the rules say."""
    image = painted.copy()
    top, left = round((10.3 + PAD) * SCALE), round((PAD - locate.FAR_OFF) * SCALE)
    for side, strip in enumerate(locate.painted_numbers()):
        inside = (locate.NUMBER_COLUMNS > 0) & (locate.NUMBER_COLUMNS < field.LENGTH)
        strip = cv2.resize(strip[:, inside], None, fx=SCALE / 10, fy=SCALE / 10)
        first = left + round(locate.FAR_OFF * SCALE)
        if side:
            strip = strip[::-1]
            begin = round((field.WIDTH + PAD) * SCALE) - round(10.3 * SCALE) - len(strip)
        else:
            begin = top
        part = image[begin : begin + len(strip), first : first + strip.shape[1]]
        part[strip > 0.5] = (235, 240, 235)
    return image


def off(estimate: FieldMap, actual: FieldMap) -> float:
    return locate.difference(estimate, actual)


@needs_gpu
def test_the_field_is_found_without_clicks(numbered):
    actual = view(curve=0.015, pan=-14, zoom=1.3)
    answer = locate.locate(whiteness(photograph(numbered, actual)))
    assert answer is not None
    fit, numbers = answer
    assert fit.ok and numbers.clear
    assert off(fit.map, actual) < 0.1


def low_camera(aim: tuple[float, float], size: float) -> FieldMap:
    """The view from a camera 15 yards up, where most stand 50 or more."""
    camera = torch.tensor([[*aim, size, 0.01, 57.0, -48.0, 15.0]])
    h = locate._homographies(camera, *SIZE)[0].double().numpy()
    return FieldMap(h, Lens(float(locate._curves(camera)[0]), *SIZE))


@needs_gpu
def test_the_field_is_found_from_a_low_camera(numbered):
    actual = low_camera((45.0, 28.0), 0.0125)
    answer = locate.locate(whiteness(photograph(numbered, actual)))
    assert answer is not None
    assert off(answer[0].map, actual) < 0.1


def test_numbers_must_fit_on_both_sides(numbered):
    actual = view(curve=0.015, zoom=1.3)
    white = whiteness(photograph(numbered, actual))
    assert locate.read_numbers(locate.number_strips(white, actual)).clear
    # The same map with the near sideline 4 yards out and the far one right.
    grow = (field.WIDTH - 4) / field.WIDTH
    squeeze = np.array([[1, 0, 0], [0, grow, 4], [0, 0, 1.0]])
    stretched = FieldMap(actual.h @ np.linalg.inv(squeeze), actual.lens)
    assert not locate.read_numbers(locate.number_strips(white, stretched)).clear


def test_curvature_follows_the_zoom_as_on_the_dev_plays():
    # Straight ahead from 80 yards away, so that only the size of a yard sets the zoom.
    wide, middle, close = 1.0 / 160, 2.7 / 160, 6.0 / 160
    rows = [[60.0, 0.0, size, 0.0, 60.0, -80.0, 1e-3] for size in (wide, middle, close)]
    curves = locate._curves(torch.tensor(rows)).tolist()
    assert curves == pytest.approx(
        [locate.CURVES[0], locate.CURVES[2], locate.CURVES[-1]], abs=1e-5
    )


def test_small_videos_are_enlarged_and_others_left_alone():
    small, usual = np.zeros((720, 1280, 3), np.uint8), np.zeros((1080, 1920, 3), np.uint8)
    assert pipeline.full_size(small).shape == (1080, 1920, 3)
    assert pipeline.full_size(usual) is usual


@needs_gpu
def test_a_field_without_numbers_is_not_guessed(painted):  # noqa: F811
    # Midfield only, so nothing but the numbers could say which yard line is which.
    assert locate.locate(whiteness(photograph(painted, view(zoom=1.6)))) is None


@needs_gpu
def test_plain_turf_is_not_a_field():
    rng = np.random.default_rng(0)
    turf = np.clip(rng.normal(70, 8, (SIZE[1], SIZE[0])), 0, 255).astype(np.uint8)
    assert locate.locate(turf) is None


def test_a_camera_looks_at_its_aim():
    camera = torch.tensor([[50.0, 20.0, 0.012, 0.0, 62.0, -85.0, 55.0]])
    h = locate._homographies(camera, *SIZE)[0].numpy()
    middle, beside = field.project(h, np.array([[50.0, 20.0], [51.0, 20.0]]))
    assert middle == pytest.approx([960, 540], abs=0.01)
    assert np.linalg.norm(beside - middle) == pytest.approx(0.012 * 1920, rel=0.05)


def test_near_copies_and_whole_yard_line_shifts_count_as_one_camera():
    camera = torch.tensor([60.0, 24.0, 0.012, 0.0, 60.0, -85.0, 55.0])
    same, shifted, lower = camera.clone(), camera.clone(), camera.clone()
    same[1] += 0.1
    shifted[[0, 4]] += 10
    lower[6] -= 10
    cameras = torch.stack([camera, same, shifted, lower]).to(locate._device())
    blank = torch.zeros(2, SIZE[1], SIZE[0], device=locate._device())
    assert len(locate._best(blank, cameras, 4)) == 2


def test_numbers_stand_where_the_rules_put_them():
    near, far = locate.painted_numbers()

    def paint(start: float, end: float) -> float:
        columns = (locate.NUMBER_COLUMNS > start) & (locate.NUMBER_COLUMNS < end)
        return float(near[:, columns].sum())

    assert paint(68, 72) > 50  # The 40 right of midfield.
    assert paint(14, 16) == paint(64, 66) == paint(104, 106) == 0
    # Arrows point to the nearer goal line, and there is none at midfield.
    assert paint(37, 38) > 5 and paint(42, 43) < 0.1
    assert paint(82, 83) > 5 and paint(77, 78) < 0.1
    assert paint(57, 58) < 0.1 and paint(62, 63) < 0.1
    assert np.array_equal(far, near[:, ::-1])


@pytest.mark.parametrize("wrong", [-30, -10, -5, 0, 5, 20])
def test_numbers_tell_which_yard_line_is_which(wrong):
    strips = locate.painted_numbers().copy()
    strips[:, :, (locate.NUMBER_COLUMNS < 12) | (locate.NUMBER_COLUMNS > 75)] = np.nan
    strips += np.random.default_rng(0).normal(0, 0.2, strips.shape)
    # The map says everything is `wrong` yards further along than it is.
    numbers = locate.read_numbers(np.roll(strips, wrong * locate.FINE, axis=2))
    assert numbers.clear
    assert numbers.shift == -wrong


def test_bare_turf_has_no_clear_numbers():
    turf = np.random.default_rng(0).normal(0, 0.3, locate.painted_numbers().shape)
    assert not locate.read_numbers(turf).clear
    assert not locate.read_numbers(np.full_like(turf, np.nan)).clear


def test_shifting_a_map_moves_every_x():
    before = view()
    spots = np.array([[40.0, 10.0], [70.0, 45.0]])
    after = locate.shifted(before, 10)
    assert after.to_field(before.to_image(spots)) == pytest.approx(spots + [10, 0])
    assert off(before, after) == pytest.approx(10)


def fake_clip(monkeypatch, wrong: dict[int, float], average=None) -> list[np.ndarray]:
    """A clip where the pictures in `wrong` put the field that many yards out, or fail on None."""
    good = view()
    pictures = [np.full((2, 2), i, np.uint8) for i in range(31)]

    def answer(white):
        by = wrong.get(int(white[0, 0]), 0)
        if by is None:
            return None
        # Wrong answers look the most convincing, so that only the vote can stop them.
        match = 0.9 if by else 0.7
        return Fit(locate.shifted(good, by), 1.0, 0.9, 500), locate.Numbers(0, match, 0.1)

    monkeypatch.setattr(locate, "locate", answer)
    monkeypatch.setattr(locate, "follow", lambda whites, i, first: [first] * len(whites))
    monkeypatch.setattr(locate, "number_strips", lambda white, fit: np.zeros((2, 3, 3)))
    seen = average or locate.Numbers(0, 0.7, 0.1)
    monkeypatch.setattr(locate, "read_numbers", lambda strips: seen)
    return pictures


def test_most_pictures_must_agree(monkeypatch):
    fits, problem = locate.find(fake_clip(monkeypatch, {5: 10.0, 10: 5.0}))
    assert problem == ""
    assert len(fits) == 31 and off(fits[0].map, view()) < 1e-6


def test_disagreeing_pictures_are_refused(monkeypatch):
    fits, problem = locate.find(fake_clip(monkeypatch, {5: 10.0, 10: 5.0, 15: -10.0}))
    assert fits == [] and "disagree" in problem


def test_a_field_rarely_found_is_refused(monkeypatch):
    fits, problem = locate.find(fake_clip(monkeypatch, {5: None, 10: None, 15: None}))
    assert fits == [] and "only found in 2 of 5 pictures" in problem


def test_numbers_over_the_whole_clip_have_the_last_word(monkeypatch):
    clip = fake_clip(monkeypatch, {}, average=locate.Numbers(10, 0.7, 0.1))
    fits, problem = locate.find(clip)
    assert fits == [] and "numbers" in problem


def test_clicks_are_only_used_when_asked_for(monkeypatch, tmp_path):
    lens = Lens(0.0, *SIZE)
    found, clicked = view(), FieldMap(locate.shifted(view(), 5).h, lens)
    monkeypatch.setattr(pipeline, "CACHE", tmp_path)
    monkeypatch.setattr(pipeline, "clicks_path", lambda play, view: tmp_path / "clicks.json")
    monkeypatch.setattr(pipeline, "clip_path", lambda play, view: tmp_path)
    blank = np.zeros((2, 2, 3), np.uint8)
    monkeypatch.setattr(pipeline, "read_frames", lambda path: iter([(0, blank)]))
    monkeypatch.setattr(pipeline.locate, "find", lambda whites: ([Fit(found, 1, 1, 99)], ""))
    monkeypatch.setattr(pipeline, "_from_clicks", lambda *args: [Fit(clicked, 1, 1, 99)])

    def used(**settings) -> FieldMap:
        return pipeline.field_maps("play", **settings)[0][0]

    assert off(used(), found) < 1e-6
    assert off(used(clicks=True), clicked) < 1e-6
    assert off(used(), clicked) < 1e-6  # Whichever was saved last.
    assert off(used(clicks=False), found) < 1e-6

    monkeypatch.setattr(pipeline.locate, "find", lambda whites: ([], "too much snow"))
    with pytest.raises(pipeline.MappingError, match="too much snow.*--clicks"):
        used(redo=True)


def test_each_frame_keeps_its_own_curvature(monkeypatch, tmp_path):
    zooming = [Fit(view(curve=c), 1.0, 0.9, 500) for c in (0.0175, 0.0, -0.03)]
    monkeypatch.setattr(pipeline, "CACHE", tmp_path)
    monkeypatch.setattr(pipeline, "clip_path", lambda play, view: tmp_path)
    blank = np.zeros((2, 2, 3), np.uint8)
    monkeypatch.setattr(pipeline, "read_frames", lambda path: iter([(n, blank) for n in (0, 2, 4)]))
    monkeypatch.setattr(pipeline.locate, "find", lambda whites: (zooming, ""))
    maps, _ = pipeline.field_maps("play")
    assert [maps[n].lens.curve for n in (0, 2, 4)] == [0.0175, 0.0, -0.03]


def test_a_refused_clip_is_reported_and_not_scored(monkeypatch):
    def refuse(play, view, clicks):
        raise pipeline.MappingError(f"{play}: too much snow")

    monkeypatch.setattr(pipeline, "field_maps", refuse)
    monkeypatch.setattr(data, "plays", lambda split: ["a"])
    with pytest.raises(SystemExit, match="a: too much snow"):
        main(["eval"])
