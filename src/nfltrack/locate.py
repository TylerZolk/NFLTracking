"""Find the field in a clip without any clicks.

The wide camera always stands high up on one side, somewhere near midfield. So thousands of
plausible cameras are tried on one picture, and the best are nudged until the lines they
expect land on paint. The winner takes the place of a person's clicks in `calibrate.start`.

Yard lines all look alike, so that can be out by whole lines. The painted numbers settle which
is which. Several pictures from the clip are worked out separately, and the answer is only
accepted when most of them agree.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
import torch

from nfltrack import field
from nfltrack.calibrate import FieldMap, Fit, Lens, follow, layers, refine, start

# A camera is the spot on the field it points at (x, y), how big a yard looks there as a share
# of the picture's width, its roll in radians, and where it stands (x, y, z) in yards. Turning
# a camera and moving it look much the same, so searching pan and tilt directly gets stuck.
LOWEST = (10.0, 0.0, 0.006, -0.05, 50.0, -110.0)
HIGHEST = (110.0, 50.0, 0.025, 0.05, 75.0, -35.0)
# Heights are searched one range at a time, usual ones first. From low down the paint is thin
# and squashed, so in one big search the high cameras take all the places at the start.
HEIGHTS = ((35.0, 75.0), (10.0, 40.0))
STEP = (4.0, 2.5, 0.0013, 0.02, 4.0, 8.0, 6.0)  # Changes that each move the picture a little.
# Lens curvature against zoom (focal length in half picture widths), as seen on the dev plays.
# `start` finds the real one.
ZOOMS = (1.78, 2.17, 2.7, 3.1)
CURVES = (-0.05, -0.0025, 0.014, 0.0177)
TRIES = 300_000
SLIDES = (-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0)  # Yards across the field.
STRETCHES = (0.8, 0.9, 1.11, 1.25)
SAME_PLACE = 0.7  # Yards. Cameras that agree this well across the picture count as one.

FINE = 10  # Pixels per yard when the numbers are looked at from above.
NUMBER_ROWS = np.arange(10, 17, 1 / FINE)  # Yards from the sideline.
FAR_OFF = 60  # The furthest the yard lines can be out.
NUMBER_COLUMNS = np.arange(-FAR_OFF, field.LENGTH + FAR_OFF, 1 / FINE) + 0.5 / FINE
SHIFTS = tuple(range(-FAR_OFF, FAR_OFF + 1, 5))
SLIP = 10  # Some fields have their numbers up to a yard from where the rules put them.
STROKE = 0.4  # Width of a painted digit's strokes, in yards.
# Digits as strokes in a box 4 feet wide and 6 high. Zero is drawn as an oval.
DIGITS = {
    1: [[(1, 4.6), (2.2, 5.7), (2.2, 0.3)], [(1, 0.3), (3.3, 0.3)]],
    2: [
        [(0.5, 4.3), (0.8, 5.3), (2, 5.7), (3.2, 5.3), (3.5, 4.4), (3, 3.2), (0.5, 0.3), (3.6, 0.3)]
    ],
    3: [
        [(0.5, 4.7), (1.1, 5.6), (2.4, 5.7), (3.3, 5), (3.2, 3.8), (2.2, 3.2)],
        [(2.2, 3.2), (3.3, 2.6), (3.5, 1.4), (2.7, 0.4), (1.2, 0.3), (0.4, 1.3)],
    ],
    4: [[(2.8, 0.3), (2.8, 5.7), (0.4, 1.8), (3.8, 1.8)]],
    5: [
        [(3.4, 5.6), (0.9, 5.6), (0.7, 3.3), (2.2, 3.7), (3.4, 2.9)],
        [(3.4, 2.9), (3.4, 1.3), (2.4, 0.4), (1.2, 0.3), (0.4, 1.1)],
    ],
}

PICTURES = 5  # Pictures from each clip that are worked out separately.
AGREEING = 3  # How many of them must give the same answer.
SAME_MAP = 0.5  # Yards two answers may differ by.
# How well the numbers on each side in view must match the ones that should be there. With one
# sideline 3 yards out, the other side still matches well, so an average would let that pass.
READABLE = 0.30
CLEAR = 0.02  # How far ahead of every other yard line that match must be.


@dataclass(frozen=True)
class Numbers:
    """What the painted numbers say about which yard line is which."""

    shift: int  # Yards to add to every x.
    match: float  # 1 is a perfect match with the numbers that should be there. Weakest side.
    lead: float  # How much better that is than any other shift.

    @property
    def clear(self) -> bool:
        return self.match >= READABLE and self.lead >= CLEAR


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def _expected() -> list[torch.Tensor]:
    """Spots that should be: a painted line, bare turf beside one, white border, turf inside it."""
    across = np.arange(1, field.WIDTH - 0.5, 1.0)
    along = np.arange(1, field.LENGTH, 1.0)
    between = [x for x in along if 11 < x < 109 and abs(x % 5 - 2.5) < 1.6]
    spots = [
        [(x, y) for x in field.YARD_LINES for y in across],
        [(x + d, y) for x in field.YARD_LINES for d in (-1.6, 1.6) for y in across[::2]],
        [(x, y) for x in along for y in (-1.0, field.WIDTH + 1)]
        + [(x, y) for x in (-1.0, field.LENGTH + 1) for y in across],
        [(x, y) for x in between for y in (1.6, field.WIDTH - 1.6)],
    ]
    return [torch.tensor(np.array(s), dtype=torch.float32, device=_device()) for s in spots]


def _homographies(cameras: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Field yards to perfect-lens pixels for each row of `cameras`. Depth comes out in yards."""
    aim_x, aim_y, size, roll, x, y, z = cameras.unbind(1)
    forward = torch.stack([aim_x - x, aim_y - y, -z], 1)
    away = forward.norm(dim=1, keepdim=True)
    forward = forward / away
    flat = forward[:, :2].norm(dim=1)
    level = torch.stack([forward[:, 1] / flat, -forward[:, 0] / flat, torch.zeros_like(flat)], 1)
    down = torch.linalg.cross(forward, level)
    c, s = roll.cos()[:, None], roll.sin()[:, None]
    right, down = c * level + s * down, c * down - s * level
    focal = size[:, None] * width * away
    rows = [focal * right + width / 2 * forward, focal * down + height / 2 * forward, forward]
    turn = torch.stack(rows, 1)
    place = torch.stack([x, y, z], 1)[:, :, None]
    return torch.cat([turn[:, :, :2], -(turn @ place)], 2)


def _curves(cameras: torch.Tensor) -> torch.Tensor:
    """The lens curvature each camera should have at its zoom."""
    aim_x, aim_y, size, _, x, y, z = cameras.unbind(1)
    zoom = 2 * size * torch.sqrt((aim_x - x) ** 2 + (aim_y - y) ** 2 + z**2)
    curve = torch.full_like(zoom, CURVES[0])
    for i in range(len(ZOOMS) - 1):
        along = (zoom - ZOOMS[i]) / (ZOOMS[i + 1] - ZOOMS[i])
        curve = curve + (CURVES[i + 1] - CURVES[i]) * along.clamp(0, 1)
    return curve


def _look(picture: torch.Tensor, h: torch.Tensor, curves: torch.Tensor, spots: torch.Tensor):
    """Brightness of `picture` at each field spot for each camera, and which are in view."""
    height, width = picture.shape
    ones = torch.ones(len(spots), 1, device=spots.device)
    seen = torch.einsum("nij,kj->nki", h, torch.cat([spots, ones], 1))
    middle = torch.tensor([width / 2, height / 2], device=spots.device)
    offset = (seen[..., :2] / seen[..., 2:].clamp(min=1) - middle) / (width / 2)
    r2 = (offset**2).sum(-1, keepdim=True)
    offset = offset * 2 / (1 + (1 - 4 * curves[:, None, None] * r2).clamp(min=0).sqrt())
    spot = offset * torch.tensor([1, width / height], device=spots.device)
    inside = (seen[..., 2] > 1) & (spot.abs() < 0.995).all(-1)
    values = torch.nn.functional.grid_sample(picture[None, None], spot[None], align_corners=False)
    return values[0, 0], inside


def _score(pictures: torch.Tensor, cameras: torch.Tensor) -> torch.Tensor:
    """How well each camera explains the paint. About 2 is a perfect match."""
    _, height, width = pictures.shape
    h, curves = _homographies(cameras, width, height), _curves(cameras)
    means, counts = [], []
    for spots, layer in zip(_expected(), (0, 0, 1, 1), strict=True):
        values, inside = _look(pictures[layer], h, curves, spots)
        counts.append(inside.sum(1))
        means.append((values * inside).sum(1) / counts[-1].clamp(min=1))
    line, beside, border, turf = means
    share = (counts[0] + counts[2]) / (len(_expected()[0]) + len(_expected()[2]))
    # A camera showing only a corner of the field can look good by luck.
    score = ((line - beside) + (border - turf) / 2) * (share / 0.45).clamp(max=1).sqrt()
    return torch.where((counts[0] < 150) | (counts[2] < 25), -1.0, score)


def _pictures(white: np.ndarray, blur: float) -> torch.Tensor:
    """Thin lines, and anything brighter than its surroundings, blurred to be easier to find."""
    smooth, ridge = layers(white)
    around = cv2.GaussianBlur(smooth.astype(np.float32), (0, 0), 25)
    both = np.clip(ridge / 18.0, 0, 1.5), np.clip((smooth - around) / 25, -1, 1.5)
    both = [cv2.GaussianBlur(b.astype(np.float32), (0, 0), blur) for b in both]
    return torch.tensor(np.stack(both), device=_device())


def _climb(
    pictures: torch.Tensor,
    cameras: torch.Tensor,
    limits: tuple[torch.Tensor, torch.Tensor],
    steps: int,
    rate: float,
) -> torch.Tensor:
    """Nudge each camera uphill until the paint fits it better."""
    low, high = limits
    step = torch.tensor(STEP, device=cameras.device)
    moved = ((cameras - low) / step).detach().requires_grad_(True)
    adam = torch.optim.Adam([moved], lr=rate)
    for _ in range(steps):
        adam.zero_grad()
        (-_score(pictures, low + moved * step).sum()).backward()
        adam.step()
        with torch.no_grad():
            moved.clamp_(torch.zeros_like(step), (high - low) / step)
    return (low + moved * step).detach()


def _best(pictures: torch.Tensor, cameras: torch.Tensor, count: int) -> torch.Tensor:
    """The best cameras, best first, leaving out near copies of better ones.

    Being out by whole yard lines does not make a camera different: the numbers settle that.
    """
    _, height, width = pictures.shape
    pixels = [(width * u, height * v, 1.0) for u in (0.2, 0.5, 0.8) for v in (0.35, 0.7)]
    pixels = torch.tensor(pixels, device=cameras.device)
    seen = torch.einsum("nij,kj->nki", _homographies(cameras, width, height).inverse(), pixels)
    seen = (seen[..., :2] / seen[..., 2:]).cpu().numpy()
    kept: list[int] = []
    for i in _score(pictures, cameras).argsort(descending=True).tolist():
        apart = seen[i] - seen[kept]
        apart[..., 0] -= 5 * np.round(apart[..., 0].mean(axis=1, keepdims=True) / 5)
        if (np.abs(apart).max(axis=(1, 2)) > SAME_PLACE).all():
            kept.append(i)
        if len(kept) == count:
            break
    return cameras[kept]


def _jump(cameras: torch.Tensor) -> torch.Tensor:
    """Each camera, and others that see the same yard lines but put a sideline elsewhere.

    Climbing cannot get from one of these to the next, because the lines fit in both.
    """
    moved = []
    for slide in SLIDES:
        # Moving the camera together with what it points at keeps all the angles the same.
        other = cameras.clone()
        other[:, [1, 5]] += slide
        moved.append(other)
    for stretch in STRETCHES:
        for fixed in (0.0, field.WIDTH):
            # A lower camera sees the same field as longer. It stays as far away as it was.
            other = cameras.clone()
            away = torch.hypot(other[:, 1] - other[:, 5], other[:, 6])
            other[:, 1] = fixed + (other[:, 1] - fixed) * stretch
            other[:, 6] = (other[:, 6] / stretch).minimum(0.95 * away)
            other[:, 5] = other[:, 1] - (away**2 - other[:, 6] ** 2).sqrt()
            moved.append(other)
    return torch.cat(moved)


def search(
    white: np.ndarray, heights: tuple[float, float], count: int = 4, seed: int = 0
) -> list[FieldMap]:
    """Likely rough maps of the field for a camera between two heights, best first.

    They can be out by whole yard lines.
    """
    height, width = white.shape
    device = _device()
    random = torch.Generator(device).manual_seed(seed)
    low = torch.tensor((*LOWEST, heights[0]), device=device)
    high = torch.tensor((*HIGHEST, heights[1]), device=device)
    limits = low, high
    pictures = {blur: _pictures(white, blur) for blur in (10, 8, 5, 3, 2)}

    cameras = low + (high - low) * torch.rand(TRIES, len(low), generator=random, device=device)
    with torch.no_grad():
        scores = torch.cat([_score(pictures[10], part) for part in cameras.split(8000)])
    cameras = cameras[scores.topk(256).indices]
    cameras = _climb(pictures[10], cameras, limits, 25, 0.15)
    cameras = _climb(pictures[5], cameras, limits, 25, 0.08)
    for _ in range(2):
        cameras = _jump(_best(pictures[5], cameras, 24))
        cameras = torch.minimum(torch.maximum(cameras, low), high)
        cameras = _climb(pictures[8], cameras, limits, 25, 0.12)
        cameras = _climb(pictures[5], cameras, limits, 20, 0.06)
    cameras = _best(pictures[5], cameras, 32)
    cameras = _climb(pictures[3], cameras, limits, 30, 0.04)
    cameras = _climb(pictures[2], cameras, limits, 30, 0.02)
    cameras = _best(pictures[2], cameras, count)
    maps = _homographies(cameras, width, height).cpu().numpy().astype(float)
    curves = _curves(cameras).tolist()
    return [FieldMap(h, Lens(c, width, height)) for h, c in zip(maps, curves, strict=True)]


@lru_cache(maxsize=1)
def painted_numbers() -> np.ndarray:
    """The numbers as the rules place them: (near and far side, NUMBER_ROWS, NUMBER_COLUMNS)."""
    detail = 8 * FINE
    left, bottom = 5.0, NUMBER_ROWS[0]
    canvas = np.zeros((len(NUMBER_ROWS) * 8, 110 * detail), np.uint8)
    pen = round(STROKE * detail)

    def pixels(points) -> np.ndarray:
        return np.round((np.array(points, float) - [left, bottom]) * detail).astype(np.int32)

    for x in range(20, 101, 10):
        for digit, start_x in ((min(x - 10, 110 - x) // 10, x - 0.4 - 4 / 3), (0, x + 0.4)):
            corner = np.array([start_x, 12.0])
            if digit == 0:
                centre = pixels([corner + [2 / 3, 1.0]])[0]
                axes = round(0.48 * detail), round(0.87 * detail)
                cv2.ellipse(canvas, centre.tolist(), axes, 0, 0, 360, 255, pen)
            for stroke in DIGITS.get(digit, []):
                cv2.polylines(canvas, [pixels(corner + np.array(stroke) / 3)], False, 255, pen)
        if x != 60:  # An arrow points to the nearer goal line.
            way = -1 if x < 60 else 1
            tip = [(x + way * 1.85, 13.75), (x + way * 1.85, 13.2), (x + way * 2.8, 13.45)]
            cv2.fillPoly(canvas, [pixels(tip)], 255)
    small = cv2.resize(canvas, (110 * FINE, len(NUMBER_ROWS)), interpolation=cv2.INTER_AREA)
    near = np.zeros((len(NUMBER_ROWS), len(NUMBER_COLUMNS)), np.float32)
    begin = round((FAR_OFF + left) * FINE)
    near[:, begin : begin + small.shape[1]] = cv2.GaussianBlur(small / np.float32(255), (0, 0), 0.8)
    # The far side is the same thing turned half round.
    return np.stack([near, near[:, ::-1]])


def number_strips(white: np.ndarray, view: FieldMap) -> np.ndarray:
    """The two strips of field that hold the numbers, seen from above. NaN is out of view."""
    bright = white.astype(np.float32)
    bright = np.clip((bright - cv2.GaussianBlur(bright, (0, 0), 25)) / 30, -1, 1.5)
    strips = []
    for rows in (NUMBER_ROWS, field.WIDTH - NUMBER_ROWS):
        spots = np.stack(np.meshgrid(NUMBER_COLUMNS, rows), -1).reshape(-1, 2)
        depth = np.column_stack([spots, np.ones(len(spots))]) @ view.h[2]
        depth *= np.sign(view.h[2] @ [field.LENGTH / 2, field.WIDTH / 2, 1.0])
        p = view.to_image(spots)
        size = np.array([view.lens.width, view.lens.height])
        inside = (depth > 1e-9) & (p > 3).all(axis=1) & (p < size - 4).all(axis=1)
        p[~inside] = 0
        shape = len(rows), len(NUMBER_COLUMNS)
        u, v = p.T.astype(np.float32).reshape(2, *shape)
        strip = cv2.remap(bright, u, v, cv2.INTER_LINEAR)
        strip[~inside.reshape(shape)] = np.nan
        strips.append(strip)
    return np.stack(strips)


def read_numbers(strips: np.ndarray) -> Numbers:
    """Which yard line is which, from the strips that hold the numbers.

    Every shift is judged on the same paint, so a number where none should be counts against it.
    """
    on_line = np.abs((NUMBER_COLUMNS + 2.5) % 5 - 2.5) < 0.45
    playing = (NUMBER_COLUMNS > 10.5) & (NUMBER_COLUMNS < 109.5)  # End zones hold any artwork.
    matches = []
    for strip, expected in zip(strips, painted_numbers(), strict=True):
        usable = np.isfinite(strip) & ~on_line
        if usable.sum() < 4000:
            continue  # Hardly any of this side is in view.
        paint = np.clip((strip[usable] - 0.2) / 0.6, 0, 1)
        paint = paint - paint.mean()
        paint /= np.linalg.norm(paint) + 1e-9
        found = np.zeros((SLIP + 1, len(SHIFTS)))
        for i, slip in enumerate(range(-SLIP, SLIP + 1, 2)):
            slid = np.where(playing, np.roll(expected, slip, axis=0), np.nan)
            for j, shift in enumerate(SHIFTS):
                wanted = np.roll(slid, -shift * FINE, axis=1)[usable]
                known = np.isfinite(wanted)
                if not known.any():
                    continue
                wanted = np.where(known, wanted - wanted[known].mean(), 0)
                found[i, j] = paint @ wanted / (np.linalg.norm(wanted) + 1e-9)
        matches.append(found.max(axis=0))
    if not matches:
        return Numbers(0, 0.0, 0.0)
    match = np.mean(matches, axis=0)
    best = int(match.argmax())
    lead = match[best] - np.delete(match, best).max()
    return Numbers(SHIFTS[best], float(min(side[best] for side in matches)), float(lead))


def shifted(view: FieldMap, shift: float) -> FieldMap:
    """The same picture, with `shift` yards added to every x."""
    return FieldMap(view.h @ np.array([[1, 0, -shift], [0, 1, 0], [0, 0, 1.0]]), view.lens)


def difference(a: FieldMap, b: FieldMap) -> float:
    """Yards between where two maps put things, for a typical spot in the picture."""
    size = np.array([a.lens.width, a.lens.height])
    pixels = np.stack(np.meshgrid(np.linspace(0.1, 0.9, 9), np.linspace(0.2, 0.9, 8)), -1)
    pixels = pixels.reshape(-1, 2) * size
    first, second = a.to_field(pixels), b.to_field(pixels)
    use = field.on_field(first)
    if not use.any():
        return float("inf")
    return float(np.median(np.linalg.norm(first[use] - second[use], axis=1)))


def locate(white: np.ndarray) -> tuple[Fit, Numbers] | None:
    """The field in one picture, or None if nothing convincing was found."""
    answers = (_locate(white, heights) for heights in HEIGHTS)
    return next((a for a in answers if a is not None), None)


def _locate(white: np.ndarray, heights: tuple[float, float]) -> tuple[Fit, Numbers] | None:
    height, width = white.shape
    across = np.linspace(2, field.WIDTH - 2, 5)
    grid = np.array([(x, y) for x in range(5, 116, 10) for y in across], float)
    for rough in search(white, heights):
        # Where these spots appear, as if someone had clicked on them.
        clicks = rough.to_image(grid)
        depth = np.column_stack([grid, np.ones(len(grid))]) @ rough.h[2]
        inside = (depth > 1) & (clicks > 0).all(axis=1) & (clicks < [width, height]).all(axis=1)
        if inside.sum() < 6:
            continue
        fit = start(white, grid[inside], clicks[inside])
        if not fit.ok:
            continue
        numbers = read_numbers(number_strips(white, fit.map))
        if not numbers.clear:
            continue
        if numbers.shift:
            fit = refine(white, shifted(fit.map, numbers.shift))
        if fit.ok:
            return fit, numbers
    return None


def find(whites: list[np.ndarray]) -> tuple[list[Fit], str]:
    """The field in every picture of a clip, or an empty list and why it was not accepted."""
    chosen = np.linspace(0, len(whites) - 1, PICTURES + 2).round().astype(int)[1:-1]
    answers = {int(i): locate(whites[i]) for i in np.unique(chosen)}
    answers = {i: a for i, a in answers.items() if a is not None}
    if len(answers) < AGREEING:
        return [], f"the field was only found in {len(answers)} of {len(chosen)} pictures"
    problem = "the pictures disagree on where the field is"
    # Any group large enough to be accepted has at least one member among these.
    best = sorted(answers, key=lambda i: answers[i][1].match, reverse=True)
    for i in best[: len(answers) - AGREEING + 1]:
        fits = follow(whites, i, answers[i][0])
        same = [difference(fits[j].map, a[0].map) < SAME_MAP for j, a in answers.items()]
        if sum(same) < AGREEING:
            continue
        # One last look at the numbers, without the players: averaged over the clip.
        strips = np.stack([number_strips(whites[j], fits[j].map) for j in chosen])
        seen = np.isfinite(strips).any(axis=0)
        average = np.full(seen.shape, np.nan)
        average[seen] = np.nanmedian(strips[:, seen], axis=0)
        numbers = read_numbers(average)
        if numbers.clear and numbers.shift == 0:
            return fits, ""
        problem = "the painted yard numbers could not be read"
    return [], problem
