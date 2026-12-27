"""Find where the field is in every frame of a clip.

It starts from a few known points on one frame, found by `locate` or clicked by a person. The
mapping is then snapped onto the painted yard lines and boundary, and carried through the clip:
each frame starts from the previous one, corrected for camera motion, and is snapped to the
paint again. Snapping every frame keeps small errors from building up.

A flat mapping alone misses by 10-20 pixels near the left and right of the wide view,
because the lens bends straight lines. One curvature number per clip accounts for that.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from nfltrack import field

# Rows are painted lines as (axis, value): axis 0 is a line of constant x (a yard line),
# axis 1 a line of constant y. "ridge" lines are thin and white with turf on both sides.
# "edge" lines are the inner edge of the wide white border around the field.
RIDGES = [(0, x) for x in field.YARD_LINES]
EDGES = [(1, 0.0), (1, field.WIDTH), (0, 0.0), (0, field.LENGTH)]

MIN_RIDGE = 18.0  # How much brighter than its surroundings paint must be, out of 255.
MIN_EDGE = 8.0
WIDE = 14.0  # Pixels searched when judging how good a finished fit is.
ZOOMED = 0.01  # Share the picture may grow or shrink before the curvature is measured again.


@dataclass(frozen=True)
class Lens:
    """Radial lens curvature, using the one-parameter division model.

    `curve` is zero for a perfect lens. Distances are in half image widths.
    """

    curve: float
    width: int
    height: int

    def _split(self, points: np.ndarray):
        centre = np.array([self.width / 2, self.height / 2])
        offset = (np.asarray(points, dtype=float).reshape(-1, 2) - centre) / (self.width / 2)
        return centre, offset, np.sum(offset**2, axis=1, keepdims=True)

    def straighten(self, points: np.ndarray) -> np.ndarray:
        """Real image pixels to where a perfect lens would have put them."""
        centre, offset, r2 = self._split(points)
        return centre + offset / (1 + self.curve * r2) * self.width / 2

    def bend(self, points: np.ndarray) -> np.ndarray:
        """Perfect-lens pixels to real image pixels. The inverse of `straighten`."""
        centre, offset, r2 = self._split(points)
        # Points far outside the picture have no solution; clipping keeps them outside it.
        root = np.sqrt(np.clip(1 - 4 * self.curve * r2, 0, None))
        return centre + offset * 2 / (1 + root) * self.width / 2


@dataclass(frozen=True)
class FieldMap:
    """Two-way mapping between field yards and image pixels for one frame."""

    h: np.ndarray  # Homography from field yards to perfect-lens pixels.
    lens: Lens

    def to_image(self, points: np.ndarray) -> np.ndarray:
        return self.lens.bend(field.project(self.h, points))

    def to_field(self, points: np.ndarray) -> np.ndarray:
        return field.project(np.linalg.inv(self.h), self.lens.straighten(points))


@dataclass(frozen=True)
class Fit:
    map: FieldMap
    error_px: float  # 80% of line samples are within this distance of the paint.
    support: float  # Share of visible line samples where paint was found nearby.
    samples: int

    @property
    def ok(self) -> bool:
        return self.problem == ""

    @property
    def problem(self) -> str:
        """Why this fit should not be trusted, or an empty string."""
        if self.error_px > 5.0:
            return f"the marked points do not fit the painted lines ({self.error_px:.1f} px off)"
        if self.samples < 60 or self.support < 0.35:
            return f"only {self.support:.0%} of the painted lines are visible"
        return ""


def whiteness(image: np.ndarray) -> np.ndarray:
    """High for white paint, low for turf and coloured paint: the smallest colour channel."""
    return image.min(axis=2)


def _line_samples(view: FieldMap, axis: int, value: float):
    """Points along a field line that fall inside the image, with unit normals.

    Normals point towards increasing x or y on the field.
    """
    end = field.WIDTH if axis == 0 else field.LENGTH
    along = np.arange(0.5, end, 0.5 if axis == 0 else 1.0)
    points = np.empty((len(along), 2))
    points[:, axis], points[:, 1 - axis] = value, along
    ahead, across = points.copy(), points.copy()
    ahead[:, 1 - axis] += 0.1
    across[:, axis] += 0.1

    # Behind the camera the projection flips, so only keep points in front of it.
    depth = np.column_stack([points, np.ones(len(points))]) @ view.h[2]
    centre_depth = view.h[2] @ [field.LENGTH / 2, field.WIDTH / 2, 1.0]
    front = depth * np.sign(centre_depth) > 1e-9

    p = view.to_image(points)
    tangent = view.to_image(ahead) - p
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
    flip = np.sum(normal * (view.to_image(across) - p), axis=1) < 0
    normal[flip] *= -1

    width, height = view.lens.width, view.lens.height
    border = 4
    inside = (
        front
        & (p[:, 0] >= border)
        & (p[:, 0] < width - border)
        & (p[:, 1] >= border)
        & (p[:, 1] < height - border)
    )
    return p[inside], normal[inside]


def _peak(profile: np.ndarray, offsets: np.ndarray, minimum: float):
    """Sub-pixel position of the highest point in each row, and whether it is usable."""
    best = profile.argmax(axis=1)
    rows = np.arange(len(profile))
    usable = (profile[rows, best] >= minimum) & (best > 0) & (best < profile.shape[1] - 1)
    b = np.clip(best, 1, profile.shape[1] - 2)
    left, mid, right = profile[rows, b - 1], profile[rows, b], profile[rows, b + 1]
    curve = left - 2 * mid + right
    shift = np.where(np.abs(curve) > 1e-6, 0.5 * (left - right) / np.where(curve == 0, 1, curve), 0)
    return offsets[b] + np.clip(shift, -1, 1) * (offsets[1] - offsets[0]), usable


def _measure(white: np.ndarray, ridge: np.ndarray, view: FieldMap, radius: float):
    """Look for paint near where each line should be."""
    offsets = np.arange(-radius, radius + 0.25, 0.5)
    found = []  # axis, value, measured u, v, offset
    visible = 0
    for lines, source, is_edge in ((RIDGES, ridge, False), (EDGES, white, True)):
        for axis, value in lines:
            p, normal = _line_samples(view, axis, value)
            if len(p) < 4:
                continue
            grid = p[:, None] + normal[:, None] * offsets[None, :, None]
            profile = cv2.remap(
                source,
                grid[..., 0].astype(np.float32),
                grid[..., 1].astype(np.float32),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ).astype(float)
            if is_edge:
                # Brightness must rise going outwards from the field.
                outward = 1 if value > 0 else -1
                step = np.zeros_like(profile)
                step[:, 2:-2] = (profile[:, 4:] - profile[:, :-4]) / 2 * outward
                profile = step
            shift, usable = _peak(profile, offsets, MIN_EDGE if is_edge else MIN_RIDGE)
            visible += len(p)
            q = p + normal * shift[:, None]
            for k in np.flatnonzero(usable):
                found.append((axis, value, q[k, 0], q[k, 1], shift[k]))
    return np.array(found).reshape(-1, 5), visible


def _solve(found: np.ndarray, view: FieldMap) -> FieldMap:
    """Homography whose field lines best pass through the measured points."""
    axis, value = found[:, 0].astype(int), found[:, 1]
    width, height = view.lens.width, view.lens.height
    t_image = np.array([[2 / width, 0, -1], [0, 2 / width, -height / width], [0, 0, 1]])
    s = 2 / field.LENGTH
    t_field = np.array([[s, 0, -1], [0, s, -field.WIDTH / field.LENGTH], [0, 0, 1]])
    straight = view.lens.straighten(found[:, 2:4])
    p = np.column_stack([straight, np.ones(len(found))]) @ t_image.T
    target = value * s + np.where(axis == 0, -1, -field.WIDTH / field.LENGTH)

    h = t_field @ np.linalg.inv(view.h) @ np.linalg.inv(t_image)
    robust = 1 / (1 + (found[:, 4] - np.median(found[:, 4])) ** 2 / 4)
    for _ in range(4):
        depth = p @ h[2]
        # Yards per pixel here, so that a miss counts by how it looks in the image.
        position = (p @ h.T)[:, :2] / depth[:, None]
        chosen = h[axis]
        slope = (chosen[:, :2] - position[np.arange(len(p)), axis][:, None] * h[2, :2]) / depth[
            :, None
        ]
        per_pixel = np.linalg.norm(slope, axis=1)
        error = (position[np.arange(len(p)), axis] - target) / per_pixel * width / 2
        scale = max(1.0, 1.5 * np.median(np.abs(error)))
        robust = 1 / (1 + (error / scale) ** 2)

        rows = np.zeros((len(p), 9))
        for a in (0, 1):
            use = axis == a
            rows[use, 3 * a : 3 * a + 3] = p[use]
        rows[:, 6:] = -target[:, None] * p
        rows *= (np.sqrt(robust) / (np.abs(depth) * per_pixel))[:, None]
        h_new = np.linalg.svd(rows, full_matrices=False)[2][-1].reshape(3, 3)
        h = h_new * np.sign(np.sum(h_new * h))
    to_image = np.linalg.inv(np.linalg.inv(t_field) @ h @ t_image)
    return FieldMap(to_image / np.linalg.norm(to_image), view.lens)


def layers(white: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lightly smoothed paint, and the same with everything but thin lines removed."""
    smooth = cv2.GaussianBlur(white, (3, 3), 0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    return smooth, cv2.morphologyEx(smooth, cv2.MORPH_TOPHAT, kernel)


def _refine(paint: tuple[np.ndarray, np.ndarray], view: FieldMap, radii: tuple[float, ...]) -> Fit:
    for radius in radii:
        found, _ = _measure(*paint, view, radius)
        lines = {(a, v) for a, v in found[:, :2]}
        if (
            len(found) < 30
            or len({v for a, v in lines if a == 0}) < 3
            or len({v for a, v in lines if a == 1}) < 2
        ):
            # Too little paint in view to pin the mapping down, so leave it as it was.
            return Fit(view, float("inf"), 0.0, len(found))
        view = _solve(found, view)
    # Error is measured with a wide search. With a narrow one, a line that is badly off
    # finds no paint, drops out, and the fit looks better than it is.
    wide, _ = _measure(*paint, view, WIDE)
    near, visible = _measure(*paint, view, radii[-1])
    error = float(np.quantile(np.abs(wide[:, 4]), 0.8)) if len(wide) else float("inf")
    return Fit(view, error, len(near) / max(visible, 1), len(near))


def refine(white: np.ndarray, view: FieldMap, radii: tuple[float, ...] = (14, 10, 7, 5, 5)) -> Fit:
    """Snap a rough mapping onto the painted lines, searching `radii` pixels each round."""
    return _refine(layers(white), view, radii)


def start(white: np.ndarray, field_points: np.ndarray, clicks: np.ndarray) -> Fit:
    """Fit the mapping and lens curvature on one frame from a few points known roughly."""
    height, width = white.shape
    paint = layers(white)

    def attempt(curve: float) -> Fit:
        lens = Lens(curve, width, height)
        h = field.fit_homography(field_points, lens.straighten(clicks))
        return _refine(paint, FieldMap(h, lens), (14, 10, 7, 5, 5))

    def cost(fit: Fit) -> float:
        return _misfit(paint, fit)

    curves = np.linspace(-0.12, 0.12, 13)
    best = min((attempt(c) for c in curves), key=cost)
    for step in (0.01, 0.005, 0.0025):
        around = [attempt(best.map.lens.curve + d) for d in (-step, step)]
        best = min([best, *around], key=cost)
    return best


def _misfit(paint: tuple[np.ndarray, np.ndarray], fit: Fit) -> float:
    """Average distance from line to paint in pixels."""
    wide, visible = _measure(*paint, fit.map, WIDE)
    # Samples with no paint nearby count as a full miss, so losing lines never helps.
    missing = max(visible - len(wide), 0)
    return (np.abs(wide[:, 4]).sum() + WIDE * missing) / max(visible, 1)


def _yard_size(view: FieldMap) -> float:
    """How large a yard looks in the middle of the picture, in pixels."""
    middle = np.array([view.lens.width / 2, view.lens.height / 2])
    spots = view.to_field(np.array([middle - [20, 0], middle + [20, 0]]))
    return 40 / float(np.linalg.norm(spots[1] - spots[0]))


def _recurve(white: np.ndarray, fit: Fit) -> Fit:
    """The same fit with its lens curvature measured again, in small steps."""
    paint = layers(white)
    best, lowest = fit, _misfit(paint, fit)
    for step in (0.005, 0.0025, 0.00125):
        improved = True
        while improved:
            improved = False
            for d in (-step, step):
                lens = Lens(best.map.lens.curve + d, best.map.lens.width, best.map.lens.height)
                # The same field spots stay where they are in the picture while the lens changes.
                other = _refine(paint, _with_lens(best.map, lens), (7, 5, 5))
                misfit = _misfit(paint, other)
                if other.ok and misfit < lowest - 1e-3:
                    best, lowest, improved = other, misfit, True
    return best


def _with_lens(view: FieldMap, lens: Lens) -> FieldMap:
    """Nearly the same map through a lens with another curvature."""
    size = np.array([view.lens.width, view.lens.height])
    pixels = np.stack(np.meshgrid(np.linspace(0.05, 0.95, 7), np.linspace(0.3, 0.95, 5)), -1)
    pixels = pixels.reshape(-1, 2) * size
    return FieldMap(field.fit_homography(view.to_field(pixels), lens.straighten(pixels)), lens)


def camera_motion(before: np.ndarray, after: np.ndarray, lens: Lens) -> np.ndarray:
    """Homography taking perfect-lens pixels in one frame to the next.

    Images may be smaller than the lens; corners are scaled up to match.
    """
    scale = lens.width / before.shape[1]
    corners = cv2.goodFeaturesToTrack(before, 800, 0.005, 12)
    if corners is None or len(corners) < 12:
        return np.eye(3)
    moved, status, _ = cv2.calcOpticalFlowPyrLK(
        before, after, corners, None, winSize=(21, 21), maxLevel=4
    )
    good = status.ravel() == 1
    if good.sum() < 12:
        return np.eye(3)
    h, _ = cv2.findHomography(
        lens.straighten(corners[good] * scale), lens.straighten(moved[good] * scale), cv2.RANSAC, 3
    )
    return np.eye(3) if h is None else h


def follow(whites: list[np.ndarray], reference: int, first: Fit) -> list[Fit]:
    """Carry the mapping from frame `reference` to every other frame, in both directions.

    The curvature of the lens changes as it zooms, so it is measured again whenever it has.
    """
    fits: list[Fit | None] = [None] * len(whites)
    fits[reference] = first
    half = [cv2.resize(w, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for w in whites]
    for step in (1, -1):
        i = reference + step
        size = _yard_size(first.map)
        while 0 <= i < len(whites):
            lens = fits[i - step].map.lens
            motion = camera_motion(half[i - step], half[i], lens)
            guess = FieldMap(motion @ fits[i - step].map.h, lens)
            fit = refine(whites[i], guess, radii=(6, 4))
            if fit.ok and abs(np.log(_yard_size(fit.map) / size)) > ZOOMED:
                fit = _recurve(whites[i], fit)
                size = _yard_size(fit.map)
            # If the paint is hidden, trust camera motion alone for this frame.
            fits[i] = fit if fit.ok else Fit(guess, fit.error_px, fit.support, fit.samples)
            i += step
    return fits


def draw_lines(image: np.ndarray, view: FieldMap) -> np.ndarray:
    """Overlay the mapped yard lines, hashes and boundary, for checking by eye."""
    out = image.copy()
    rows = [(1, y) for y in field.ROWS.values()]
    for axis, value in RIDGES + rows + [(0, 0.0), (0, field.LENGTH)]:
        p, _ = _line_samples(view, axis, value)
        if len(p) > 1:
            colour = (0, 0, 255) if axis == 0 else (255, 0, 255)
            cv2.polylines(out, [np.round(p).astype(np.int32)], False, colour, 1, cv2.LINE_AA)
    return out
