"""Work out where a closer camera is pointing, using the people in the wide view as markers.

The Endzone and Sideline views are zoomed in too far to show both sidelines, so the paint
does not pin them down. The wide view already says where everyone stands, though. The right
camera is the one that makes those spots land on the people in the closer picture. It never
moves during a clip: it only turns and zooms.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np
import supervision as sv
import torch
from scipy.optimize import least_squares, linear_sum_assignment
from trackers import BoTSORTTracker

from nfltrack import field

TALL = 2.0  # Yards from the ground to the top of a player's box, on average.
ZOOMS = np.log(np.geomspace(0.8, 9.0, 11))  # Focal length in picture widths.
# Typical places for each camera, in yards. Fits may move well away from these.
PLACES = {
    "Endzone": [
        (x, field.WIDTH / 2, z)
        for back in (32, 45, 58)
        for x in (-back, field.LENGTH + back)
        for z in (20, 30, 40)
    ],
    "Sideline": [
        (x, y, z)
        for back in (50, 68, 85)
        for y in (-back, field.WIDTH + back)
        for x in (48, 60, 72)
        for z in (30, 48)
    ],
}
ANYWHERE = (12.0, 12.0, 8.0)  # How far a fit may move the camera, in yards.
FIXED = (0.7, 0.7, 0.7)
FREELY = (9.0, 9.0, 9.0)  # The same for pan and tilt in radians, and for zoom.
BARELY = (0.01, 0.01, 0.04)
LOWEST = 8.0  # Yards. Every one of these cameras is up in the stands.
KEEP = 0.12  # Head start for carrying on from the frame before over searching afresh.
CROWD = 8  # Pairs a fresh search needs to overrule that. A handful can line up by luck.
EASY = 0.7  # Carried-on fits this good are not worth checking against a fresh search.
GOOD = 0.5  # Fits scoring below this are not trusted.
AROUND = 60  # Video frames either side, when deciding who is who over about two seconds.
FITS = 0.5  # Body heights a person may be from their box, on average over that time.
WRONG_SIZE = 0.5  # How much a box of the wrong height counts, against one in the wrong place.


@dataclass(frozen=True)
class Camera:
    """A camera in field yards, z up. `zoom` is the log of the focal length in pixels."""

    x: float
    y: float
    z: float
    pan: float
    tilt: float
    zoom: float
    roll: float
    width: int
    height: int

    @property
    def values(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z, self.pan, self.tilt, self.zoom, self.roll])

    def moved(self, values: np.ndarray) -> Camera:
        return Camera(*(float(v) for v in values), self.width, self.height)

    def axes(self) -> np.ndarray:
        """Rows are the directions of picture right, picture down, and into the picture."""
        cp, sp, ct, st = np.cos(self.pan), np.sin(self.pan), np.cos(self.tilt), np.sin(self.tilt)
        right, down = np.array([sp, -cp, 0.0]), np.array([-st * cp, -st * sp, -ct])
        c, s = np.cos(self.roll), np.sin(self.roll)
        return np.array([c * right + s * down, c * down - s * right, [ct * cp, ct * sp, -st]])

    def to_image(self, spots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixels of points on the ground, and how tall a player there looks in pixels."""
        spots = np.asarray(spots, float).reshape(-1, 2)
        away = np.column_stack([spots, np.zeros(len(spots))]) - [self.x, self.y, self.z]
        seen = away @ self.axes().T
        depth = np.maximum(seen[:, 2], 1.0)
        focal = np.exp(self.zoom)
        middle = np.array([self.width / 2, self.height / 2])
        return middle + focal * seen[:, :2] / depth[:, None], focal * TALL / depth * np.cos(
            self.tilt
        )

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        """Direction in the world that each pixel looks along."""
        pixels = np.asarray(pixels, float).reshape(-1, 2)
        flat = (pixels - [self.width / 2, self.height / 2]) / np.exp(self.zoom)
        return np.column_stack([flat, np.ones(len(flat))]) @ self.axes()

    def to_field(self, pixels: np.ndarray) -> np.ndarray:
        """Where each pixel meets the ground."""
        ray = self.rays(pixels)
        return np.array([self.x, self.y]) - ray[:, :2] * (
            self.z / np.minimum(ray[:, 2], -1e-3)
        ).reshape(-1, 1)


@dataclass(frozen=True)
class Match:
    camera: Camera
    score: float  # 1 is perfect: everyone paired up, and standing exactly right.
    pairs: np.ndarray  # (N, 2) positions in the list of people and the list of boxes.

    @property
    def ok(self) -> bool:
        return self.score > GOOD


def _feet(boxes: np.ndarray) -> np.ndarray:
    return np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])


def search(
    people: np.ndarray, boxes: np.ndarray, places: list, size: tuple[int, int], count: int = 15
) -> list[Camera]:
    """Cameras worth a closer look, best first.

    From each place and zoom, turn the camera until one person lands on one box, for every
    such pairing, and count how many of the others then land on a box of the right height.
    """
    width, height = size
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def tensor(a) -> torch.Tensor:
        return torch.tensor(np.asarray(a, np.float32), device=device)

    feet, tall = _feet(boxes), boxes[:, 3] - boxes[:, 1]
    central = np.argsort(np.abs(feet - [width / 2, height / 2]).sum(axis=1))[:10]
    grid = [
        g.reshape(-1)
        for g in np.meshgrid(
            np.arange(len(places)), ZOOMS + np.log(width), np.arange(len(people)), central
        )
    ]
    where, zoom = tensor(places)[grid[0].astype(int)], tensor(grid[1])
    person, box = tensor(people)[grid[2].astype(int)], tensor(feet)[grid[3].astype(int)]
    spots, marks, heights = tensor(people), tensor(feet), tensor(tall)
    best = []
    for part in torch.arange(len(zoom), device=device).split(20000):
        place, focal = where[part], zoom[part].exp()
        flat, drop = person[part] - place[:, :2], -place[:, 2]
        rx = (box[part, 0] - width / 2) / focal
        ry = (box[part, 1] - height / 2) / focal
        # Solve for the tilt, then the pan, that send this ray through that person's feet.
        slope = -drop / torch.sqrt((flat**2).sum(1) + drop**2) * torch.sqrt(rx**2 + ry**2 + 1)
        tilt = torch.asin((slope / torch.sqrt(1 + ry**2)).clamp(-1, 1)) - torch.atan(ry)
        ct, st = tilt.cos(), tilt.sin()
        pan = torch.atan2(flat[:, 1], flat[:, 0]) + torch.atan2(rx, ct - st * ry)
        cp, sp = pan.cos(), pan.sin()

        away = spots[None] - place[:, None, :2]
        forward = away[..., 0] * cp[:, None] + away[..., 1] * sp[:, None]
        sideways = away[..., 0] * sp[:, None] - away[..., 1] * cp[:, None]
        depth = (forward * ct[:, None] - drop[:, None] * st[:, None]).clamp(min=1)
        down = -forward * st[:, None] - drop[:, None] * ct[:, None]
        u = width / 2 + focal[:, None] * sideways / depth
        v = height / 2 + focal[:, None] * down / depth
        size_there = focal[:, None] * TALL / depth * ct[:, None]
        off = (u[..., None] - marks[:, 0]) ** 2 + (v[..., None] - marks[:, 1]) ** 2
        off = off / (0.4 * size_there[..., None]) ** 2
        off = off + ((heights / size_there[..., None]).log() / 0.35) ** 2
        hit = (-off / 2).exp()
        seen = (u > 0) & (u < width) & (v > 0) & (v < height)
        # The +3 stops a camera that sees two people from winning by getting both right.
        score = (hit.amax(2) * seen).sum(1) / (seen.sum(1) + 3)
        score = score + hit.amax(1).sum(1) / (len(marks) + 3)
        top = score.topk(min(60, len(score))).indices
        best.append(torch.column_stack([score, place, pan, tilt, zoom[part]])[top].cpu().numpy())
    ranked = np.concatenate(best)
    ranked = ranked[np.argsort(-ranked[:, 0])]
    chosen: list[np.ndarray] = []
    for row in ranked:
        apart = [np.abs((row[1:] - c[1:]) / [8, 8, 5, 0.03, 0.03, 0.15]).max() for c in chosen]
        if min(apart, default=9) > 1:
            chosen.append(row)
        if len(chosen) == count:
            break
    return [Camera(*row[1:].tolist(), 0.0, width, height) for row in chosen]


def fit(
    camera: Camera,
    people: np.ndarray,
    boxes: np.ndarray,
    loose=ANYWHERE,
    turn=FREELY,
    fewest: int = 5,
) -> Match:
    """Pair people with boxes and adjust the camera to suit, a few times over.

    `loose` and `turn` say how far its position, and its pan, tilt and zoom, may change.
    With fewer than `fewest` pairs the camera is left alone and scores 0.
    """
    nothing = Match(camera, 0.0, np.empty((0, 2), int))
    first, slack = camera.values, np.array([*loose, *turn, 0.02])
    low = np.array([-np.inf, -np.inf, LOWEST, *[-np.inf] * 4])
    first[2] = max(first[2], LOWEST + 0.1)
    camera = camera.moved(first)
    feet, tall = _feet(boxes), boxes[:, 3] - boxes[:, 1]

    def pair(limit: float):
        spots, height = camera.to_image(people)
        # Measured in body heights, so near and far players count the same.
        off = np.linalg.norm(spots[:, None] - feet[None], axis=2) / height[:, None]
        i, j = linear_sum_assignment(np.minimum(off, limit))
        near = off[i, j] < limit
        return i[near], j[near], off[i, j][near]

    for limit in (1.2, 0.8, 0.6, 0.5):
        i, j, _ = pair(limit)
        if len(i) < fewest:
            return nothing

        def miss(values: np.ndarray, base=camera, i=i, j=j) -> np.ndarray:
            spots, height = base.moved(values).to_image(people[i])
            stray = (spots - feet[j]) / height[:, None] * 8
            size = np.log(np.maximum(height, 1) / tall[j]) * 1.5
            return np.concatenate([stray.ravel(), size, (values - first) / slack / 2])

        solved = least_squares(
            miss,
            camera.values,
            loss="soft_l1",
            bounds=(low, np.inf),
            x_scale=[5, 5, 5, 0.02, 0.02, 0.05, 0.01],
            max_nfev=25,
        )
        camera = camera.moved(solved.x)
    i, j, off = pair(0.5)
    if len(i) < fewest:
        return nothing
    spots, _ = camera.to_image(people)
    visible = ((spots > 0) & (spots < [camera.width, camera.height])).all(axis=1).sum()
    # People beyond the sidelines are not in `people`, so they must not count against it.
    playing = max(field.on_field(camera.to_field(feet), -1.0).sum(), len(i))
    score = 2 * len(i) / (visible + playing) - np.median(off) / 2
    return Match(camera, float(score), np.column_stack([i, j]))


def turned(camera: Camera, motion: np.ndarray) -> Camera:
    """The same camera after the picture moved by `motion`, a homography in pixels."""
    u, v = np.meshgrid(np.linspace(0.1, 0.9, 5), np.linspace(0.1, 0.9, 4))
    before = np.column_stack([u.ravel() * camera.width, v.ravel() * camera.height])
    after, rays = field.project(motion, before), camera.rays(before)
    middle = np.array([camera.width / 2, camera.height / 2])

    def miss(turn: np.ndarray) -> np.ndarray:
        now = replace(camera, pan=turn[0], tilt=turn[1], zoom=turn[2], roll=turn[3])
        seen = rays @ now.axes().T
        return (middle + np.exp(now.zoom) * seen[:, :2] / seen[:, 2:] - after).ravel()

    values = least_squares(miss, camera.values[3:], x_scale=[0.02, 0.02, 0.05, 0.01]).x
    return replace(
        camera, **dict(zip(("pan", "tilt", "zoom", "roll"), map(float, values), strict=True))
    )


def place(
    people: dict[int, np.ndarray],
    boxes: dict[int, np.ndarray],
    motion: dict[int, np.ndarray],
    view: str,
    size: tuple[int, int],
) -> dict[int, Match]:
    """The camera for every frame in `boxes`, where one can be found.

    `motion[n]` takes pixels from the frame before `n` to frame `n`.
    """
    frames = [n for n in sorted(boxes) if n in people and len(boxes[n]) >= 5]
    if not frames:
        return {}

    def best(n: int, places: list, loose, count: int) -> Match:
        found = search(people[n], boxes[n], places, size, count)
        return max((fit(c, people[n], boxes[n], loose) for c in found), key=lambda m: m.score)

    # The camera stays put, so agree on its position using the frames that fit best.
    spread = np.unique(np.linspace(0, len(frames) - 1, 9).round().astype(int))
    tried = sorted((best(frames[k], PLACES[view], ANYWHERE, 15) for k in spread), key=_score)[-4:]
    spots = [tuple(m.camera.values[:3]) for m in tried]
    spot = max(spots, key=lambda s: sum(best(frames[k], [s], FIXED, 3).score for k in spread))
    keys = {frames[k]: best(frames[k], [spot], FIXED, 5) for k in spread}

    # Then walk outwards from the surest frame, so pile-ups borrow from clearer moments.
    first = max(keys, key=lambda n: keys[n].score)
    out, sure = {first: keys[first]}, frames.index(first)
    for step, order in ((1, range(sure + 1, len(frames))), (-1, range(sure - 1, -1, -1))):
        last = keys[first].camera
        for k in order:
            n = frames[k]
            move = motion.get(max(n, frames[k - step]), np.eye(3))
            guess = turned(last, move if step == 1 else np.linalg.inv(move))
            carried = fit(guess, people[n], boxes[n], FIXED, BARELY, fewest=3)
            out[n] = carried if carried.score > 0 else replace(carried, camera=guess)
            if carried.score < EASY:
                fresh = best(n, [spot], FIXED, 5)
                if len(fresh.pairs) >= CROWD and fresh.score > carried.score + KEEP:
                    out[n] = fresh
            last = out[n].camera
    return out


def lag_scores(
    people: dict[int, np.ndarray],
    boxes: dict[int, np.ndarray],
    matches: dict[int, Match],
    choices: list[int],
) -> np.ndarray:
    """How well people line up if the wide view is late by each number of frames.

    Only moments with a lot of movement are used, since standing players look the same
    whatever the lag. All zeros if there is too little to go on.
    """
    good = [n for n in matches if matches[n].ok]
    good = [n for n in good if all(n + c in people for c in (min(choices), max(choices)))]
    if len(good) < 5:
        return np.zeros(len(choices))
    reach = max(max(choices), 1)

    def movement(n: int) -> float:
        now, later = people[n], people[n + reach]
        gaps = np.linalg.norm(now[:, None] - later[None], axis=2)
        return float(np.median(gaps.min(axis=1)))

    busy = sorted(good, key=movement)[-14:]

    def agreement(choice: int) -> float:
        fits = (fit(matches[n].camera, people[n + choice], boxes[n], FIXED, BARELY) for n in busy)
        return float(np.mean([m.score for m in fits]))

    return np.array([agreement(c) for c in choices])


def _score(match: Match) -> float:
    return match.score


def follow(
    boxes: dict[int, np.ndarray], motion: dict[int, np.ndarray], size: tuple[int, int], rate: float
) -> dict[int, np.ndarray]:
    """Track people inside a closer view: an id for every box, or -1. `rate` is in frames a second.

    It is much easier to see who is who here than in the wide view, for as long as they stay
    in the picture.
    """
    tracker = BoTSORTTracker(
        frame_rate=rate,
        lost_track_buffer=15,
        track_activation_threshold=0.5,
        high_conf_det_threshold=0.5,
        minimum_consecutive_frames=1,
        minimum_iou_threshold_first_assoc=0.3,
        minimum_iou_threshold_second_assoc=0.5,
        enable_cmc=False,  # The camera motion is known already.
    )
    u, v = np.meshgrid(np.linspace(0, size[0], 9), np.linspace(0, size[1], 6))
    grid = np.column_stack([u.ravel(), v.ravel()])
    out = {}
    for n in sorted(motion):
        now = boxes.get(n, np.empty((0, 4)))
        affine, _ = cv2.estimateAffine2D(grid, field.project(motion[n], grid), method=cv2.LMEDS)
        found = sv.Detections(
            xyxy=now.astype(np.float32),
            confidence=np.full(len(now), 0.9, np.float32),
            class_id=np.zeros(len(now), int),
            data={"box": np.arange(len(now))},
        )
        seen = tracker.update(found, cmc_transform=np.eye(2, 3) if affine is None else affine)
        out[n] = np.full(len(now), -1)
        if len(now):
            out[n][seen.data["box"]] = seen.tracker_id
    return out


def pair_over_time(
    people: dict[int, np.ndarray],
    pieces: dict[int, np.ndarray],
    boxes: dict[int, np.ndarray],
    followed: dict[int, np.ndarray],
    matches: dict[int, Match],
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Which box is whose, judged over about two seconds instead of one picture at a time.

    `pieces` says which piece of track each of `people` is from, and `followed` is from
    `follow`. Returns the pairs for each frame, as in `Match`, and for each pair how much
    better it fits than any other for that person or that box, in body heights.
    """
    off, history = {}, {}
    for n in sorted(matches):
        if not matches[n].ok or n not in people:
            continue
        spots, height = matches[n].camera.to_image(people[n])
        tall = boxes[n][:, 3] - boxes[n][:, 1]
        stray = np.linalg.norm(spots[:, None] - _feet(boxes[n])[None], axis=2) / height[:, None]
        off[n] = np.hypot(stray, WRONG_SIZE * np.log(height[:, None] / tall[None]))
        for i, j in zip(*np.nonzero(off[n] < 2.0), strict=True):
            if followed[n][j] >= 0:
                key = (pieces[n][i], followed[n][j])
                history.setdefault(key, []).append((n, off[n][i, j]))
    history = {k: np.array(v) for k, v in history.items()}
    out = {}
    for n, now in off.items():
        typical = np.full(now.shape, 9.0)
        for i, j in zip(*np.nonzero(now < 1.2), strict=True):
            near = np.array([now[i, j]])
            if followed[n][j] >= 0:
                past = history[pieces[n][i], followed[n][j]]
                near = past[np.abs(past[:, 0] - n) <= AROUND, 1]
            typical[i, j] = (near.sum() + FITS) / (len(near) + 1)  # Doubt pairs seldom seen.
        i, j = linear_sum_assignment(np.minimum(typical, 1.5 * FITS))
        fits = typical[i, j] < FITS
        i, j = i[fits], j[fits]
        rest = typical.copy()
        rest[i, j] = 9.0
        margin = np.minimum(rest[i].min(axis=1), rest[:, j].min(axis=0)) - typical[i, j]
        out[n] = np.column_stack([i, j]), margin
    return out
