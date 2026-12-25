"""Run a clip through every stage, saving the slow ones so they only run once."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from nfltrack import appearance, field, teams, track
from nfltrack.calibrate import FieldMap, Lens, camera_motion, follow, start, whiteness
from nfltrack.data import DATA, clip_path, truth
from nfltrack.evaluate import (
    Alignment,
    PeopleReport,
    Report,
    align,
    evaluate,
    evaluate_people,
)

STRIDE = 2  # Use every second frame: 30 a second is plenty at football speeds.
CLOSE_VIEWS = ("Endzone", "Sideline")
CLOSE_STRIDE = 6  # Ten looks a second at each jersey number is plenty.
OUT_OF_STEP = 0.8  # Seconds the closer views may be ahead of or behind the wide one.
SEEN = 0.35  # Detections in the closer views are large and clear, so doubtful ones can go.
CLICKS = Path(__file__).resolve().parents[2] / "configs" / "calibration"
CACHE = DATA / "cache"


class MappingError(RuntimeError):
    """The field could not be located reliably in this clip."""


def read_frames(path: Path) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame number, BGR image) for every STRIDE-th frame."""
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise FileNotFoundError(f"Cannot open {path}")
    number = 0
    while video.grab():
        if number % STRIDE == 0:
            ok, image = video.retrieve()
            if ok:
                yield number, image
        number += 1
    video.release()


def seconds_per_frame(path: Path) -> float:
    video = cv2.VideoCapture(str(path))
    fps = video.get(cv2.CAP_PROP_FPS)
    video.release()
    if not fps:
        raise FileNotFoundError(f"Cannot read the frame rate of {path}")
    return 1 / fps


def clicks_path(play: str, view: str) -> Path:
    return CLICKS / f"{play}_{view}.json"


def field_maps(play: str, view: str = "All29", redo: bool = False) -> tuple[dict, pd.DataFrame]:
    """The field mapping for every used frame, and how well each one fits the paint."""
    saved = CACHE / f"{play}_{view}_maps.npz"
    source = clicks_path(play, view)
    if not source.exists():
        raise FileNotFoundError(f"No clicks for {play} {view}. Run: nfltrack calibrate {play}")
    if redo or not saved.exists() or saved.stat().st_mtime < source.stat().st_mtime:
        config = json.loads(source.read_text())
        points = np.array([(c["x"], field.ROWS[c["row"]]) for c in config["clicks"]], float)
        clicks = np.array([(c["u"], c["v"]) for c in config["clicks"]], float)
        frames, whites = [], []
        for number, image in read_frames(clip_path(play, view)):
            frames.append(number)
            whites.append(whiteness(image))
        reference = frames.index(config["frame"])
        first = start(whites[reference], points, clicks)
        if not first.ok:
            raise MappingError(f"{play} {view}: {first.problem}")
        fits = follow(whites, reference, first)
        lens = first.map.lens
        saved.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            saved,
            frames=frames,
            h=[f.map.h for f in fits],
            lens=[lens.curve, lens.width, lens.height],
            error_px=[f.error_px for f in fits],
            support=[f.support for f in fits],
            ok=[f.ok for f in fits],
        )
    z = np.load(saved)
    lens = Lens(float(z["lens"][0]), int(z["lens"][1]), int(z["lens"][2]))
    maps = {int(n): FieldMap(h, lens) for n, h in zip(z["frames"], z["h"], strict=True)}
    quality = pd.DataFrame({k: z[k] for k in ("frames", "error_px", "support", "ok")})
    return maps, quality


def detections(play: str, view: str = "All29", redo: bool = False, detector=None) -> pd.DataFrame:
    """Every person found on or near the field, one row per box."""
    saved = CACHE / f"{play}_{view}_detections.parquet"
    if redo or not saved.exists():
        from nfltrack.detect import Detector, field_box

        detector = detector or Detector()
        maps, _ = field_maps(play, view)
        parts = []
        for number, image in read_frames(clip_path(play, view)):
            found = detector(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), field_box(maps[number]))
            boxes = pd.DataFrame(found.xyxy, columns=["x1", "y1", "x2", "y2"])
            parts.append(boxes.assign(frame=number, confidence=found.confidence))
        saved.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(parts, ignore_index=True).to_parquet(saved)
    return pd.read_parquet(saved)


def _fresh(saved: Path, *sources: Path) -> bool:
    """Whether a saved file exists and is newer than everything it was made from."""
    return saved.exists() and all(saved.stat().st_mtime >= s.stat().st_mtime for s in sources)


def kind_model(play: str, view: str = "All29", eyes=None) -> appearance.KindModel:
    """Learn to spot officials from the hand labels, never using those of `play` itself."""
    others = [p for p in appearance.labelled_plays() if p != play]
    if not others:
        raise FileNotFoundError(f"No hand labels in {appearance.PEOPLE}")
    features, kinds = [], []
    for other in others:
        saved = CACHE / f"{other}_{view}_labels.npz"
        if not _fresh(saved, appearance.PEOPLE / f"{other}.csv"):
            table = appearance.labels(other)
            eyes = eyes or appearance.Eyes()
            seen, _ = appearance.describe(read_frames(clip_path(other, view)), table, eyes)
            saved.parent.mkdir(parents=True, exist_ok=True)
            np.savez(saved, features=seen, kinds=table["kind"].map(appearance.KINDS.index))
        z = np.load(saved)
        features.append(z["features"])
        kinds.append(z["kinds"])
    return appearance.fit_kinds(np.concatenate(features), np.concatenate(kinds))


def looks(play: str, view: str = "All29", redo: bool = False) -> pd.DataFrame:
    """Kind and colours of everyone detected on the field, indexed by row in `detections`."""
    saved = CACHE / f"{play}_{view}_looks.parquet"
    found, (maps, _) = detections(play, view), field_maps(play, view)
    sources = [CACHE / f"{play}_{view}_{name}" for name in ("detections.parquet", "maps.npz")]
    sources += [appearance.PEOPLE / f"{p}.csv" for p in appearance.labelled_plays()]
    if redo or not _fresh(saved, *sources):
        boxes, keep = found[appearance.BOX].to_numpy(float), np.zeros(len(found), bool)
        for frame, rows in found.groupby("frame").indices.items():
            spots = maps[frame].to_field(track.feet(boxes[rows]))
            keep[rows] = field.on_field(spots, track.SIDELINE_MARGIN)
        eyes = appearance.Eyes()
        frames = read_frames(clip_path(play, view))
        features, shades = appearance.describe(frames, found[keep], eyes)
        columns = [*appearance.KINDS, *appearance.COLOURS]
        values = np.hstack([kind_model(play, view, eyes)(features), shades])
        table = pd.DataFrame(values, columns=columns, index=np.flatnonzero(keep))
        table.to_parquet(saved)
    return pd.read_parquet(saved)


def tracks(play: str, view: str = "All29", **settings) -> pd.DataFrame:
    """Smoothed position, speed, team and jersey number for every tracked person.

    The number is -1 where nobody could read it. It comes from the closer views, if there
    are any.
    """
    maps, _ = field_maps(play, view)
    spf = seconds_per_frame(clip_path(play, view))
    linked = track.link(detections(play, view), maps, spf, **settings)
    people = teams.sort_people(linked.join(looks(play, view), on="detection"))
    people = people.drop(columns=[*appearance.KINDS, *appearance.COLOURS])
    people = track.rejoin(people).assign(number=-1)
    smooth = track.finish(people)
    closer = closer_views(play, view)
    if closer and len(smooth):
        from nfltrack import jerseys

        looked = readings(play, smooth, closer)
        named = jerseys.untangle(smooth, looked).set_index("detection")
        # Smooth again from the measured positions, now that some tracks have changed hands.
        people = people[people["detection"].isin(named.index)]
        people = people.assign(
            track_id=people["detection"].map(named["track_id"]),
            number=people["detection"].map(named["number"]),
        )
        smooth = track.finish(people)
    return smooth.drop(columns="detection")


def closer_views(play: str, view: str = "All29") -> list[str]:
    """The closer views we have of a play, if it is being tracked in the wide one."""
    return [v for v in CLOSE_VIEWS if view == "All29" and clip_path(play, v).exists()]


def close_people(play: str, view: str, redo: bool = False) -> tuple[pd.DataFrame, dict, tuple]:
    """Everyone seen in a closer view and what their jersey may say, camera motion, and size.

    The motion takes pixels from one used frame to the next.
    """
    saved, moves = CACHE / f"{play}_{view}_people.parquet", CACHE / f"{play}_{view}_motion.npz"
    path = clip_path(play, view)
    if redo or not saved.exists() or not moves.exists():
        from nfltrack.detect import Detector
        from nfltrack.jerseys import NUMBERS, Reader

        detector, reader = Detector(), Reader()
        parts, motion, before, lens, total = [], {}, None, None, np.eye(3)
        for number, image in read_frames(path):
            height, width = image.shape[:2]
            lens = Lens(0.0, width, height)
            grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            half = cv2.resize(grey, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            if before is not None:
                total = camera_motion(before, half, lens) @ total
            before = half
            if number % CLOSE_STRIDE:
                continue
            motion[number], total = total, np.eye(3)
            whole = (0, 0, width, height)
            found = detector(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), whole)
            found = found[found.confidence > SEEN]
            chances = pd.DataFrame(reader(image, found.xyxy), columns=NUMBERS, dtype=np.float32)
            boxes = pd.DataFrame(found.xyxy, columns=appearance.BOX)
            parts.append(pd.concat([boxes, chances], axis=1).assign(frame=number))
        saved.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(parts, ignore_index=True).to_parquet(saved)
        np.savez(moves, frames=list(motion), h=list(motion.values()), size=(width, height))
    z = np.load(moves)
    motion = dict(zip(z["frames"].tolist(), z["h"], strict=True))
    return pd.read_parquet(saved), motion, tuple(z["size"].tolist())


def readings(play: str, people: pd.DataFrame, views: list[str]) -> pd.DataFrame:
    """Every look at a tracked player's jersey in the closer views.

    Has track_id, team, the frame of the wide view that `people` comes from, and NUMBERS.
    """
    from nfltrack import closeup
    from nfltrack.jerseys import NUMBERS

    playing = people[people["team"].isin(["light", "dark", "official"])]
    playing = playing[playing["y"].between(1, field.WIDTH - 1)]
    by_frame = dict(tuple(playing.groupby("frame")))
    spots = {n: g[["x", "y"]].to_numpy(float) for n, g in by_frame.items()}
    seen, boxes, matches = {}, {}, {}

    def shifted(late: int) -> dict[int, np.ndarray]:
        return {n - late: s for n, s in spots.items()}

    def place(late: int) -> None:
        for view in views:
            seen[view], motion, size = close_people(play, view)
            groups = seen[view].groupby("frame")
            boxes[view] = {n: g[appearance.BOX].to_numpy(float) for n, g in groups}
            matches[view] = closeup.place(shifted(late), boxes[view], motion, view, size)

    # The wide view is not always in step with the closer two, which share a clock. Find the
    # lag that suits both, and place the cameras again if it matters.
    late = 0
    place(late)
    reach = round(OUT_OF_STEP / seconds_per_frame(clip_path(play, views[0]))) // STRIDE * STRIDE
    choices = sorted(range(-reach, reach + 1, 2 * STRIDE), key=abs)
    for _ in range(3):
        moved = shifted(late)
        each = [closeup.lag_scores(moved, boxes[v], matches[v], choices) for v in views]
        more = choices[int(np.sum(each, axis=0).argmax())]
        if abs(more) <= 2 * STRIDE:
            break
        late += more
        place(late)

    parts = [pd.DataFrame(columns=["track_id", "team", "frame", *NUMBERS])]
    for view in views:
        where = seen[view].groupby("frame").indices
        for n, match in matches[view].items():
            if match.ok:
                person, box = match.pairs[:, 0], match.pairs[:, 1]
                who = by_frame[n + late].iloc[person][["track_id", "team", "frame"]]
                chances = seen[view].iloc[where[n][box]][NUMBERS]
                parts.append(who.reset_index(drop=True).join(chances.reset_index(drop=True)))
    return pd.concat(parts[1:] or parts, ignore_index=True)


def visible_truth(play: str, maps: dict[int, FieldMap], how: Alignment, spf: float):
    """The NFL tracking, marked with which players were inside the picture."""
    table = truth(play)
    spots = table[["x", "y"]].to_numpy(float)
    if how.rotated:
        spots = np.array([field.LENGTH, field.WIDTH]) - spots
    frames = np.array(sorted(maps))
    wanted = (table["t"].to_numpy() - how.shift_seconds) / spf
    nearest = frames[np.abs(frames[None] - wanted[:, None]).argmin(axis=1)]
    inside = np.zeros(len(table), bool)
    for frame in np.unique(nearest):
        rows = nearest == frame
        p, lens = maps[frame].to_image(spots[rows]), maps[frame].lens
        inside[rows] = (p >= 0).all(axis=1) & (p[:, 0] < lens.width) & (p[:, 1] < lens.height)
    # Outside the span of the video nobody is visible.
    inside &= (wanted >= frames[0]) & (wanted <= frames[-1])
    return table.assign(visible=inside)


def score(play: str, view: str = "All29", **settings) -> tuple[Report, PeopleReport, Alignment]:
    """Accuracy of one play against the NFL tracking, and the hand labels if it has any.

    Positions are scored on the people taken for players, so a player mistaken for an
    official counts as missed.
    """
    predicted = tracks(play, view, **settings)
    how = align(truth(play), predicted)
    maps, _ = field_maps(play, view)
    actual = visible_truth(play, maps, how, seconds_per_frame(clip_path(play, view)))
    placed = how.apply(predicted)
    labels = appearance.labels(play) if play in appearance.labelled_plays() else None
    players = placed[placed["team"].isin(teams.TEAMS)]
    return evaluate(actual, players), evaluate_people(actual, placed, labels), how
