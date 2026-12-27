"""Run a clip through every stage, saving the slow ones so they only run once."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from nfltrack import appearance, field, linking, locate, rosters, teams, track
from nfltrack.calibrate import FieldMap, Fit, Lens, camera_motion, follow, start, whiteness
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
WIDTH = 1920  # Pixels. Sizes in the code suit this, so smaller wide videos are enlarged to it.
CLOSE_VIEWS = ("Endzone", "Sideline")
CLOSE_STRIDE = 6  # Ten looks a second at each jersey number is plenty.
OUT_OF_STEP = 0.8  # Seconds the closer views may be ahead of or behind the wide one.
SEEN = 0.35  # Detections in the closer views are large and clear, so doubtful ones can go.
CLICKS = Path(__file__).resolve().parents[2] / "configs" / "calibration"
CACHE = DATA / "cache"


class MappingError(RuntimeError):
    """The field could not be located reliably in this clip."""


def full_size(image: np.ndarray) -> np.ndarray:
    """A picture of the tracked view at the size everything is tuned for."""
    if image.shape[1] == WIDTH:
        return image
    height = round(image.shape[0] * WIDTH / image.shape[1])
    return cv2.resize(image, (WIDTH, height), interpolation=cv2.INTER_CUBIC)


def tracked_frames(play: str, view: str) -> Iterator[tuple[int, np.ndarray]]:
    """Every used frame of the view that players are tracked in, at full size."""
    for number, image in read_frames(clip_path(play, view)):
        yield number, full_size(image)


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


def _from_clicks(play: str, view: str, frames: list[int], whites: list[np.ndarray]) -> list[Fit]:
    source = clicks_path(play, view)
    if not source.exists():
        raise FileNotFoundError(f"No clicks for {play} {view}. Run: nfltrack calibrate {play}")
    config = json.loads(source.read_text())
    points = np.array([(c["x"], field.ROWS[c["row"]]) for c in config["clicks"]], float)
    clicks = np.array([(c["u"], c["v"]) for c in config["clicks"]], float)
    reference = frames.index(config["frame"])
    first = start(whites[reference], points, clicks)
    if not first.ok:
        raise MappingError(f"{play} {view}: {first.problem}")
    return follow(whites, reference, first)


def field_maps(
    play: str, view: str = "All29", redo: bool = False, clicks: bool | None = None
) -> tuple[dict, pd.DataFrame]:
    """The field mapping for every used frame, and how well each one fits the paint.

    The field is found automatically, or from a person's `clicks` if that is asked for. By
    default whichever was saved last is used.
    """
    saved = CACHE / f"{play}_{view}_maps.npz"
    usable = saved.exists() and not redo
    if usable:
        # Maps from before the field could be found automatically do not say, and were clicked.
        with np.load(saved) as z:
            clicked = bool(z["clicked"]) if "clicked" in z else True
        usable = clicks is None or clicks == clicked
        if clicked and clicks_path(play, view).exists():
            usable &= _fresh(saved, clicks_path(play, view))
    if not usable:
        frames, whites = [], []
        for number, image in tracked_frames(play, view):
            frames.append(number)
            whites.append(whiteness(image))
        if clicks:
            fits = _from_clicks(play, view, frames, whites)
        else:
            fits, problem = locate.find(whites)
            if problem:
                advice = f"Mark it with 'nfltrack calibrate {play}', then add --clicks"
                raise MappingError(f"{play} {view}: {problem}. {advice}")
        lens = fits[0].map.lens
        saved.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            saved,
            frames=frames,
            h=[f.map.h for f in fits],
            lens=[lens.curve, lens.width, lens.height],
            curves=[f.map.lens.curve for f in fits],  # Changes when the camera zooms.
            error_px=[f.error_px for f in fits],
            support=[f.support for f in fits],
            ok=[f.ok for f in fits],
            clicked=bool(clicks),
        )
    z = np.load(saved)
    size = int(z["lens"][1]), int(z["lens"][2])
    curves = z["curves"] if "curves" in z else np.full(len(z["h"]), z["lens"][0])
    maps = {
        int(n): FieldMap(h, Lens(float(curve), *size))
        for n, h, curve in zip(z["frames"], z["h"], curves, strict=True)
    }
    quality = pd.DataFrame({k: z[k] for k in ("frames", "error_px", "support", "ok")})
    return maps, quality


def detected(play: str, view: str = "All29") -> bool:
    """Whether the people in a clip have been found since its field was last mapped."""
    names = ("detections.parquet", "maps.npz")
    return _fresh(*(CACHE / f"{play}_{view}_{name}" for name in names))


def detections(play: str, view: str = "All29", redo: bool = False, detector=None) -> pd.DataFrame:
    """Every person found on or near the field, one row per box."""
    saved = CACHE / f"{play}_{view}_detections.parquet"
    maps, _ = field_maps(play, view)
    if redo or not detected(play, view):
        from nfltrack.detect import Detector, field_box

        detector = detector or Detector()
        parts = []
        for number, image in tracked_frames(play, view):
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
            seen, _ = appearance.describe(tracked_frames(other, view), table, eyes)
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
        frames = tracked_frames(play, view)
        features, shades = appearance.describe(frames, found[keep], eyes)
        columns = [*appearance.KINDS, *appearance.COLOURS]
        values = np.hstack([kind_model(play, view, eyes)(features), shades])
        table = pd.DataFrame(values, columns=columns, index=np.flatnonzero(keep))
        table.to_parquet(saved)
    return pd.read_parquet(saved)


def tracks(play: str, view: str = "All29", **settings) -> pd.DataFrame:
    """Smoothed position, speed, team, jersey number and name for every tracked person.

    The number is -1 and the name empty where they are not known. They come from the closer
    views, if there are any, and the public rosters. Rows marked `hidden` are guesses.
    """
    maps, _ = field_maps(play, view)
    spf = seconds_per_frame(clip_path(play, view))
    linked = track.link(detections(play, view), maps, spf, **settings)
    linked = linked.join(looks(play, view), on="detection")
    linked = linked.sort_values(["track_id", "t"], ignore_index=True)
    # A first sorting, one track at a time. It finds the officials, and who to look for in
    # the closer views.
    people = teams.sort_people(linked)
    people = people.drop(columns=[*appearance.KINDS, *appearance.COLOURS])
    people = track.rejoin(people).assign(number=-1, name="", hidden=False)
    if people.empty:
        return track.finish(people).drop(columns="detection")
    # Then the players, looking at everything at once.
    piece = linking.cut(linked)
    pieces = pd.Series(piece, index=linked["detection"])
    smooth = track.finish(people)
    looked = readings(play, smooth, pieces, closer_views(play, view))
    players = linking.find_players(linked, piece, looked, rosters.rosters(play))
    players = players[[c for c in people if c != "hidden"]]
    # Whoever was taken for a player at first, but has no place in either team, is not one.
    others = people[~people["detection"].isin(players["detection"])]
    others = others.assign(
        track_id=others["track_id"] + players["track_id"].to_numpy().max(initial=-1) + 1,
        team=others["team"].where(~others["team"].isin(teams.TEAMS), "other"),
    )
    whole = pd.concat([linking.fill(players, STRIDE), others], ignore_index=True)
    return track.finish(whole).drop(columns="detection")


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


def readings(play: str, people: pd.DataFrame, pieces: pd.Series, views: list[str]) -> pd.DataFrame:
    """Every look at a tracked player's jersey in the closer views.

    `pieces` says which piece of track each detection is from. Has the `detection` in the wide
    view, the `view` it was read in, NUMBERS, the `person` this is among those followed in the
    closer views (or -1), and the `margin` by which they match better than anyone else.
    """
    from nfltrack import closeup
    from nfltrack.jerseys import NUMBERS

    nothing = pd.DataFrame(columns=["detection", "view", "person", "margin", *NUMBERS])
    if not views:
        return nothing
    playing = people[people["team"].isin(["light", "dark", "official"])]
    playing = playing[playing["y"].between(1, field.WIDTH - 1)]
    by_frame = dict(tuple(playing.groupby("frame")))
    spots = {n: g[["x", "y"]].to_numpy(float) for n, g in by_frame.items()}
    seen, boxes, matches, motion, size = {}, {}, {}, {}, {}

    def shifted(late: int) -> dict[int, np.ndarray]:
        return {n - late: s for n, s in spots.items()}

    def place(late: int) -> None:
        for view in views:
            seen[view], motion[view], size[view] = close_people(play, view)
            groups = seen[view].groupby("frame")
            boxes[view] = {n: g[appearance.BOX].to_numpy(float) for n, g in groups}
            matches[view] = closeup.place(
                shifted(late), boxes[view], motion[view], view, size[view]
            )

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

    ids = {n - late: pieces.loc[g["detection"]].to_numpy() for n, g in by_frame.items()}
    parts, count = [], 0
    for view in views:
        rate = 1 / (seconds_per_frame(clip_path(play, view)) * CLOSE_STRIDE)
        person = closeup.follow(boxes[view], motion[view], size[view], rate)
        where = seen[view].groupby("frame").indices
        pairs = closeup.pair_over_time(shifted(late), ids, boxes[view], person, matches[view])
        for n, (pair, margin) in pairs.items():
            who, box = by_frame[n + late].iloc[pair[:, 0]], where[n][pair[:, 1]]
            same = person[n][pair[:, 1]]
            about = pd.DataFrame({"detection": who["detection"].to_numpy(), "view": view})
            about = about.assign(person=np.where(same >= 0, same + count, -1), margin=margin)
            chances = seen[view].iloc[box][NUMBERS].reset_index(drop=True)
            parts.append(about.join(chances))
        count += 1 + max((int(p.max()) for p in person.values() if len(p)), default=0)
    return pd.concat(parts, ignore_index=True) if parts else nothing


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
