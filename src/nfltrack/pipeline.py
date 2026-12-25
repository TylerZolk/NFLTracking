"""Run a clip through every stage, saving the slow ones so they only run once."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from nfltrack import appearance, field, teams, track
from nfltrack.calibrate import FieldMap, Lens, follow, start, whiteness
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
    """Smoothed position, speed and team for every tracked person."""
    maps, _ = field_maps(play, view)
    spf = seconds_per_frame(clip_path(play, view))
    linked = track.link(detections(play, view), maps, spf, **settings)
    people = teams.sort_people(linked.join(looks(play, view), on="detection"))
    people = people.drop(columns=["detection", *appearance.KINDS, *appearance.COLOURS])
    return track.finish(track.rejoin(people))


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
