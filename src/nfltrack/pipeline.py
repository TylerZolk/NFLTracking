"""Run a clip through every stage, saving the slow ones so they only run once."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from nfltrack import field, track
from nfltrack.calibrate import FieldMap, Lens, follow, start, whiteness
from nfltrack.data import DATA, clip_path, truth
from nfltrack.evaluate import Alignment, Report, align, evaluate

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


def tracks(play: str, view: str = "All29", **settings) -> pd.DataFrame:
    """Smoothed position and speed for every tracked person."""
    maps, _ = field_maps(play, view)
    spf = seconds_per_frame(clip_path(play, view))
    linked = track.link(detections(play, view), maps, spf, **settings)
    return track.finish(track.rejoin(linked))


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


def score(play: str, view: str = "All29", **settings) -> tuple[Report, Alignment]:
    """Accuracy of one play against the NFL tracking."""
    predicted = tracks(play, view, **settings)
    how = align(truth(play), predicted)
    maps, _ = field_maps(play, view)
    actual = visible_truth(play, maps, how, seconds_per_frame(clip_path(play, view)))
    return evaluate(actual, how.apply(predicted)), how
