"""Draw the 2D top-down field with players on it. Colours are OpenCV BGR."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from itertools import chain
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from nfltrack import field

TURF = (62, 92, 48)
END_ZONE = (50, 74, 39)
LINE = (215, 222, 212)
TEXT = (255, 255, 255)
TEAM_COLOURS = {"light": (245, 245, 245), "dark": (150, 60, 20), "official": (60, 205, 250)}
UNKNOWN = (150, 150, 150)
MARGIN = 2.0  # Yards of turf drawn outside the lines.
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True)
class Dot:
    x: float
    y: float
    label: str = ""
    speed_mph: float | None = None
    team: str | None = None
    hidden: bool = False  # Drawn as a ring, because the position is a guess.


def to_pixels(x: float, y: float, scale: float) -> tuple[int, int]:
    """Field yards to image pixels. y is flipped so y=0 is the bottom sideline."""
    return round((x + MARGIN) * scale), round((field.WIDTH + MARGIN - y) * scale)


@lru_cache(maxsize=4)
def _blank_field(scale: float) -> np.ndarray:
    width = round((field.LENGTH + 2 * MARGIN) * scale)
    height = round((field.WIDTH + 2 * MARGIN) * scale)
    image = np.full((height, width, 3), TURF, np.uint8)

    def line(a: tuple[float, float], b: tuple[float, float], thickness: int = 1) -> None:
        cv2.line(image, to_pixels(*a, scale), to_pixels(*b, scale), LINE, thickness, cv2.LINE_AA)

    for start in (0.0, field.LENGTH - 10):
        cv2.rectangle(
            image,
            to_pixels(start, field.WIDTH, scale),
            to_pixels(start + 10, 0, scale),
            END_ZONE,
            -1,
        )
    for x in field.YARD_LINES:
        line((x, 0), (x, field.WIDTH), 2 if x in (10.0, 110.0) else 1)
    for x in range(11, 110):
        for y in (field.HASH_NEAR, field.HASH_FAR):
            line((x, y - 0.33), (x, y + 0.33))
    cv2.rectangle(
        image,
        to_pixels(0, field.WIDTH, scale),
        to_pixels(field.LENGTH, 0, scale),
        LINE,
        2,
        cv2.LINE_AA,
    )

    size = scale / 14
    for x in range(20, 101, 10):
        number = str(min(x - 10, 110 - x))
        (w, h), _ = cv2.getTextSize(number, FONT, size, 2)
        for y in (12.0, field.WIDTH - 12.0):
            px, py = to_pixels(x, y, scale)
            origin = (px - w // 2, py + h // 2)
            cv2.putText(image, number, origin, FONT, size, LINE, 2, cv2.LINE_AA)
    return image


def draw_field(dots: Iterable[Dot], scale: float = 10.0, caption: str = "") -> np.ndarray:
    """Return a BGR image of the field with one dot, label and speed per player."""
    image = _blank_field(scale).copy()
    radius = max(3, round(scale * 0.75))
    for dot in dots:
        centre = to_pixels(dot.x, dot.y, scale)
        colour = TEAM_COLOURS.get(dot.team, UNKNOWN)
        cv2.circle(image, centre, radius, colour, 2 if dot.hidden else -1, cv2.LINE_AA)
        if not dot.hidden:
            cv2.circle(image, centre, radius, (25, 25, 25), 1, cv2.LINE_AA)
        if dot.label:
            size = scale / 28
            (w, h), _ = cv2.getTextSize(dot.label, FONT, size, 1)
            origin = (centre[0] - w // 2, centre[1] + h // 2)
            ink = TEXT if dot.team == "dark" or dot.hidden else (20, 20, 20)
            cv2.putText(image, dot.label, origin, FONT, size, ink, 1, cv2.LINE_AA)
        if dot.speed_mph is not None:
            origin = (centre[0] + radius + 2, centre[1] - radius // 2)
            text = f"{dot.speed_mph:.0f}"
            cv2.putText(image, text, origin, FONT, scale / 25, TEXT, 1, cv2.LINE_AA)
    if caption:
        origin = (round(scale), round(scale * 1.4))
        cv2.putText(image, caption, origin, FONT, scale / 20, TEXT, 1, cv2.LINE_AA)
    return image


def write_video(path: Path, frames: Iterable[np.ndarray], fps: float) -> None:
    """Save BGR frames as an H.264 MP4 that browsers and phones can play."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is not on PATH. Open a new terminal, or install it with winget")
    frames = iter(frames)
    first = next(frames)
    height, width = first.shape[:2]
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24"]
    command += ["-s", f"{width}x{height}", "-r", f"{fps:.5f}", "-i", "-", "-an"]
    command += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p"]
    with subprocess.Popen([*command, str(path)], stdin=subprocess.PIPE) as process:
        for image in chain([first], frames):
            process.stdin.write(np.ascontiguousarray(image).tobytes())
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f"ffmpeg failed while writing {path}")


def play_frames(
    images: Iterable[tuple[int, np.ndarray]], tracks: pd.DataFrame, fps: float, title: str
) -> Iterator[np.ndarray]:
    """The clip with boxes on top, and the 2D field underneath, for each frame.

    The camera flown over the field is left out. Only players get a speed, and a jersey
    number if it could be read. Players hidden for a moment are drawn as rings.
    """
    tracks = tracks[tracks["team"] != "camera"]
    width = 1280
    scale = width / (field.LENGTH + 2 * MARGIN)
    by_frame = dict(tuple(tracks.groupby("frame")))
    for number, image in images:
        now = by_frame.get(number, tracks.iloc[:0])
        ratio = width / image.shape[1]
        top = cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        dots = []
        for row in now.itertuples():
            if not row.hidden:
                a = (round(row.x1 * ratio), round(row.y1 * ratio))
                b = (round(row.x2 * ratio), round(row.y2 * ratio))
                cv2.rectangle(top, a, b, TEAM_COLOURS.get(row.team, UNKNOWN), 1, cv2.LINE_AA)
            player = row.team in ("light", "dark")
            label, speed = (f"{row.number}" if row.number >= 0 else "", row.speed_mph)
            if not player:
                label, speed = "", None
            dots.append(Dot(row.x, row.y, label, speed, row.team, row.hidden))
        caption = f"{title}   {number / fps:4.1f} s   dots: jersey number, mph"
        bottom = draw_field(dots, scale, caption)
        both = np.vstack([top, bottom])
        yield both[: both.shape[0] // 2 * 2, : both.shape[1] // 2 * 2]  # H.264 needs even sizes.
