"""A small window for marking known field points on one frame."""

from __future__ import annotations

import json
from dataclasses import dataclass
from dataclasses import field as dataclass_field

import cv2
import numpy as np

from nfltrack import field
from nfltrack.calibrate import draw_lines, start, whiteness
from nfltrack.data import clip_path, snap_seconds
from nfltrack.pipeline import STRIDE, clicks_path, full_size, seconds_per_frame

WINDOW = "nfltrack calibrate"
ENTER, BACKSPACE, ESCAPE = 13, 8, 27


def yard_to_x(number: int, side: str) -> float:
    """Painted yard number and picture side ('l' or 'r') to a field x coordinate."""
    if number not in range(0, 51, 5):
        raise ValueError("Yard lines run from 0 (goal line) to 50, in fives")
    return 10.0 + number if side == "l" or number == 50 else 110.0 - number


@dataclass
class Session:
    """What has been clicked so far. Kept apart from the window so it can be tested."""

    points: list[dict] = dataclass_field(default_factory=list)
    pending: tuple[int, int] | None = None
    typed: str = ""
    side: str = ""
    message: str = "Click where a yard line meets a sideline"

    def click(self, u: int, v: int) -> None:
        self.pending, self.typed, self.side = (u, v), "", ""
        self.message = "Type the yard number (0 = goal line), then L or R for its side"

    def key(self, code: int) -> None:
        char = chr(code).lower() if 0 <= code < 256 else ""
        if code == BACKSPACE:
            if self.pending:
                self.pending, self.message = None, "Cancelled. Click another point"
            elif self.points:
                self.points.pop()
                self.message = "Removed the last point"
        elif self.pending is None:
            return
        elif char.isdigit() and not self.side:
            self.typed = (self.typed + char)[-2:]
            self.message = f"Yard {self.typed}: now L or R for the left or right half"
        elif char in ("l", "r") and self.typed:
            try:
                yard_to_x(int(self.typed), char)
            except ValueError as problem:
                self.message, self.typed = str(problem), ""
                return
            self.side = char
            self.message = "N for the near sideline (bottom), F for the far one (top)"
        elif char in ("n", "f") and self.side:
            row = "sideline_near" if char == "n" else "sideline_far"
            x = yard_to_x(int(self.typed), self.side)
            u, v = self.pending
            self.points.append({"x": x, "row": row, "u": u, "v": v})
            self.pending = None
            need = max(0, 4 - len(self.points))
            self.message = f"Saved. {need} more needed" if need else "Enter to check, or add more"


def _paint(image: np.ndarray, session: Session) -> np.ndarray:
    out = image.copy()
    for p in session.points:
        cv2.drawMarker(out, (p["u"], p["v"]), (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
    if session.pending:
        cv2.drawMarker(out, session.pending, (0, 128, 255), cv2.MARKER_CROSS, 24, 2)
    cv2.rectangle(out, (0, 0), (out.shape[1], 44), (0, 0, 0), -1)
    text = f"{len(session.points)} points | {session.message} | Backspace undo, Esc quit"
    cv2.putText(out, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return out


def calibrate(play: str, view: str = "All29") -> bool:
    """Open the window for one clip. Returns True if a mapping was saved."""
    path = clip_path(play, view)
    frame = round(snap_seconds(play) / seconds_per_frame(path) / STRIDE) * STRIDE
    video = cv2.VideoCapture(str(path))
    video.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, image = video.read()
    video.release()
    if not ok:
        raise FileNotFoundError(f"Cannot read frame {frame} of {path}")
    image = full_size(image)

    session = Session()
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1600, 900)
    cv2.setMouseCallback(
        WINDOW, lambda e, u, v, *_: session.click(u, v) if e == cv2.EVENT_LBUTTONDOWN else None
    )
    try:
        while True:
            cv2.imshow(WINDOW, _paint(image, session))
            code = cv2.waitKey(30)
            if code == ESCAPE or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return False
            if code != ENTER or session.pending or len(session.points) < 4:
                session.key(code)
                continue
            try:
                known = np.array([(p["x"], field.ROWS[p["row"]]) for p in session.points])
                spots = np.array([(p["u"], p["v"]) for p in session.points], float)
                fit = start(whiteness(image), known, spots)
            except ValueError as problem:
                session.message = str(problem)
                continue
            verdict = "Good fit" if fit.ok else "Poor fit, check your yard numbers"
            preview = draw_lines(image, fit.map)
            note = f"{verdict} ({fit.error_px:.1f} px). S to save, any other key to go back"
            cv2.rectangle(preview, (0, 0), (preview.shape[1], 44), (0, 0, 0), -1)
            cv2.putText(preview, note, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,) * 3, 2)
            cv2.imshow(WINDOW, preview)
            if chr(cv2.waitKey(0) & 0xFF).lower() == "s" and fit.ok:
                target = clicks_path(play, view)
                target.parent.mkdir(parents=True, exist_ok=True)
                body = json.dumps({"frame": frame, "clicks": session.points}, indent=1)
                target.write_text(body + "\n", newline="\n")
                return True
            session.message = "Add or undo points, then press Enter again"
    finally:
        cv2.destroyAllWindows()
