"""Link detections into one track per player, in yards."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from scipy.optimize import linear_sum_assignment
from trackers import BoTSORTTracker

from nfltrack import field
from nfltrack.calibrate import FieldMap
from nfltrack.kinematics import smooth

SIDELINE_MARGIN = 0.7  # Yards. Staff stand in the white border just beyond this.
MIN_SECONDS = 0.5  # Shorter tracks are noise.
JOIN_SECONDS = 2.5  # Longest disappearance to bridge.
JOIN_OVERLAP = 0.3  # Seconds two pieces of one player may overlap, after a swap is undone.
JOIN_YARDS = 3.5  # How far from its predicted spot a player may reappear.


def feet(boxes: np.ndarray) -> np.ndarray:
    """Where each person touches the ground: the bottom centre of their box."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])


def pixel_motion(before: FieldMap, after: FieldMap) -> np.ndarray:
    """2x3 affine taking field pixels in one frame to the next, as the tracker expects."""
    x, y = np.meshgrid(np.linspace(0, field.LENGTH, 13), np.linspace(0, field.WIDTH, 6))
    grid = np.column_stack([x.ravel(), y.ravel()])
    p, q = before.to_image(grid), after.to_image(grid)
    size = np.array([before.lens.width, before.lens.height])
    seen = ((p >= 0) & (p < size) & (q >= 0) & (q < size)).all(axis=1)
    if seen.sum() < 6:
        return np.eye(2, 3)
    affine, _ = cv2.estimateAffine2D(p[seen], q[seen], method=cv2.LMEDS)
    return np.eye(2, 3) if affine is None else affine


def link(
    detections: pd.DataFrame, maps: dict[int, FieldMap], seconds_per_frame: float, **settings
) -> pd.DataFrame:
    """Run the tracker. Needs columns frame, x1, y1, x2, y2, confidence.

    Returns the tracked rows with t, track_id, field position x, y, and `detection`, the
    position of the box in `detections`.
    """
    frames = sorted(maps)
    step = frames[1] - frames[0]
    options = {
        "frame_rate": 1 / (seconds_per_frame * step),
        # Tuned on the five development plays. The library's stricter defaults drop about
        # one visible player in six, because small players get low detector confidence.
        "lost_track_buffer": 30,
        "track_activation_threshold": 0.25,
        "high_conf_det_threshold": 0.3,
        "minimum_consecutive_frames": 4,
        "minimum_iou_threshold_first_assoc": 0.1,
        "minimum_iou_threshold_second_assoc": 0.2,
        "enable_cmc": False,  # Camera motion comes from the field mapping instead.
        **settings,
    }
    tracker = BoTSORTTracker(**options)
    by_frame = dict(tuple(detections.groupby("frame")))
    places = detections.groupby("frame").indices
    rows = []
    for k, frame in enumerate(frames):
        now = by_frame.get(frame)
        if now is not None:
            boxes = now[["x1", "y1", "x2", "y2"]].to_numpy(float)
            spots = maps[frame].to_field(feet(boxes))
            keep = field.on_field(spots, SIDELINE_MARGIN)
            boxes, spots, source = boxes[keep], spots[keep], places[frame][keep]
            confidence = now["confidence"].to_numpy(float)[keep]
        else:
            boxes, spots, confidence = np.empty((0, 4)), np.empty((0, 2)), np.empty(0)
            source = np.empty(0, int)
        found = sv.Detections(
            xyxy=boxes.astype(np.float32),
            confidence=confidence.astype(np.float32),
            class_id=np.zeros(len(boxes), int),
            data={"spot": spots, "source": source},
        )
        motion = pixel_motion(maps[frames[k - 1]], maps[frame]) if k else None
        out = tracker.update(found, cmc_transform=motion)
        for box, track_id, spot, place in zip(
            out.xyxy, out.tracker_id, out.data["spot"], out.data["source"], strict=True
        ):
            if track_id >= 0:
                t = frame * seconds_per_frame
                rows.append((frame, t, int(track_id), *spot, *box, int(place)))
    columns = ["frame", "t", "track_id", "x", "y", "x1", "y1", "x2", "y2", "detection"]
    return pd.DataFrame(rows, columns=columns)


def rejoin(tracks: pd.DataFrame) -> pd.DataFrame:
    """Give the same id to a track that ends and one that starts where it was heading.

    Works in yards, where a player's motion is unaffected by the camera. When teams are
    known, only people of the same team are joined.
    """
    ends, starts, teams = [], [], []
    for track_id, g in tracks.groupby("track_id"):
        if len(g) < 5:
            continue
        s = smooth(g["t"].to_numpy(), g[["x", "y"]].to_numpy())
        starts.append((track_id, s.t[0], *s.xy[0], *s.velocity[0]))
        ends.append((track_id, s.t[-1], *s.xy[-1], *s.velocity[-1]))
        teams.append(g["team"].iloc[0] if "team" in g else "")
    if len(ends) < 2:
        return tracks
    e, s = np.array(ends), np.array(starts)
    gap = s[None, :, 1] - e[:, None, 1]
    # Meet in the middle: run the old track forward and the new one backward. Velocity is
    # damped because players rarely hold a straight line while hidden in traffic.
    reach = np.clip(gap, 0, None)[..., None] / 2 * 0.7
    miss = np.linalg.norm(
        (e[:, None, 2:4] + e[:, None, 4:6] * reach) - (s[None, :, 2:4] - s[None, :, 4:6] * reach),
        axis=2,
    )
    possible = (gap > -JOIN_OVERLAP) & (gap <= JOIN_SECONDS) & (miss <= JOIN_YARDS)
    # Only a later track can carry on from an earlier one. Without this, two brief tracks that
    # overlap could each follow the other.
    possible &= s[None, :, 1] > s[:, None, 1]
    possible &= np.array(teams)[:, None] == np.array(teams)[None]
    cost = np.where(possible, miss + np.abs(gap), 1e6)
    same = {}
    for a, b in zip(*linear_sum_assignment(cost), strict=True):
        if possible[a, b]:
            same[int(s[b, 0])] = int(e[a, 0])

    def root(track_id: int) -> int:
        while track_id in same:
            track_id = same[track_id]
        return track_id

    return tracks.assign(track_id=tracks["track_id"].map(root))


def finish(tracks: pd.DataFrame) -> pd.DataFrame:
    """Drop brief tracks, then replace raw positions with smoothed ones and add speed."""
    parts = []
    for _, g in tracks.groupby("track_id"):
        g = g.sort_values("t").drop_duplicates("t")
        if g["t"].iloc[-1] - g["t"].iloc[0] < MIN_SECONDS:
            continue
        s = smooth(g["t"].to_numpy(), g[["x", "y"]].to_numpy())
        parts.append(g.assign(x=s.xy[:, 0], y=s.xy[:, 1], speed_mph=s.speed_mph))
    if not parts:
        return tracks.iloc[:0].assign(speed_mph=[])
    return pd.concat(parts, ignore_index=True)
