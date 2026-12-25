"""Field geometry in yards, and the mapping between image pixels and the field.

Coordinates follow the NFL tracking data: x runs 0-120 along the field (end zones are
0-10 and 110-120), y runs 0-53.33 from one sideline to the other.
"""

from __future__ import annotations

import numpy as np

LENGTH = 120.0
WIDTH = 160.0 / 3.0

# NFL hash marks sit 70 ft 9 in from each sideline.
HASH_NEAR = 70.75 / 3.0
HASH_FAR = WIDTH - HASH_NEAR

YARD_LINES = tuple(float(x) for x in range(10, 111, 5))
ROWS = {
    "sideline_near": 0.0,
    "hash_near": HASH_NEAR,
    "hash_far": HASH_FAR,
    "sideline_far": WIDTH,
}


def landmarks() -> dict[tuple[float, str], tuple[float, float]]:
    """Every point where a 5-yard line meets a sideline or hash row."""
    return {(x, row): (x, y) for x in YARD_LINES for row, y in ROWS.items()}


def project(h: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to an (N, 2) array of points."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    homogeneous = np.column_stack([points, np.ones(len(points))]) @ np.asarray(h).T
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def _normaliser(points: np.ndarray) -> np.ndarray:
    centre = points.mean(axis=0)
    spread = np.linalg.norm(points - centre, axis=1).mean()
    if spread == 0:
        raise ValueError("All points are identical, so no mapping can be fitted")
    s = np.sqrt(2) / spread
    return np.array([[s, 0, -s * centre[0]], [0, s, -s * centre[1]], [0, 0, 1]])


def fit_homography(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Least-squares homography taking `source` points to `target` points.

    Raises ValueError when the points cannot pin down a mapping: fewer than four, or
    too many on one line. Clicking four points along a single yard line is an easy
    mistake that would otherwise return a plausible-looking but meaningless result.
    """
    source = np.asarray(source, dtype=float).reshape(-1, 2)
    target = np.asarray(target, dtype=float).reshape(-1, 2)
    if len(source) != len(target):
        raise ValueError("source and target need the same number of points")
    if len(source) < 4:
        raise ValueError(f"Need at least 4 points, got {len(source)}")

    t_source, t_target = _normaliser(source), _normaliser(target)
    s, t = project(t_source, source), project(t_target, target)

    rows = []
    for (x, y), (u, v) in zip(s, t, strict=True):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, singular, vt = np.linalg.svd(np.array(rows))

    # A unique solution needs rank 8. A tiny eighth singular value means it is missing.
    if singular[7] < 1e-6 * singular[0]:
        raise ValueError("Points are too close to a single line; pick a wider spread")

    h = np.linalg.inv(t_target) @ vt[-1].reshape(3, 3) @ t_source
    return h / np.linalg.norm(h)


def on_field(points: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """Which (N, 2) field points lie in bounds, allowing `margin` yards outside."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    return (
        (points[:, 0] >= -margin)
        & (points[:, 0] <= LENGTH + margin)
        & (points[:, 1] >= -margin)
        & (points[:, 1] <= WIDTH + margin)
    )
