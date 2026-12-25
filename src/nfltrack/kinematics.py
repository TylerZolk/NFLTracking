"""Turn noisy per-frame field positions into smooth positions and speeds.

Differencing raw positions at video frame rate is useless: 0.1 yards of box jitter
between frames 1/60 s apart looks like 12 mph. A constant-velocity Kalman filter with a
backward (Rauch-Tung-Striebel) pass estimates velocity from the whole track instead, and
copes with missing frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MPH_PER_YARD_PER_SECOND = 3600.0 / 1760.0


@dataclass(frozen=True)
class SmoothTrack:
    t: np.ndarray  # (N,) seconds
    xy: np.ndarray  # (N, 2) yards
    velocity: np.ndarray  # (N, 2) yards per second

    @property
    def speed_mph(self) -> np.ndarray:
        return np.linalg.norm(self.velocity, axis=1) * MPH_PER_YARD_PER_SECOND


def smooth(
    t: np.ndarray,
    xy: np.ndarray,
    position_noise: float = 0.3,
    agility: float = 10.0,
) -> SmoothTrack:
    """Smooth one player's track.

    position_noise: typical error of a single position, in yards.
    agility: how quickly velocity may change, in (yards/s)^2 per second. Higher follows
        sharp cuts more closely but lets more jitter through.

    Both defaults are starting points, to be tuned on the development plays only.
    """
    t = np.asarray(t, dtype=float)
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    n = len(t)
    if n != len(xy):
        raise ValueError("t and xy need the same length")
    if n < 2:
        raise ValueError("Need at least 2 positions to estimate a speed")
    if not (np.isfinite(t).all() and np.isfinite(xy).all()):
        raise ValueError("Positions and times must be finite")
    if np.any(np.diff(t) <= 0):
        raise ValueError("Times must be strictly increasing")

    # x and y share one covariance because they share the same noise model, so the state
    # is a (2, 2) array: rows are position and velocity, columns are x and y.
    r = position_noise**2
    state = np.vstack([xy[0], np.zeros(2)])
    cov = np.diag([r, 100.0])  # Starting velocity unknown: 10 yards/s standard deviation.

    states, covs = np.empty((n, 2, 2)), np.empty((n, 2, 2))
    prior_states, prior_covs = np.empty((n, 2, 2)), np.empty((n, 2, 2))
    steps = np.empty((n, 2, 2))
    states[0], covs[0] = state, cov

    for k in range(1, n):
        dt = t[k] - t[k - 1]
        f = np.array([[1.0, dt], [0.0, 1.0]])
        q = agility * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
        prior, prior_cov = f @ state, f @ cov @ f.T + q

        gain = prior_cov[:, 0] / (prior_cov[0, 0] + r)
        state = prior + np.outer(gain, xy[k] - prior[0])
        cov = prior_cov - np.outer(gain, prior_cov[0])

        steps[k], prior_states[k], prior_covs[k] = f, prior, prior_cov
        states[k], covs[k] = state, cov

    for k in range(n - 2, -1, -1):
        back = covs[k] @ steps[k + 1].T @ np.linalg.inv(prior_covs[k + 1])
        states[k] = states[k] + back @ (states[k + 1] - prior_states[k + 1])

    return SmoothTrack(t=t, xy=states[:, 0].copy(), velocity=states[:, 1].copy())
