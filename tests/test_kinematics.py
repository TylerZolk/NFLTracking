import numpy as np
import pytest

from nfltrack.kinematics import MPH_PER_YARD_PER_SECOND, smooth

FPS = 59.94


def runner(mph: float, seconds: float = 6.0, jitter: float = 0.0, seed: int = 0):
    t = np.arange(int(seconds * FPS)) / FPS
    direction = np.array([0.8, 0.6])
    xy = np.array([20.0, 10.0]) + np.outer(t * mph / MPH_PER_YARD_PER_SECOND, direction)
    return t, xy + np.random.default_rng(seed).normal(0, jitter, xy.shape)


def test_unit_conversion():
    assert MPH_PER_YARD_PER_SECOND == pytest.approx(2.04545, abs=1e-4)


@pytest.mark.parametrize("seed", range(5))
def test_constant_speed_with_jitter(seed):
    t, xy = runner(15.0, jitter=0.15, seed=seed)
    error = np.abs(smooth(t, xy).speed_mph - 15.0)
    middle = (t > 0.5) & (t < t[-1] - 0.5)
    assert np.median(error) < 0.5
    assert np.quantile(error[middle], 0.95) < 1.5


def test_beats_plain_differencing():
    t, xy = runner(15.0, jitter=0.15)
    raw = np.linalg.norm(np.diff(xy, axis=0), axis=1) * FPS * MPH_PER_YARD_PER_SECOND
    smoothed = smooth(t, xy).speed_mph
    assert np.median(np.abs(smoothed - 15)) < np.median(np.abs(raw - 15)) / 10


def test_survives_missing_frames():
    t, xy = runner(15.0, jitter=0.1)
    keep = (t < 2.0) | (t > 2.5)
    speed = smooth(t[keep], xy[keep]).speed_mph
    assert np.median(np.abs(speed - 15)) < 0.5


def test_follows_a_hard_stop():
    t = np.arange(int(4 * FPS)) / FPS
    speed = np.clip(9.0 - 7.0 * np.clip(t - 2.0, 0, None), 0, None)  # yards/s
    xy = np.column_stack([np.cumsum(speed) / FPS, np.full_like(t, 20.0)])
    xy += np.random.default_rng(0).normal(0, 0.15, xy.shape)
    error = np.abs(smooth(t, xy).speed_mph - speed * MPH_PER_YARD_PER_SECOND)
    assert np.median(error) < 1.0
    assert error[(t > 1.8) & (t < 3.6)].max() < 4.0


@pytest.mark.parametrize(
    "t, xy",
    [
        ([0.0], [[1, 1]]),
        ([0.0, 0.0], [[1, 1], [2, 2]]),
        ([0.0, 1.0], [[1, 1], [np.nan, 2]]),
    ],
)
def test_rejects_unusable_tracks(t, xy):
    with pytest.raises(ValueError):
        smooth(t, xy)
