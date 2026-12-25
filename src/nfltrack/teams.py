"""Sort tracked people into two teams, officials and others, and undo swapped tracks.

Nothing is known in advance about either team's colours. Players in one clip are split
into the two groups that differ most, and the brighter jerseys are called "light". NFL
teams wear contrasting jerseys, so that split is there to be found.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nfltrack import field
from nfltrack.appearance import BOX, COLOURS, KINDS

TEAMS = ("light", "dark")
GROUPS = (*TEAMS, *KINDS[1:])
BRIGHTNESS = 0.5  # Shadows change brightness more than hue, so it counts for less.
CHUNK_SECONDS = 0.5
EDGE_YARDS = 1.5  # Team colours are learnt from people at least this far inside the field.
SURE = 0.8  # How certain an official must be to teach us how this game's officials look.
STRAY_COST = 3.0  # Evidence against someone being staff when they are well inside the field.
WORST = -4.0  # Log probability floor, so no single frame can decide anything.
# Evidence needed before a track is cut in two: about a quarter of a second of clear frames.
SWITCH_COST = 25.0


def clearness(people: pd.DataFrame) -> np.ndarray:
    """Share of each box not hidden by someone standing nearer the camera."""
    out = np.ones(len(people))
    boxes = people[BOX].to_numpy(float)
    for rows in people.groupby("frame").indices.values():
        b = boxes[rows]
        width = np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0])
        height = np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1])
        shared = np.clip(width, 0, None) * np.clip(height, 0, None)
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        in_front = b[None, :, 3] > b[:, None, 3]
        hidden = (shared * in_front).max(axis=1) / np.maximum(area, 1)
        out[rows] = np.clip(1 - hidden, 0, 1)
    return out


def _two_groups(x: np.ndarray, weight: np.ndarray, tries: int = 30) -> np.ndarray:
    """Weighted k-means with two groups, keeping the best of several fixed starts."""
    rng = np.random.default_rng(0)
    best, best_cost = np.zeros(len(x), int), np.inf
    for _ in range(tries):
        centres = x[rng.choice(len(x), 2, replace=False)]
        for _ in range(30):
            distance = ((x[:, None] - centres[None]) ** 2).sum(axis=2)
            group = distance.argmin(axis=1)
            if len(np.unique(group)) < 2:
                break
            centres = np.array(
                [np.average(x[group == k], axis=0, weights=weight[group == k]) for k in (0, 1)]
            )
        cost = (distance.min(axis=1) * weight).sum()
        if len(np.unique(group)) == 2 and cost < best_cost:
            best, best_cost = group, cost
    return best


def _inside(people: pd.DataFrame) -> np.ndarray:
    return people["y"].between(EDGE_YARDS, field.WIDTH - EDGE_YARDS).to_numpy()


def _learn_groups(people: pd.DataFrame, x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """A first guess at who is who, for clear cases only: 0 light, 1 dark, 2 official, or -1.

    Works on half a second at a time, which is steadier than single frames and shorter
    than the time between most swaps.
    """
    chunk = people["track_id"].astype(str) + "_" + (people["t"] // CHUNK_SECONDS).astype(str)
    codes, _ = pd.factorize(chunk)
    size = np.bincount(codes)
    typical = pd.DataFrame(x).groupby(codes).median().to_numpy()

    def share(values: np.ndarray) -> np.ndarray:
        return np.bincount(codes, weights=values * weight) / size

    group = np.full(len(size), -1)
    group[share(people["official"].to_numpy(float)) > SURE] = 2
    # Staff and substitutes crowd the sidelines, and would pass for a team of their own.
    players = share(people["player"].to_numpy(float) * _inside(people))
    usable = players > 0.4
    if usable.sum() < 4:
        return np.full(len(people), -1)
    split = _two_groups(typical[usable], players[usable] * size[usable])
    bright = typical[usable][:, COLOURS.index("body_l")]
    if bright[split == 0].mean() < bright[split == 1].mean():
        split = 1 - split
    group[usable] = split
    return group[codes]


def colour_evidence(people: pd.DataFrame, clear: np.ndarray) -> np.ndarray:
    """Per row, log probability of light, dark and official, judged by this clip's colours."""
    unknown = np.full((len(people), 3), -np.log(3))
    scale = np.where([c.endswith(("_l", "_spread")) for c in COLOURS], BRIGHTNESS, 1.0)
    x = people[COLOURS].to_numpy(float) * scale
    group = _learn_groups(people, x, clear)
    sure = (group >= 0) & (clear > 0.5)
    present = [k for k in range(3) if (sure & (group == k)).sum() >= 30]
    if not {0, 1} <= set(present):
        return unknown
    means = np.array([np.average(x[sure & (group == k)], axis=0) for k in present])
    left_over = x[sure & np.isin(group, present)]
    left_over = left_over - means[np.searchsorted(present, group[sure & np.isin(group, present)])]
    spread = np.linalg.inv(np.cov(left_over.T) + np.eye(x.shape[1]))
    fit = x @ spread @ means.T - 0.5 * np.sum(means @ spread * means, axis=1)
    out = unknown.copy()
    out[:, present] = fit - np.logaddexp.reduce(fit, axis=1, keepdims=True)
    return np.maximum(out, WORST)


def _steadiest(evidence: np.ndarray, cost: float) -> np.ndarray:
    """The best group for every step, paying `cost` for each change (Viterbi)."""
    n, k = evidence.shape
    total, came_from = evidence[0].copy(), np.zeros((n, k), int)
    for i in range(1, n):
        jump = total.max() - cost
        came_from[i] = np.where(total >= jump, np.arange(k), total.argmax())
        total = np.maximum(total, jump) + evidence[i]
    path = np.empty(n, int)
    path[-1] = total.argmax()
    for i in range(n - 1, 0, -1):
        path[i - 1] = came_from[i, path[i]]
    return path


def evidence(people: pd.DataFrame) -> np.ndarray:
    """Per row, log probability of each of GROUPS, counting hidden people for less.

    Needs the columns from `track.link`, plus COLOURS and a probability for each of KINDS.
    """
    clear = clearness(people)
    shade = colour_evidence(people, clear)
    kind = np.log(people[list(KINDS)].to_numpy(float) + np.exp(WORST))
    # There is only one camera, so in each frame only the likeliest candidate can be it.
    camera = people.groupby("frame")["camera"]
    kind[people["camera"] < camera.transform("max"), KINDS.index("camera")] = WORST
    # Coaches and substitutes are not allowed on the field during a play.
    kind[:, KINDS.index("other")] -= np.where(_inside(people), STRAY_COST, 0.0)
    # In the order of GROUPS. The camera and staff have no colours of their own to match, so
    # they are judged on kind alone.
    out = np.column_stack([kind[:, :1] + shade[:, :2], kind[:, 1] + shade[:, 2], kind[:, 2:]])
    return out * clear[:, None]


def sort_people(people: pd.DataFrame, switch_cost: float = SWITCH_COST) -> pd.DataFrame:
    """Add a `team` column (one of GROUPS), cutting tracks that jump between groups.

    Needs the same columns as `evidence`.
    """
    if people.empty:
        return people.assign(team=pd.Series(dtype=object))
    people = people.sort_values(["track_id", "t"], ignore_index=True)
    likely = evidence(people)
    team, piece = np.empty(len(people), object), np.empty(len(people), int)
    pieces = 0
    for rows in people.groupby("track_id").indices.values():
        path = _steadiest(likely[rows], switch_cost)
        team[rows] = np.array(GROUPS, object)[path]
        piece[rows] = pieces + np.concatenate([[0], np.cumsum(path[1:] != path[:-1])])
        pieces = piece[rows[-1]] + 1
    return people.assign(team=team, track_id=piece)
