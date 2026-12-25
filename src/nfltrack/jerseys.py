"""Read jersey numbers in the closer views, and let each track vote on its own.

One picture is rarely enough: most show a shoulder, a blocker or a blur. The reader says how
sure it is, though, and over a whole play the few clear looks outweigh the rest.
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import torch

# PARSeq reads text in photographs. Pinned, because loading it runs code from its repository.
SOURCE = "baudm/parseq:1902db043c029a7e03a3818c616c06600af574be"
# Parts of a player's box that may hold the number: top, bottom, left, right. Reading several
# and averaging is much more reliable than any one of them.
PATCHES = (
    (0.15, 0.48, 0.15, 0.85),
    (0.18, 0.45, 0.20, 0.80),
    (0.20, 0.50, 0.25, 0.75),
    (0.12, 0.42, 0.20, 0.80),
    (0.20, 0.42, 0.10, 0.70),
    (0.20, 0.42, 0.30, 0.90),
)
NUMBERS = [f"n{k}" for k in range(100)]
BATCH = 96
FAINT = 0.3  # Readings less likely than this are noise, and there are a lot of them.
ENOUGH = 0.5  # Votes a number needs, where one perfectly clear look is worth 1.
MAJORITY = 0.5  # Share of a track's votes it needs.
CLOSE = 2.5  # Yards between two players for the tracker to have mixed them up.
GAIN = 2.0  # Votes that must fall into line before a track is changed.
OVERLAP = 0.3  # Seconds two pieces of one player may overlap.
SPRINT = 11.0  # Yards a second. Nobody covers ground faster than this.


def patch(image: np.ndarray, box: np.ndarray, part: tuple) -> np.ndarray:
    """One part of a player's box, at the size the reader expects."""
    x1, y1, x2, y2 = np.asarray(box, float)
    top, bottom = y1 + part[0] * (y2 - y1), y1 + part[1] * (y2 - y1)
    left, right = x1 + part[2] * (x2 - x1), x1 + part[3] * (x2 - x1)
    top, left = max(int(top), 0), max(int(left), 0)
    piece = image[top : max(int(bottom), top + 4), left : max(int(right), left + 4)]
    if piece.size == 0:
        return np.zeros((32, 128, 3), np.uint8)
    how = cv2.INTER_CUBIC if piece.shape[0] < 32 else cv2.INTER_AREA
    return cv2.resize(piece, (128, 32), interpolation=how)


def number_chances(letters: np.ndarray) -> np.ndarray:
    """Chance of each number from 0 to 99.

    `letters` is (N, places, characters), where character 0 ends the text and 1 to 10 are the
    digits. Whatever is missing from the total went to letters, or to longer text.
    """
    first, second = letters[:, 0, 1:11], letters[:, 1, 1:11]
    out = np.zeros((len(letters), 100))
    out[:, :10] = first * letters[:, 1, :1]
    pairs = first[:, :, None] * second[:, None, :] * letters[:, 2, 0][:, None, None]
    out[:, 10:] = pairs[:, 1:].reshape(len(letters), 90)
    return out


class Reader:
    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model = torch.hub.load(
            SOURCE, "parseq", pretrained=True, trust_repo=True, skip_validation=True, verbose=False
        )
        self.model = model.eval().to(self.device)

    def __call__(self, image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """Chance of each number, one row per box in a BGR picture."""
        if len(boxes) == 0:
            return np.empty((0, 100))
        pieces = np.stack([patch(image, b, part) for part in PATCHES for b in boxes])
        chances = []
        for i in range(0, len(pieces), BATCH):
            some = pieces[i : i + BATCH, ..., ::-1]
            # Always the same size: varying it makes PyTorch hoard memory for every shape.
            full = np.zeros((BATCH, *some.shape[1:]), np.uint8)
            full[: len(some)] = some
            x = torch.from_numpy(full).to(self.device).permute(0, 3, 1, 2).float()
            with torch.inference_mode(), torch.autocast(self.device):
                letters = self.model((x / 255 - 0.5) / 0.5).float().softmax(-1).cpu().numpy()
            chances.append(number_chances(letters[: len(some)]))
        return np.concatenate(chances).reshape(len(PATCHES), len(boxes), 100).mean(axis=0)


def votes(looks: pd.DataFrame) -> np.ndarray:
    """What each look is worth to each number. Squared, so a clear look outweighs many guesses."""
    chances = looks[NUMBERS].to_numpy(float)
    return np.where(chances > FAINT, chances, 0.0) ** 2


def untangle(people: pd.DataFrame, looks: pd.DataFrame) -> pd.DataFrame:
    """Use the numbers to undo swaps between teammates, which their colours cannot show.

    `people` has one row per person per frame: frame, t, track_id, team, x, y. `looks` has
    frame, track_id and NUMBERS. Returns `people` with track_id corrected and a `number`
    column, which is -1 where it is not known.
    """
    people = people.reset_index(drop=True)
    track = people["track_id"].to_numpy().copy()
    frame, t = people["frame"].to_numpy(), people["t"].to_numpy(float)
    spot = people[["x", "y"]].to_numpy(float)
    team = people["team"].to_numpy()
    worth = np.zeros((len(people), 100))
    if len(looks):
        place = people.reset_index().set_index(["frame", "track_id"])["index"]
        rows = place.reindex(pd.MultiIndex.from_frame(looks[["frame", "track_id"]])).to_numpy()
        known = ~np.isnan(rows)
        np.add.at(worth, rows[known].astype(int), votes(looks)[known])

    def members() -> dict:
        return {
            k: r[np.argsort(frame[r])] for k, r in pd.Series(track).groupby(track).indices.items()
        }

    for _ in range(100):  # Each round makes the one change that helps most.
        rows = members()
        # Votes for each number up to each moment, so any split can be judged at once.
        sofar = {k: np.cumsum(worth[r], axis=0) for k, r in rows.items()}
        voted = [k for k in rows if sofar[k][-1].max() > 0]
        best, change = GAIN, None
        for a in voted:
            whole = sofar[a][-1]
            alone = sofar[a].max(1) + (whole - sofar[a]).max(1) - whole.max()
            k = int(alone.argmax())
            # A cut leaves a loose end, so a swap that helps as much is the better story.
            if alone[k] - GAIN / 2 > best:
                best, change = alone[k] - GAIN / 2, (a, None, frame[rows[a][k]])
            for b in rows:
                if b == a or team[rows[b][0]] != team[rows[a][0]] or (b in voted and b < a):
                    continue
                _, i, j = np.intersect1d(frame[rows[a]], frame[rows[b]], return_indices=True)
                near = np.linalg.norm(spot[rows[a][i]] - spot[rows[b][j]], axis=1) < CLOSE
                if not near.any():
                    continue
                i, j = i[near], j[near]
                a1, b1 = sofar[a][i], sofar[b][j]
                a2, b2 = whole - a1, sofar[b][-1] - b1
                gain = (a1 + b2).max(1) + (b1 + a2).max(1) - whole.max() - sofar[b][-1].max()
                if gain.max() > best:
                    # Many moments are equally good. Take the one where they were closest.
                    good = np.flatnonzero(gain > gain.max() - 1e-9)
                    apart = np.linalg.norm(spot[rows[a][i]] - spot[rows[b][j]], axis=1)
                    k = good[apart[good].argmin()]
                    best, change = gain.max(), (a, b, frame[rows[a][i[k]]])
        if change is None:
            break
        a, b, when = change
        tail_a = rows[a][frame[rows[a]] > when]
        if b is None:
            track[tail_a] = track.max() + 1
        else:
            tail_b = rows[b][frame[rows[b]] > when]
            track[tail_a], track[tail_b] = b, a

    # Name the tracks, then join the pieces that carry the same number for the same team.
    rows, number = members(), np.full(len(people), -1)
    total = {k: worth[r].sum(axis=0) for k, r in rows.items()}
    kept: dict[tuple, list] = {}
    for k in sorted(rows, key=lambda k: -total[k].max()):
        r, most = rows[k], total[k].max()
        if team[r[0]] not in ("light", "dark"):
            continue
        if most < ENOUGH or most < MAJORITY * total[k].sum():
            continue
        name = (team[r[0]], int(total[k].argmax()))
        others = kept.setdefault(name, [])
        if all(_can_follow(t, spot, r, o) for o in others):
            others.append(r)
            number[r] = name[1]
            track[r] = track[others[0][0]]
    return people.assign(track_id=track, number=number)


def _can_follow(t: np.ndarray, spot: np.ndarray, a: np.ndarray, b: np.ndarray) -> bool:
    """Whether one player could have made both tracks, one after the other."""
    if t[a[0]] > t[b[0]]:
        a, b = b, a
    gap = t[b[0]] - t[a[-1]]
    away = np.linalg.norm(spot[b[0]] - spot[a[-1]])
    return gap > -OVERLAP and away < 3 + SPRINT * max(gap, 0)
