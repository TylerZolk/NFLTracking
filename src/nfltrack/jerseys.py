"""Read jersey numbers in the closer views, and turn each look into votes.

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
ENOUGH = 0.5  # Votes a number needs to be considered, where one perfectly clear look is worth 1.
# A lone digit is often half of a number seen from the side, so it counts for less.
LONE = {"Endzone": 0.7, "Sideline": 0.35}
HALF = 0.5  # What a lone digit is worth to the numbers that contain it.
# To be shown, a number must beat the next best by this many votes. On the development plays
# that makes 90% of them right. Showing every guess would name more players, but 85% right.
LEAD = 1.5
CLEAR_MATCH = 0.35  # Body heights by which a look must fit its player better than anyone else.
_CONTAINS = np.array([[k > 9 and d in divmod(k, 10) for k in range(100)] for d in range(10)], float)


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
    """What each look is worth to each number.

    Squared, so a clear look outweighs many guesses. `margin` says how clear it is whose
    jersey this is: the number of someone standing behind must not count.
    """
    chances = looks[NUMBERS].to_numpy(float)
    out = np.where(chances > FAINT, chances, 0.0) ** 2
    out[:, :10] *= looks["view"].map(LONE).to_numpy(float)[:, None]
    return out * np.clip(looks["margin"].to_numpy(float) / CLEAR_MATCH, 0, 1)[:, None]


def support(votes: np.ndarray) -> np.ndarray:
    """Votes for each number, plus some of those for either of its digits alone."""
    return votes + HALF * votes[:, :10] @ _CONTAINS
