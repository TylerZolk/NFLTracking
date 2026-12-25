"""Tell players, officials and everyone else apart by how they look.

Officials dress the same at every game, so a small classifier learns them from boxes
labelled by hand in configs/people. Team colours change with every game, so those are
measured here but only given a meaning, one clip at a time, in `teams.py`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

KINDS = ("player", "official", "camera", "other")  # "camera" is the one flown on cables.
PEOPLE = Path(__file__).resolve().parents[2] / "configs" / "people"
CROP = (64, 128)  # Width and height each person is resized to.
BANDS = ((0.0, 0.2), (0.18, 0.52), (0.52, 0.85))  # Helmet, jersey and legs, from the top down.
COLOURS = [f"{part}_{c}" for part in ("head", "body", "legs") for c in ("l", "a", "b", "spread")]
BOX = ["x1", "y1", "x2", "y2"]


def cut(image: np.ndarray, boxes: np.ndarray) -> list[np.ndarray]:
    """The picture inside each box, at one common size."""
    height, width = image.shape[:2]
    out = []
    for x1, y1, x2, y2 in np.round(np.asarray(boxes, float).reshape(-1, 4)).astype(int):
        left, top = np.clip(x1, 0, width - 2), np.clip(y1, 0, height - 2)
        right, bottom = np.clip(x2, left + 2, width), np.clip(y2, top + 2, height)
        out.append(cv2.resize(image[top:bottom, left:right], CROP, interpolation=cv2.INTER_LINEAR))
    return out


def colours(crop: np.ndarray) -> np.ndarray:
    """Average colour of the helmet, jersey and legs, leaving out the turf behind them."""
    lab = cv2.cvtColor(cv2.resize(crop, (16, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB)
    lab = lab.astype(float)
    # The box edges are mostly background, whether that is grass or a painted end zone.
    behind = np.median(np.concatenate([lab[:, 0], lab[:, -1]]), axis=0)
    out = []
    for top, bottom in BANDS:
        part = lab[round(top * 32) : round(bottom * 32), 3:13].reshape(-1, 3)
        person = np.linalg.norm((part - behind) * [0.5, 1, 1], axis=1) > 12
        if person.sum() > 5:
            part = part[person]
        out += [*part.mean(axis=0), part[:, 0].std()]
    return np.array(out)


class Eyes:
    """Turns crops into numbers with the early layers of an ImageNet network."""

    def __init__(self) -> None:
        from torchvision.models import ResNet18_Weights, resnet18  # Slow import.

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        whole = resnet18(weights=ResNet18_Weights.DEFAULT)
        # Four rows are kept, so a striped shirt over black trousers stays recognisable.
        self.net = torch.nn.Sequential(
            *list(whole.children())[:7], torch.nn.AdaptiveAvgPool2d((4, 1)), torch.nn.Flatten()
        )
        self.net.eval().to(self.device)

    def __call__(self, crops: list[np.ndarray], batch: int = 256) -> np.ndarray:
        if not crops:
            return np.empty((0, 1024), np.float32)
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)[:, None, None]
        spread = torch.tensor([0.229, 0.224, 0.225], device=self.device)[:, None, None]
        out = []
        with torch.inference_mode():
            for i in range(0, len(crops), batch):
                rgb = np.stack(crops[i : i + batch])[..., ::-1].copy()
                x = torch.from_numpy(rgb).to(self.device).permute(0, 3, 1, 2).float() / 255
                out.append(self.net((x - mean) / spread).cpu().numpy())
        return np.concatenate(out)


@dataclass(frozen=True)
class KindModel:
    """A linear classifier on top of `Eyes`."""

    mean: np.ndarray
    spread: np.ndarray
    weights: np.ndarray
    bias: np.ndarray

    def __call__(self, features: np.ndarray) -> np.ndarray:
        """Probability of each of KINDS, one row per person."""
        z = (features - self.mean) / self.spread @ self.weights + self.bias
        p = np.exp(z - z.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)


def fit_kinds(features: np.ndarray, kinds: np.ndarray, decay: float = 0.01) -> KindModel:
    """Learn KINDS from labelled people. `kinds` holds positions in KINDS."""
    mean = features.mean(axis=0)
    # Dividing by the feature count too keeps `decay` meaning the same for any network.
    spread = (features.std(axis=0) + 1e-3) * np.sqrt(features.shape[1] / 100)
    x = torch.tensor((features - mean) / spread, dtype=torch.float64)
    y = torch.tensor(np.asarray(kinds), dtype=torch.long)
    # There are far more players than officials; this stops the rare kinds being ignored.
    weight = 1 / torch.bincount(y, minlength=len(KINDS)).clamp(min=1).sqrt()[y]
    weights = torch.zeros(x.shape[1], len(KINDS), dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(len(KINDS), dtype=torch.float64, requires_grad=True)
    optimiser = torch.optim.LBFGS([weights, bias], max_iter=100, line_search_fn="strong_wolfe")

    def loss() -> torch.Tensor:
        optimiser.zero_grad()
        each = torch.nn.functional.cross_entropy(x @ weights + bias, y, reduction="none")
        total = (each * weight).sum() / weight.sum() + decay * (weights**2).sum()
        total.backward()
        return total

    optimiser.step(loss)
    return KindModel(mean, spread, weights.detach().numpy(), bias.detach().numpy())


def labelled_plays(folder: Path = PEOPLE) -> list[str]:
    return sorted(p.stem for p in folder.glob("*.csv"))


def labels(play: str, folder: Path = PEOPLE) -> pd.DataFrame:
    """Boxes labelled by hand: frame, x1, y1, x2, y2, kind."""
    return pd.read_csv(folder / f"{play}.csv")


def describe(
    frames: Iterable[tuple[int, np.ndarray]], boxes: pd.DataFrame, eyes: Eyes
) -> tuple[np.ndarray, np.ndarray]:
    """Network features and COLOURS for every row of `boxes`, in the same order."""
    places = {frame: np.asarray(i) for frame, i in boxes.groupby("frame").indices.items()}
    spots = boxes[BOX].to_numpy(float)
    features = np.zeros((len(boxes), 1024), np.float32)
    shades = np.zeros((len(boxes), len(COLOURS)), np.float32)
    for frame, image in frames:
        rows = places.get(frame)
        if rows is None:
            continue
        crops = cut(image, spots[rows])
        features[rows] = eyes(crops)
        shades[rows] = [colours(c) for c in crops]
    return features, shades
