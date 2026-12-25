"""Find people on the field with a pretrained detector, one tile of the frame at a time.

Players in the wide view are about 40 pixels tall. Shrinking a whole frame to the
detector's input size loses many of them, so the field is covered with overlapping tiles.
"""

from __future__ import annotations

import logging

import numpy as np
import supervision as sv
import torch

from nfltrack import field
from nfltrack.calibrate import FieldMap

PERSON = 1  # COCO class id.
TILE = (560, 420)  # Width and height in pixels.
OVERLAP = 100  # Must exceed a player's size, so everyone is whole in at least one tile.
MIN_CONFIDENCE = 0.1  # Kept low; the tracker decides what to trust.
MERGE_IOU = 0.65


def field_box(view: FieldMap, margin: float = 3.0) -> tuple[int, int, int, int]:
    """Image rectangle (left, top, right, bottom) covering the visible field."""
    x = np.linspace(-margin, field.LENGTH + margin, 60)
    y = np.linspace(-margin, field.WIDTH + margin, 30)
    grid = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    depth = np.column_stack([grid, np.ones(len(grid))]) @ view.h[2]
    middle = view.h[2] @ [field.LENGTH / 2, field.WIDTH / 2, 1.0]
    p = view.to_image(grid[depth * np.sign(middle) > 1e-9])
    width, height = view.lens.width, view.lens.height
    seen = p[(p[:, 0] >= 0) & (p[:, 0] < width) & (p[:, 1] >= 0) & (p[:, 1] < height)]
    if len(seen) == 0:
        return 0, 0, width, height
    left, top = np.floor(seen.min(axis=0)).astype(int) - 60  # Room for a standing player.
    right, bottom = np.ceil(seen.max(axis=0)).astype(int) + 20
    return max(left, 0), max(top, 0), min(right, width), min(bottom, height)


def tile_starts(low: int, high: int, size: int) -> list[int]:
    """Evenly spaced tile positions covering low..high with at least OVERLAP shared."""
    span = high - low
    if span <= size:
        return [low]
    count = int(np.ceil((span - OVERLAP) / (size - OVERLAP)))
    return np.linspace(low, high - size, count).round().astype(int).tolist()


class Detector:
    def __init__(self) -> None:
        from rfdetr import RFDETRMedium  # Slow import, so only when needed.

        logging.getLogger("rf-detr").setLevel(logging.ERROR)
        self.model = RFDETRMedium().inference(compile=False, dtype=torch.float16)

    def __call__(self, frame_rgb: np.ndarray, box: tuple[int, int, int, int]) -> sv.Detections:
        """People inside `box`, as boxes in full-frame pixels."""
        height, width = frame_rgb.shape[:2]
        tw, th = min(TILE[0], width), min(TILE[1], height)
        left, top, right, bottom = box
        # A field region smaller than one tile still needs the tile to fit in the frame.
        lefts = tile_starts(min(left, width - tw), max(right, min(left, width - tw) + tw), tw)
        tops = tile_starts(min(top, height - th), max(bottom, min(top, height - th) + th), th)
        spots = [(x, y) for y in tops for x in lefts]
        crops = [np.ascontiguousarray(frame_rgb[y : y + th, x : x + tw]) for x, y in spots]
        results = self.model.predict(crops, threshold=MIN_CONFIDENCE, include_source_image=False)

        parts = []
        for (x, y), found in zip(spots, results, strict=True):
            b, keep = found.xyxy, found.class_id == PERSON
            # Drop boxes cut by a tile edge: the neighbouring tile sees the whole person.
            keep &= ~((b[:, 0] < 2) & (x > 0)) & ~((b[:, 2] > tw - 2) & (x + tw < width))
            keep &= ~((b[:, 1] < 2) & (y > 0)) & ~((b[:, 3] > th - 2) & (y + th < height))
            if keep.any():
                parts.append(
                    sv.Detections(
                        xyxy=b[keep] + np.array([x, y, x, y]),
                        confidence=found.confidence[keep],
                        class_id=np.zeros(int(keep.sum()), int),
                    )
                )
        if not parts:
            return sv.Detections.empty()
        return sv.Detections.merge(parts).with_nms(MERGE_IOU, class_agnostic=True)
