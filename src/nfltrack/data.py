"""Load clips and the NFL tracking from the Kaggle Player Contact Detection data.

Times are seconds from the start of the clip. The tracking is only ever used for scoring.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

from nfltrack.kinematics import MPH_PER_YARD_PER_SECOND

DATA = Path(os.environ.get("NFLTRACK_DATA", "C:/dev/nfl-data"))
SPLITS = Path(__file__).resolve().parents[2] / "configs" / "splits.yaml"
VIEWS = ("All29", "Sideline", "Endzone")


def plays(split: str) -> list[str]:
    """Play IDs in one split: 'dev', 'test', 'test2', 'test3' or 'test4'."""
    return yaml.safe_load(SPLITS.read_text())[split]


def clip_path(play: str, view: str = "All29") -> Path:
    if view not in VIEWS:
        raise ValueError(f"Unknown view {view!r}, expected one of {VIEWS}")
    return DATA / "clips" / f"{play}_{view}.mp4"


@lru_cache(maxsize=1)
def _metadata() -> pd.DataFrame:
    table = pd.read_csv(DATA / "tables" / "train_video_metadata.csv")
    for column in ("start_time", "end_time", "snap_time"):
        table[column] = pd.to_datetime(table[column], format="ISO8601")
    return table.drop_duplicates("game_play").set_index("game_play")


@lru_cache(maxsize=1)
def _tracking() -> pd.DataFrame:
    return pd.read_csv(DATA / "tables" / "train_player_tracking.csv.zip")


def start_time(play: str) -> pd.Timestamp:
    """When the clip was filmed."""
    return _metadata().loc[play].start_time


def snap_seconds(play: str) -> float:
    row = _metadata().loc[play]
    return (row.snap_time - row.start_time).total_seconds()


def truth(play: str) -> pd.DataFrame:
    """The NFL's 10 Hz tracking for one play, limited to the length of the clip."""
    row = _metadata().loc[play]
    table = _tracking()
    table = table[table["game_play"] == play]
    if table.empty:
        raise KeyError(f"No tracking for play {play}")
    # All players at one step share a timestamp, but rounding makes some differ by 1 ms.
    seconds = (
        pd.to_datetime(table["datetime"], format="ISO8601") - row.start_time
    ).dt.total_seconds()
    seconds = seconds.groupby(table["step"]).transform("median")
    out = pd.DataFrame(
        {
            "t": seconds,
            "player_id": table["nfl_player_id"],
            "team": table["team"],
            "position": table["position"],
            "jersey": table["jersey_number"],
            "x": table["x_position"],
            "y": table["y_position"],
            "speed_mph": table["speed"] * MPH_PER_YARD_PER_SECOND,
        }
    )
    length = (row.end_time - row.start_time).total_seconds()
    return out[out["t"].between(0, length)].sort_values(["t", "player_id"], ignore_index=True)
