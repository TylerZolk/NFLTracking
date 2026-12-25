"""Score predicted tracks against the NFL's own tracking data.

Both tables are long format, one row per player per moment:
    truth:       t, player_id, x, y, speed_mph, and optionally visible (bool)
    prediction:  t, track_id, x, y, speed_mph
Predictions are interpolated to the truth's timestamps, then paired one-to-one.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from nfltrack import field

# A prediction further than this from every player counts as a miss, not a large error.
MATCH_YARDS = 3.0
# Never interpolate a track across a longer gap than this.
MAX_GAP_SECONDS = 0.25


@dataclass(frozen=True)
class Report:
    median_position_error_yd: float
    p90_position_error_yd: float
    median_speed_error_mph: float
    p90_speed_error_mph: float
    coverage: float  # Share of visible player-moments that were matched.
    identity_switches: int
    extra_tracks_per_moment: float  # Referees, coaches and false detections land here.
    visible_player_moments: int

    def as_dict(self) -> dict:
        return asdict(self)


def resample(prediction: pd.DataFrame, times: np.ndarray) -> pd.DataFrame:
    """Interpolate each predicted track to `times`, leaving out gaps in the track."""
    columns = ["x", "y", "speed_mph"]
    times = np.asarray(times, dtype=float)
    parts = []
    for track_id, track in prediction.groupby("track_id", sort=False):
        track = track.sort_values("t")
        t = track["t"].to_numpy(dtype=float)
        inside = times[(times >= t[0] - 1e-6) & (times <= t[-1] + 1e-6)]
        after = np.clip(np.searchsorted(t, inside), 0, len(t) - 1)
        before = np.clip(after - 1, 0, None)
        exact = np.isclose(t[after], inside, atol=1e-6) | np.isclose(t[before], inside, atol=1e-6)
        inside = inside[exact | (t[after] - t[before] <= MAX_GAP_SECONDS)]
        if len(inside) == 0:
            continue
        values = {c: np.interp(inside, t, track[c].to_numpy(dtype=float)) for c in columns}
        parts.append(pd.DataFrame({"t": inside, "track_id": track_id, **values}))
    if not parts:
        return pd.DataFrame(columns=["t", "track_id", *columns])
    return pd.concat(parts, ignore_index=True)


def match(truth: pd.DataFrame, prediction: pd.DataFrame) -> pd.DataFrame:
    """Pair players with tracks at each truth timestamp.

    A pairing carries over from the previous moment while it stays within MATCH_YARDS, so
    two players crossing paths does not register as a switch. The rest are paired to
    minimise total distance.
    """
    resampled = resample(prediction, np.sort(truth["t"].unique()))
    tracks_at = dict(tuple(resampled.groupby("t", sort=False))) if len(resampled) else {}

    current: dict = {}
    rows = []
    for t, players in truth.groupby("t", sort=True):
        tracks = tracks_at.get(t)
        if tracks is None:
            continue
        player_ids, track_ids = players["player_id"].tolist(), tracks["track_id"].tolist()
        distance = np.linalg.norm(
            players[["x", "y"]].to_numpy(float)[:, None] - tracks[["x", "y"]].to_numpy(float)[None],
            axis=2,
        )

        pairs, used_tracks = {}, set()
        for i, player in enumerate(player_ids):
            track = current.get(player)
            if track in track_ids:
                j = track_ids.index(track)
                if j not in used_tracks and distance[i, j] <= MATCH_YARDS:
                    pairs[i] = j
                    used_tracks.add(j)

        free_i = [i for i in range(len(player_ids)) if i not in pairs]
        free_j = [j for j in range(len(track_ids)) if j not in used_tracks]
        if free_i and free_j:
            # Capping the cost stops one hopeless pair from distorting the good ones.
            cost = np.minimum(distance[np.ix_(free_i, free_j)], MATCH_YARDS * 10)
            cost = np.where(cost > MATCH_YARDS, MATCH_YARDS * 10, cost)
            for a, b in zip(*linear_sum_assignment(cost), strict=True):
                if cost[a, b] <= MATCH_YARDS:
                    pairs[free_i[a]] = free_j[b]

        true_speed = players["speed_mph"].to_numpy(float)
        track_speed = tracks["speed_mph"].to_numpy(float)
        for i, j in pairs.items():
            current[player_ids[i]] = track_ids[j]
            rows.append(
                (
                    t,
                    player_ids[i],
                    track_ids[j],
                    distance[i, j],
                    abs(true_speed[i] - track_speed[j]),
                )
            )
    return pd.DataFrame(
        rows, columns=["t", "player_id", "track_id", "position_error_yd", "speed_error_mph"]
    )


def evaluate(truth: pd.DataFrame, prediction: pd.DataFrame) -> Report:
    """Summarise accuracy over the moments and players the camera could see."""
    if "visible" not in truth:
        truth = truth.assign(visible=True)
    matches = match(truth, prediction).merge(
        truth[["t", "player_id", "visible"]], on=["t", "player_id"], how="left"
    )
    seen = matches[matches["visible"].astype(bool)]

    n_visible = int(truth["visible"].sum())
    times = np.sort(truth["t"].unique())
    n_predicted = len(resample(prediction, times))

    switches = 0
    for _, group in seen.sort_values("t").groupby("player_id"):
        ids = group["track_id"].to_numpy()
        switches += int((ids[1:] != ids[:-1]).sum())

    def quantile(column: str, q: float) -> float:
        return float(seen[column].quantile(q)) if len(seen) else float("nan")

    return Report(
        median_position_error_yd=quantile("position_error_yd", 0.5),
        p90_position_error_yd=quantile("position_error_yd", 0.9),
        median_speed_error_mph=quantile("speed_error_mph", 0.5),
        p90_speed_error_mph=quantile("speed_error_mph", 0.9),
        coverage=len(seen) / n_visible if n_visible else float("nan"),
        identity_switches=switches,
        extra_tracks_per_moment=(n_predicted - len(matches)) / len(times) if len(times) else 0.0,
        visible_player_moments=n_visible,
    )


@dataclass(frozen=True)
class Alignment:
    """How a clip's own coordinates relate to the NFL's. Used for scoring only."""

    rotated: bool  # The camera is on the other side, so the field is turned 180 degrees.
    shift_seconds: float  # Added to video time to get tracking time.
    typical_miss_yd: float

    def apply(self, prediction: pd.DataFrame) -> pd.DataFrame:
        out = prediction.assign(t=prediction["t"] + self.shift_seconds)
        if self.rotated:
            out = out.assign(x=field.LENGTH - out["x"], y=field.WIDTH - out["y"])
        return out


def align(truth: pd.DataFrame, prediction: pd.DataFrame, limit: float = 1.5) -> Alignment:
    """Find the field direction and time shift that fit the whole clip best.

    Two numbers for a full clip cannot hide tracking mistakes, but position errors are
    slightly flattered by this, so the shift is always reported next to the scores.
    """
    times = np.sort(truth["t"].unique())
    times = times[(times > times[0] + limit) & (times < times[-1] - limit)]
    # Moving players show timing best, and the early part of a clip is mostly standing.
    pace = truth.groupby("t")["speed_mph"].mean().reindex(times)
    times = np.sort(pace.nlargest(24).index.to_numpy())
    players = {t: g[["x", "y"]].to_numpy(float) for t, g in truth.groupby("t") if t in set(times)}

    def miss(rotated: bool, shift: float) -> float:
        moved = Alignment(rotated, shift, 0).apply(prediction)
        spots = dict(tuple(resample(moved, times).groupby("t")))
        total = []
        for t in times:
            if t not in spots:
                total.append(MATCH_YARDS)
                continue
            q = spots[t][["x", "y"]].to_numpy(float)
            d = np.minimum(np.linalg.norm(players[t][:, None] - q[None], axis=2), MATCH_YARDS)
            r, c = linear_sum_assignment(d)
            total.append((d[r, c].sum() + MATCH_YARDS * (len(d) - len(r))) / len(d))
        return float(np.mean(total))

    coarse = np.arange(-limit, limit + 0.01, 0.25)
    rotated, shift = min(((r, s) for r in (False, True) for s in coarse), key=lambda a: miss(*a))
    for step in (0.1, 0.03, 0.01):
        shift = min((shift + k * step for k in range(-2, 3)), key=lambda s: miss(rotated, s))
    return Alignment(rotated, round(float(shift), 3), miss(rotated, shift))


@dataclass(frozen=True)
class PeopleReport:
    """How well people were sorted into teams, officials and others."""

    team_accuracy: float  # Share of matched player-moments on the right team.
    players_dropped: float  # Share of matched player-moments taken for a non-player.
    officials_caught: float  # Share of labelled officials recognised. NaN without labels.
    numbers_named: float  # Share of matched player-moments with a jersey number.
    numbers_right: float  # Share of those where it is the right one.

    def as_dict(self) -> dict:
        return asdict(self)


def evaluate_people(
    truth: pd.DataFrame, prediction: pd.DataFrame, labels: pd.DataFrame | None = None
) -> PeopleReport:
    """Score the `team` column of `prediction`, which must hold one team per track.

    The video cannot say which team is at home, so the better of the two pairings is used.
    A dropped player counts as the wrong team too.
    """
    team_of = prediction.drop_duplicates("track_id").set_index("track_id")["team"]
    seen = match(truth, prediction).merge(truth, on=["t", "player_id"])
    if "visible" in seen:
        seen = seen[seen["visible"].astype(bool)]
    if seen.empty:
        return PeopleReport(*[float("nan")] * 5)
    found = seen["track_id"].map(team_of)
    pairings = ({"light": "home", "dark": "away"}, {"light": "away", "dark": "home"})
    right = max(float((found.map(p) == seen["team"]).mean()) for p in pairings)
    dropped = float((~found.isin(["light", "dark"])).mean())
    named = numbers_right = float("nan")
    if "number" in prediction and "jersey" in seen:
        number = seen["track_id"].map(prediction.groupby("track_id")["number"].max())
        known = number >= 0
        named = float(known.mean())
        numbers_right = float((number == seen["jersey"])[known].mean())
    caught = _officials_caught(prediction, labels)
    return PeopleReport(right, dropped, caught, named, numbers_right)


def _officials_caught(prediction: pd.DataFrame, labels: pd.DataFrame | None) -> float:
    if labels is None:
        return float("nan")
    # Guesses for hidden players have no box.
    by_frame = dict(tuple(prediction.dropna(subset=["x1"]).groupby("frame")))
    caught, total = 0, 0
    for row in labels[labels["kind"] == "official"].itertuples():
        now = by_frame.get(row.frame)
        if now is None:
            continue
        wide = np.minimum(now["x2"], row.x2) - np.maximum(now["x1"], row.x1)
        tall = np.minimum(now["y2"], row.y2) - np.maximum(now["y1"], row.y1)
        shared = (wide.clip(lower=0) * tall.clip(lower=0)).to_numpy(float)
        area = ((now["x2"] - now["x1"]) * (now["y2"] - now["y1"])).to_numpy(float)
        overlap = shared / (area + (row.x2 - row.x1) * (row.y2 - row.y1) - shared)
        if overlap.max() > 0.5:
            total += 1
            caught += now["team"].iloc[int(overlap.argmax())] == "official"
    return caught / total if total else float("nan")
