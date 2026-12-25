"""Work out which pieces of track are the same player, looking at the whole clip at once.

A tracker decides frame by frame, so when players run into each other it guesses, and never
goes back. Here every track is cut wherever two people came close enough to be mixed up. Then
the pieces are joined again in the way that makes most sense overall: smooth movement, one
team and one jersey number per player, and at most eleven players a side. That is a network
flow problem, which a solver answers exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from nfltrack import field, jerseys, teams
from nfltrack.kinematics import smooth

# Where to cut.
TOUCHING = 0.8  # Yards. Closer than this, the tracker may have mixed two people up.
NEAR_AN_END = 1.3  # Yards. The same, beside a track that starts or stops.
ONE_CONTACT = 0.4  # Seconds. Cuts for the same two people are at least this far apart.
GAP = 0.21  # Seconds. A track that vanishes for longer is cut too.

# What may be joined.
LONGEST = 3.0  # Seconds a player may be lost.
OVERLAP = 0.35  # Seconds two pieces of one player may overlap.
CHOICES = 10  # Only the likeliest few continuations of each piece are considered.

# How unlikely a join is: the negative log of its odds. Learnt from the twenty development
# plays with a conditional logit model, by choosing the true next piece among all candidates.
MISS, MISS_YARDS, MISS_GROWTH = 1.124, 0.662, 2.862  # Missing the predicted spot.
TURN, TURN_SPEED, TURN_FADES = 0.431, 4.42, 0.5  # Changing speed or direction.
LOST, LOST_AT_ALL = 0.679, 0.798  # Being out of sight.
NEW_TRACK = 1.563  # The tracker did not think these were one person.
BOTH_AT_ONCE = 10.77  # Overlapping, per second.
SEEN_JOINED, SEEN_APART = 0.54, 0.492  # The closer views saw one person, or two.

# What a player is worth, in the same units.
PER_SECOND = 6.0  # For every second of a likely player that is explained.
KIND = 0.1  # Weight of the evidence on team and kind. Frames are far from independent.
KIND_MOST, KIND_LEAST = 20.0, -20.0
APPEARS = 6.0  # Cost of appearing or vanishing in the middle of a play.
AT_THE_EDGE = 0.3  # Share of that cost at the edge of the field.
NUMBER = 4.0  # Weight of the votes for a jersey number.
UNNAMED = 0.5  # Share of the votes held against leaving a player without a number.
NAMING = 1.5  # Cost of giving out a number.
A_SIDE = 11

WITNESS_SECONDS = 1.5  # How close to a join the closer views must have seen the player.
WITNESS_MOST = 6  # Looks beyond this many add nothing.
INSIDE = 1.0  # Yards from the sideline. Substitutes stand nearer.
FILL_SECONDS = 1.0  # Longest gap to fill with a guess.
SECONDS_TO_SOLVE = 120.0  # Typically takes about three.


@dataclass(frozen=True)
class Pieces:
    """One entry per piece of track. Velocities are NaN for the very short ones."""

    start: np.ndarray
    end: np.ndarray
    first: np.ndarray  # (N, 2) yards
    last: np.ndarray
    first_velocity: np.ndarray
    last_velocity: np.ndarray
    track: np.ndarray  # The tracker's own id.
    inside: np.ndarray  # Seconds well inside the field, less half the seconds outside.

    def __len__(self) -> int:
        return len(self.start)


def cut(tracks: pd.DataFrame) -> np.ndarray:
    """A piece number for every row. `tracks` must be sorted by track_id, then t."""
    t, frame = tracks["t"].to_numpy(float), tracks["frame"].to_numpy()
    spot = tracks[["x", "y"]].to_numpy(float)
    rows = tracks.groupby("track_id").indices
    cuts: dict[int, set] = {k: set() for k in rows}
    for a, b in combinations(rows, 2):
        ra, rb = rows[a], rows[b]
        if t[ra[0]] > t[rb[-1]] or t[rb[0]] > t[ra[-1]]:
            continue
        _, i, j = np.intersect1d(frame[ra], frame[rb], assume_unique=True, return_indices=True)
        apart = np.linalg.norm(spot[ra[i]] - spot[rb[j]], axis=1)
        contacts: list[float] = []
        for k in np.argsort(apart, kind="stable"):  # Closest moment first.
            if apart[k] > TOUCHING:
                break
            when = t[ra[i[k]]]
            if all(abs(when - c) > ONE_CONTACT for c in contacts):
                contacts.append(when)
        cuts[a].update(contacts)
        cuts[b].update(contacts)
        # Someone who appears beside a track may be the person it was following until then.
        for one, long, other in ((a, ra, rb), (b, rb, ra)):
            for end in (other[0], other[-1]):
                k = np.searchsorted(t[long], t[end])
                beside = 0 < k < len(long)
                if beside and np.linalg.norm(spot[long[k]] - spot[end]) < NEAR_AN_END:
                    cuts[one].add(t[end])
    piece, count = np.empty(len(tracks), int), 0
    for k, r in rows.items():
        part = np.searchsorted(np.sort(list(cuts[k])), t[r], side="left")
        broken = (np.diff(part) > 0) | (np.diff(t[r]) > GAP)
        piece[r] = count + np.concatenate([[0], np.cumsum(broken)])
        count = piece[r[-1]] + 1
    return piece


def describe(tracks: pd.DataFrame, piece: np.ndarray) -> Pieces:
    """Where and how fast each piece starts and ends."""
    t, spot = tracks["t"].to_numpy(float), tracks[["x", "y"]].to_numpy(float)
    nowhere, ends = np.full(2, np.nan), []
    groups = pd.Series(piece).groupby(piece).indices
    for k in range(len(groups)):
        r = groups[k]
        if len(r) >= 4:
            s = smooth(t[r], spot[r])
            ends.append((s.xy[0], s.xy[-1], s.velocity[0], s.velocity[-1]))
        else:
            ends.append((spot[r[0]], spot[r[-1]], nowhere, nowhere))
    first, last, first_velocity, last_velocity = (np.array(e) for e in zip(*ends, strict=True))
    step = float(np.median(np.diff(np.unique(t)))) if len(np.unique(t)) > 1 else 0.0
    deep = np.minimum(spot[:, 1], field.WIDTH - spot[:, 1]) > INSIDE
    opening = np.array([groups[k][0] for k in range(len(groups))])
    closing = np.array([groups[k][-1] for k in range(len(groups))])
    return Pieces(
        start=t[opening],
        end=t[closing],
        first=first,
        last=last,
        first_velocity=first_velocity,
        last_velocity=last_velocity,
        track=tracks["track_id"].to_numpy()[opening],
        inside=np.bincount(piece, np.where(deep, step, -step / 2)),
    )


def sightings(
    pieces: Pieces, piece: np.ndarray, t: np.ndarray, person: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """How often each piece was seen as each person of the closer views, near its end and start.

    Every look has the piece it belongs to, its time, and which person it is in the closer
    view (-1 if unknown).
    """
    known = person >= 0
    piece, t = piece[known], t[known]
    names, person = np.unique(person[known], return_inverse=True)
    ending = np.zeros((len(pieces), len(names)), np.float32)
    starting = np.zeros_like(ending)
    late = t > pieces.end[piece] - WITNESS_SECONDS
    early = t < pieces.start[piece] + WITNESS_SECONDS
    np.add.at(ending, (piece[late], person[late]), 1)
    np.add.at(starting, (piece[early], person[early]), 1)
    return np.minimum(ending, WITNESS_MOST), np.minimum(starting, WITNESS_MOST)


def links(
    p: Pieces, ending: np.ndarray, starting: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pairs of pieces that could be one player, before and after, and what each join costs."""
    gap = p.start[None] - p.end[:, None]
    possible = (gap > -OVERLAP) & (gap <= LONGEST)
    possible &= (p.start[None] > p.start[:, None]) & (p.end[None] > p.end[:, None])
    i, j = np.nonzero(possible)
    gap = gap[i, j]
    lost = np.clip(gap, 0, None)

    # Meet in the middle: run the old piece forward and the new one backward. Velocity is
    # damped because players rarely hold a straight line while hidden in traffic.
    leaving, arriving = np.nan_to_num(p.last_velocity[i]), np.nan_to_num(p.first_velocity[j])
    half = lost[:, None] / 2 * 0.7
    miss = np.linalg.norm((p.last[i] + leaving * half) - (p.first[j] - arriving * half), axis=1)
    near = miss < 4 + 3 * lost
    i, j, gap, lost, miss = i[near], j[near], gap[near], lost[near], miss[near]
    turn = np.linalg.norm(leaving[near] - arriving[near], axis=1)
    turn[np.isnan(p.last_velocity[i, 0] + p.first_velocity[j, 0])] = 2.0  # Not known.

    spread = MISS_YARDS**2 + (MISS_GROWTH * lost) ** 2
    cost = MISS * np.log1p(miss**2 / (2 * spread))
    cost += TURN * np.exp(-lost / TURN_FADES) * np.log1p(turn**2 / (2 * TURN_SPEED**2))
    cost += LOST * lost + LOST_AT_ALL * np.log1p(lost / 0.1)
    cost += BOTH_AT_ONCE * np.clip(-gap, 0, None)
    cost += np.where((p.track[i] == p.track[j]) & (np.abs(gap) < 0.25), 0.0, NEW_TRACK)

    joined, either = np.zeros(len(i)), np.zeros(len(i))
    for part in np.array_split(np.arange(len(i)), len(i) // 4000 + 1):
        joined[part] = np.minimum(ending[i[part]], starting[j[part]]).sum(axis=1)
        either[part] = np.minimum(ending[i[part]].sum(axis=1), starting[j[part]].sum(axis=1))
    cost -= SEEN_JOINED * np.log1p(joined)
    cost += SEEN_APART * np.log1p(np.clip(either - joined, 0, None))

    keep = _best_few(i, cost) & _best_few(j, cost)
    return i[keep], j[keep], cost[keep]


def _best_few(group: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """Which entries are among the CHOICES cheapest of their group."""
    rank = pd.Series(cost).groupby(group).rank(method="first").to_numpy()
    return rank <= CHOICES


def worth(p: Pieces, evidence: np.ndarray) -> np.ndarray:
    """What explaining each piece as a player of each team is worth: (N, 2)."""
    best = evidence[:, :2].max(axis=1)
    player = KIND * (best - evidence[:, 2:].max(axis=1))
    # Time only counts as far as this is a player at all. Otherwise a referee is a fine way
    # to fill an empty place in a team.
    chance = 1 / (1 + np.exp(-np.clip(player, -30, 30)))
    time = np.where(p.inside > 0, chance, 1.0) * PER_SECOND * p.inside
    wrong_team = np.maximum(KIND * (evidence[:, :2] - best[:, None]), KIND_LEAST)
    return (time + np.minimum(player, KIND_MOST))[:, None] + wrong_team


def solve(
    p: Pieces,
    joins: tuple[np.ndarray, np.ndarray, np.ndarray],
    value: np.ndarray,
    votes: np.ndarray,
    allowed: tuple[set, set] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The best set of players: for each piece, which player, team (0 or 1) and number.

    All three are -1 for pieces that are not a player, and the number also where unknown.
    `allowed` holds the numbers on each team's roster.
    """
    named = [
        (team, int(k))
        for team in (0, 1)
        for k in np.flatnonzero((value[:, team] > 0) @ votes > jerseys.ENOUGH)
        if allowed is None or k in allowed[team]
    ]
    for kinds in ([(0, -1), (1, -1), *named], [(0, -1), (1, -1)]):
        found = _flow(p, joins, value, votes, kinds)
        if found is not None:
            return found
    raise RuntimeError("no way to join the tracks was found in time")


def _flow(p, joins, value, votes, kinds) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Solve for these kinds of player, each a (team, number) with -1 for no number."""
    before, after, cost = joins
    n, m = len(p), len(before)

    def edge(spot: np.ndarray, away: np.ndarray) -> np.ndarray:
        """Cost of appearing or vanishing: nothing at the start or end of the clip."""
        far = field.on_field(spot, -1.0)
        return APPEARS * np.clip(away, 0, 1) * np.where(far, 1.0, AT_THE_EDGE)

    appear = edge(p.first, p.start - p.start.min())
    vanish = edge(p.last, p.end.max() - p.end)
    support, total = jerseys.support(votes), votes.sum(axis=1)

    # For each kind of player: is each join made, does a player start here, end here, and is
    # this piece used. What comes into a piece must equal its use, and so must what goes out.
    costs = []
    for team, k in kinds:
        against = UNNAMED * total if k < 0 else total - 2 * support[:, k]
        start = appear + (NAMING if k >= 0 else 0.0)
        costs += [cost, start, vanish, NUMBER * against - value[:, team]]
    ones, each, none = np.ones(m), sparse.identity(n), sparse.csr_matrix((n, n))
    into = sparse.csr_matrix((ones, (after, np.arange(m))), (n, m))
    out = sparse.csr_matrix((ones, (before, np.arange(m))), (n, m))
    balance = sparse.bmat([[into, each, none, -each], [out, none, each, -each]])
    flow = sparse.block_diag([balance] * len(kinds), format="csr")
    use = sparse.hstack([sparse.csr_matrix((n, m + 2 * n)), each])
    once = sparse.hstack([use] * len(kinds), format="csr")
    starts = np.concatenate([np.zeros(m), np.ones(n), np.zeros(2 * n)])
    players = sparse.block_diag([sparse.csr_matrix(starts)] * len(kinds), format="csr")
    sides = sparse.csr_matrix([[float(team == side) for team, _ in kinds] for side in (0, 1)])
    size = len(kinds) * (m + 3 * n)
    result = milp(
        np.concatenate(costs),
        integrality=np.ones(size),
        bounds=Bounds(0, 1),
        constraints=[
            LinearConstraint(flow, 0, 0),
            LinearConstraint(once, 0, 1),
            LinearConstraint(players, 0, np.array([A_SIDE if k < 0 else 1 for _, k in kinds])),
            LinearConstraint(sides @ players, 0, A_SIDE),
        ],
        options={"time_limit": SECONDS_TO_SOLVE, "mip_rel_gap": 2e-3},
    )
    if result.x is None:
        return None
    player, side, number = (np.full(n, -1) for _ in range(3))
    count = 0
    for (team, k), chosen in zip(kinds, result.x.reshape(len(kinds), -1) > 0.5, strict=True):
        following = dict(zip(before[chosen[:m]], after[chosen[:m]], strict=True))
        for piece in np.flatnonzero(chosen[m : m + n]):
            while piece is not None:
                player[piece], side[piece], number[piece] = count, team, k
                piece = following.get(piece)
            count += 1
    return player, side, number


def _sure(player: np.ndarray, number: np.ndarray, votes: np.ndarray) -> np.ndarray:
    """The numbers, with -1 for players whose looks do not clearly favour theirs."""
    total = np.zeros((player.max() + 1, 100))
    np.add.at(total, player[player >= 0], votes[player >= 0])
    backed = jerseys.support(total)
    out = np.full(len(number), -1)
    for piece in np.flatnonzero(number >= 0):
        mine = backed[player[piece]]
        if mine[number[piece]] - np.delete(mine, number[piece]).max() > jerseys.LEAD:
            out[piece] = number[piece]
    return out


def whose_roster(evidence: np.ndarray, votes: np.ndarray, both: tuple) -> tuple[int, int]:
    """Which of the two rosters is the light team's, and which the dark team's."""
    lean = evidence[:, 0] - evidence[:, 1]
    light, dark = (lean > 5) @ votes, (lean < -5) @ votes
    on = [np.isin(np.arange(100), list(roster)) for roster in both]
    straight, crossed = light @ on[0] + dark @ on[1], light @ on[1] + dark @ on[0]
    return (0, 1) if straight >= crossed else (1, 0)


def fill(players: pd.DataFrame, step: int) -> pd.DataFrame:
    """Guess where a player was while hidden for a moment, in a straight line.

    Guesses are marked `hidden`, and have no box and no detection. `step` is the number of
    video frames between rows.
    """
    parts = [players.assign(hidden=False)]
    for _, g in players.groupby("track_id"):
        frame, t = g["frame"].to_numpy(), g["t"].to_numpy(float)
        for i in np.flatnonzero((np.diff(frame) > step) & (np.diff(t) <= FILL_SECONDS)):
            new = np.arange(frame[i] + step, frame[i + 1], step)
            guess = {c: np.interp(new, frame[i : i + 2], g[c].iloc[i : i + 2]) for c in "txy"}
            same = {c: g[c].iloc[i] for c in ("track_id", "team", "number", "name")}
            parts.append(pd.DataFrame({"frame": new, **guess, **same, "hidden": True}))
    out = pd.concat(parts, ignore_index=True)
    out["detection"] = out["detection"].fillna(-1).astype(int)
    return out.sort_values(["track_id", "t"], ignore_index=True)


def find_players(
    tracks: pd.DataFrame,
    piece: np.ndarray,
    looks: pd.DataFrame,
    rosters: tuple[dict[int, str], dict[int, str]] | None = None,
) -> pd.DataFrame:
    """The rows of `tracks` that are players, with track_id, team, number and name filled in.

    `tracks` comes from `track.link`, with looks, sorted by track_id and t. `piece` is from
    `cut`. `looks` are the readings in the closer views, which may be empty.
    """
    pieces = describe(tracks, piece)
    evidence = np.zeros((len(pieces), len(teams.GROUPS)))
    np.add.at(evidence, piece, teams.evidence(tracks))

    where = pd.Series(np.arange(len(tracks)), index=tracks["detection"])
    row = where.reindex(looks["detection"]).to_numpy(int)
    votes = np.zeros((len(pieces), 100))
    np.add.at(votes, piece[row], jerseys.votes(looks))
    names: tuple[dict, dict] = ({}, {})
    allowed = None
    if rosters:
        light, dark = whose_roster(evidence, votes, rosters)
        names = rosters[light], rosters[dark]
        allowed = set(names[0]), set(names[1])
        votes[:, ~np.isin(np.arange(100), list(allowed[0] | allowed[1]))] = 0

    t = tracks["t"].to_numpy(float)
    seen = sightings(pieces, piece[row], t[row], looks["person"].to_numpy(int))
    joins = links(pieces, *seen)
    player, side, number = solve(pieces, joins, worth(pieces, evidence), votes, allowed)
    number = _sure(player, number, votes)
    name = [names[s].get(k, "") if k >= 0 else "" for s, k in zip(side, number, strict=True)]
    out = tracks.assign(
        track_id=player[piece],
        team=np.array([*teams.TEAMS, ""], object)[side[piece]],
        number=number[piece],
        name=np.array(name, object)[piece],
    )
    out = out[out["track_id"] >= 0].sort_values(["track_id", "t"], kind="stable")
    return out.drop_duplicates(["track_id", "frame"])
