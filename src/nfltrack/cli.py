"""Commands: nfltrack calibrate | run | eval."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from nfltrack import data

OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"
BASELINES = Path(__file__).resolve().parents[2] / "configs"
WORKERS = 5  # Plays scored at once. Each needs about 1 GB of graphics memory.
MEANINGFUL = {  # Column: (smallest average change worth reporting, whether lower is better)
    "median_position_error_yd": (0.05, True),
    "median_speed_error_mph": (0.05, True),
    "coverage": (0.01, False),
    "identity_switches": (2.0, True),
    "team_accuracy": (0.01, False),
    "players_dropped": (0.01, True),
    "officials_caught": (0.03, False),
    "numbers_named": (0.03, False),
    "numbers_right": (0.03, False),
}
TARGETS = {  # Column: (target, whether lower is better)
    "median_position_error_yd": (1.5, True),
    "median_speed_error_mph": (1.5, True),
    "coverage": (0.85, False),
    "team_accuracy": (0.95, False),
    "players_dropped": (0.02, True),
    "officials_caught": (0.90, False),
    "identity_switches": (12.0, True),
    "numbers_right": (0.90, False),
}


def _chosen(args: argparse.Namespace) -> list[str]:
    return args.plays or data.plays(args.split)


def _calibrate(args: argparse.Namespace) -> None:
    from nfltrack.click import calibrate

    for play in _chosen(args):
        print(f"{play}: {'saved' if calibrate(play, args.view) else 'skipped'}")


def _run(args: argparse.Namespace) -> None:
    from nfltrack import pipeline
    from nfltrack.detect import Detector
    from nfltrack.render import play_frames, write_video

    detector = None
    for play in _chosen(args):
        try:
            pipeline.field_maps(play, args.view, clicks=args.clicks)
        except pipeline.MappingError as problem:
            print(f"FAILED {problem}", flush=True)
            continue
        if not pipeline.detected(play, args.view):
            detector = detector or Detector()
        pipeline.detections(play, args.view, detector=detector)
        tracks = pipeline.tracks(play, args.view)
        OUTPUTS.mkdir(exist_ok=True)
        tracks.to_csv(OUTPUTS / f"{play}_{args.view}_tracks.csv", index=False, float_format="%.3f")
        message = f"{play}: {tracks['track_id'].nunique()} tracks"
        if not args.no_video:
            path = data.clip_path(play, args.view)
            fps = 1 / pipeline.seconds_per_frame(path)
            target = OUTPUTS / f"{play}_{args.view}.mp4"
            pictures = pipeline.tracked_frames(play, args.view)
            frames = play_frames(pictures, tracks, fps, play)
            write_video(target, frames, fps / pipeline.STRIDE)
            message += f", video at {target}"
        print(message, flush=True)


def summarise(table: pd.DataFrame) -> dict:
    """Average over plays, so a long play does not count for more than a short one."""
    columns = [c for c in table.columns if c not in ("play", "rotated")]
    # Officials can only be scored on plays with hand labels, so gaps are left out.
    return {c: float(table[c].mean()) for c in columns}


def verdict(value: float, target: float, lower_is_better: bool) -> str:
    if np.isnan(value):
        return "not measured"
    return "met" if (value <= target if lower_is_better else value >= target) else "MISSED"


def compare(before: dict, after: dict) -> list[str]:
    """Changes big enough to matter, overall and per play, with the worse ones marked."""
    lines = []
    old = {p["play"]: p for p in before["plays"]}
    new = {p["play"]: p for p in after["plays"]}
    # Averages over different plays say nothing about the code, so use the ones in both.
    shared = [p for p in new if p in old]
    if shared:
        old, new = (
            {"AVERAGE": summarise(pd.DataFrame([t[p] for p in shared])), **t} for t in (old, new)
        )
    for name in [n for n in old if n not in new]:
        lines.append(f"WORSE   {name}: scored before, now missing or failed")
    for name in [n for n in new if n not in old]:
        lines.append(f"new     {name}: was not scored before")
    for name in [n for n in new if n in old]:
        for column, (step, lower_is_better) in MEANINGFUL.items():
            change = new[name].get(column, np.nan) - old[name].get(column, np.nan)
            if np.isnan(change):
                continue  # Not measured both times.
            # One play is noisier than the average, so it needs a bigger change to count.
            if abs(change) < step * (1 if name == "AVERAGE" else 2):
                continue
            mark = "better " if (change < 0) == lower_is_better else "WORSE  "
            lines.append(
                f"{mark} {name}: {column} {old[name][column]:.2f} -> {new[name][column]:.2f}"
            )
    return lines


def _prepare(play: str, view: str, clicks: bool) -> str:
    """Build the saved files for one play, which needs the graphics card to itself.

    Returns what went wrong, or an empty string.
    """
    from nfltrack import pipeline

    try:
        pipeline.field_maps(play, view, clicks=clicks)
    except pipeline.MappingError as problem:
        return str(problem)
    pipeline.looks(play, view)
    for closer in pipeline.closer_views(play, view):
        pipeline.close_people(play, closer)
    return ""


def _score(play: str, view: str) -> dict:
    """One row of results."""
    from nfltrack import pipeline

    report, people, how = pipeline.score(play, view)
    _, quality = pipeline.field_maps(play, view)
    return {
        "play": play,
        **report.as_dict(),
        **people.as_dict(),
        "map_error_px": float(quality["error_px"].median()),
        "map_ok": float(quality["ok"].mean()),
        "shift_seconds": how.shift_seconds,
        "rotated": how.rotated,
    }


def _eval(args: argparse.Namespace) -> None:
    plays = _chosen(args)
    problems = {play: _prepare(play, args.view, args.clicks) for play in plays}
    failed = [problem for problem in problems.values() if problem]
    plays = [play for play, problem in problems.items() if not problem]
    if not plays:
        raise RuntimeError("no play could be scored: " + "; ".join(failed))
    with ProcessPoolExecutor(min(WORKERS, len(plays))) as pool:
        rows = list(pool.map(_score, plays, [args.view] * len(plays)))
    table = pd.DataFrame(rows)
    average = summarise(table)
    print(table.drop(columns="rotated").round(2).to_string(index=False))
    print(f"\n{len(rows)} plays scored, {len(failed)} failed. Averages leave out failed plays.")
    for problem in failed:
        print(f"FAILED {problem}")
    print()
    for column, (target, lower) in TARGETS.items():
        value = average[column]
        print(f"{column:28s} {value:6.3f}   target {target:<5}  {verdict(value, target, lower)}")
    print(f"{'numbers_named':28s} {average['numbers_named']:6.3f}   of player-moments")
    name = "custom" if args.plays else args.split
    OUTPUTS.mkdir(exist_ok=True)
    target = OUTPUTS / f"eval_{name}_{args.view}.json"
    target.write_text(
        json.dumps({"average": average, "plays": rows, "failed": failed}, indent=1) + "\n"
    )
    print(f"\nSaved to {target}")

    baseline = BASELINES / f"baseline_{name}.json"
    if args.save_baseline:
        BASELINES.mkdir(exist_ok=True)
        baseline.write_text(target.read_text(), newline="\n")
        print(f"Baseline updated: {baseline}")
    elif baseline.exists():
        changes = compare(json.loads(baseline.read_text()), json.loads(target.read_text()))
        print("\nAgainst the saved baseline:")
        print("\n".join(changes) if changes else "no meaningful change")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="nfltrack", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, action, text in (
        ("calibrate", _calibrate, "mark the field by hand, for clips where it is not found"),
        ("run", _run, "track players and write a video and a CSV"),
        ("eval", _eval, "score against the NFL tracking"),
    ):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("plays", nargs="*", help="play IDs; leave out to use --split")
        sub.add_argument(
            "--split", choices=("dev", "test", "test2", "test3", "test4"), default="dev"
        )
        sub.add_argument("--view", choices=data.VIEWS[:2], default="All29")
        if name != "calibrate":
            sub.add_argument(
                "--clicks", action="store_true", help="use the points marked with calibrate"
            )
        if name == "run":
            sub.add_argument("--no-video", action="store_true", help="only write the CSV")
        if name == "eval":
            sub.add_argument("--save-baseline", action="store_true", help="keep as the reference")
        sub.set_defaults(action=action)
    args = parser.parse_args(argv)
    try:
        args.action(args)
    except (FileNotFoundError, RuntimeError, KeyError) as problem:
        sys.exit(f"nfltrack: {problem}")


if __name__ == "__main__":
    main()
