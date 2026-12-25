import numpy as np
import pandas as pd
import pytest

from nfltrack.evaluate import evaluate, evaluate_people, resample


def play(n_players: int = 22, seconds: float = 5.0, hz: float = 10.0, seed: int = 0):
    """Players running straight lines from well-spaced starting spots."""
    rng = np.random.default_rng(seed)
    t = np.round(np.arange(int(seconds * hz)) / hz, 4)
    rows = []
    for p in range(n_players):
        start = np.array([40.0 + 5 * (p % 8), 6.0 + 12 * (p // 8)])
        velocity = rng.uniform(-0.4, 0.4, 2)
        xy = start + np.outer(t, velocity)
        speed = np.linalg.norm(velocity) * 3600 / 1760
        rows.append(
            pd.DataFrame(
                {"t": t, "player_id": f"P{p}", "x": xy[:, 0], "y": xy[:, 1], "speed_mph": speed}
            )
        )
    return pd.concat(rows, ignore_index=True)


def as_prediction(truth: pd.DataFrame) -> pd.DataFrame:
    return truth.rename(columns={"player_id": "track_id"}).copy()


def test_truth_against_itself_is_perfect():
    truth = play()
    report = evaluate(truth, as_prediction(truth))
    assert report.median_position_error_yd == pytest.approx(0, abs=1e-9)
    assert report.p90_position_error_yd == pytest.approx(0, abs=1e-9)
    assert report.median_speed_error_mph == pytest.approx(0, abs=1e-9)
    assert report.coverage == 1.0
    assert report.identity_switches == 0
    assert report.extra_tracks_per_moment == 0


def test_known_offset_is_measured():
    truth = play()
    prediction = as_prediction(truth)
    prediction["x"] += 0.6
    prediction["y"] += 0.8
    prediction["speed_mph"] += 2.0
    report = evaluate(truth, prediction)
    assert report.median_position_error_yd == pytest.approx(1.0)
    assert report.median_speed_error_mph == pytest.approx(2.0)


def test_missing_players_lower_coverage():
    truth = play(n_players=20)
    prediction = as_prediction(truth)
    prediction = prediction[~prediction["track_id"].isin(["P0", "P1", "P2", "P3", "P4"])]
    assert evaluate(truth, prediction).coverage == pytest.approx(0.75)


def test_far_away_prediction_is_a_miss_not_an_error():
    truth = play(n_players=1)
    prediction = as_prediction(truth)
    prediction["x"] += 20
    report = evaluate(truth, prediction)
    assert report.coverage == 0
    assert np.isnan(report.median_position_error_yd)
    assert report.extra_tracks_per_moment == 1


def test_swapped_and_broken_tracks_count_as_switches():
    truth = play()
    prediction = as_prediction(truth)
    late = prediction["t"] >= 2.5
    swap = {"P0": "P1", "P1": "P0", "P2": "new"}
    prediction.loc[late, "track_id"] = prediction.loc[late, "track_id"].replace(swap)
    assert evaluate(truth, prediction).identity_switches == 3


def test_players_off_camera_are_not_counted():
    truth = play(n_players=4)
    truth["visible"] = truth["player_id"] != "P0"
    prediction = as_prediction(truth)
    prediction = prediction[prediction["track_id"] != "P0"]
    assert evaluate(truth, prediction).coverage == 1.0


def test_referee_counts_as_an_extra_track():
    truth = play(n_players=5)
    referee = as_prediction(truth[truth["player_id"] == "P0"]).assign(track_id="ref", y=50.0)
    prediction = pd.concat([as_prediction(truth), referee])
    report = evaluate(truth, prediction)
    assert report.coverage == 1.0
    assert report.extra_tracks_per_moment == 1


def test_no_predictions_at_all():
    truth = play(n_players=2)
    empty = as_prediction(truth).iloc[:0]
    report = evaluate(truth, empty)
    assert report.coverage == 0
    assert report.identity_switches == 0


def test_resample_does_not_invent_positions_across_a_gap():
    prediction = pd.DataFrame(
        {"t": [0.0, 0.1, 1.0, 1.1], "track_id": "a", "x": [0, 1, 10, 11], "y": 0, "speed_mph": 0}
    )
    got = resample(prediction, np.array([0.0, 0.05, 0.5, 1.0, 1.05, 2.0]))
    assert got["t"].tolist() == [0.0, 0.05, 1.0, 1.05]
    assert got["x"].tolist() == pytest.approx([0, 0.5, 10, 10.5])


def sorted_play():
    truth = play(n_players=10)
    truth["team"] = np.where(truth["player_id"].str[1:].astype(int) < 5, "home", "away")
    prediction = as_prediction(truth)
    prediction["team"] = prediction["team"].map({"home": "dark", "away": "light"})
    return truth, prediction


def test_team_names_may_be_either_way_round():
    truth, prediction = sorted_play()
    report = evaluate_people(truth, prediction)
    assert (report.team_accuracy, report.players_dropped) == (1.0, 0.0)
    assert np.isnan(report.officials_caught)


def test_wrong_team_and_dropped_players_are_counted():
    truth, prediction = sorted_play()
    prediction.loc[prediction["track_id"] == "P0", "team"] = "light"
    prediction.loc[prediction["track_id"] == "P1", "team"] = "official"
    report = evaluate_people(truth, prediction)
    assert report.team_accuracy == pytest.approx(0.8)
    assert report.players_dropped == pytest.approx(0.1)


def test_jersey_numbers_are_scored_only_where_given():
    truth, prediction = sorted_play()
    truth["jersey"] = truth["player_id"].str[1:].astype(int)
    prediction["number"] = prediction["track_id"].str[1:].astype(int)
    prediction.loc[prediction["track_id"].isin(["P0", "P1"]), "number"] = -1
    prediction.loc[prediction["track_id"] == "P2", "number"] = 77
    report = evaluate_people(truth, prediction)
    assert report.numbers_named == pytest.approx(0.8)
    assert report.numbers_right == pytest.approx(7 / 8)


def test_officials_are_matched_by_box():
    truth, prediction = sorted_play()
    box = {"x1": 0, "y1": 0, "x2": 10, "y2": 20}
    prediction = prediction.assign(frame=0, x1=500, y1=0, x2=510, y2=20)
    found = prediction.iloc[:1].assign(track_id="ref", team="official", **box)
    missed = prediction.iloc[:1].assign(track_id="ump", team="light", **{**box, "x1": 50, "x2": 60})
    labels = pd.DataFrame(
        [
            {"frame": 0, "kind": "official", **box},
            {"frame": 0, "kind": "official", **box, "x1": 51, "x2": 61},
            {"frame": 0, "kind": "player", **box, "x1": 500, "x2": 510},
        ]
    )
    # A player whose position was guessed has no box, and must not get in the way.
    guess = prediction.iloc[:1].assign(track_id="P0", x1=np.nan, y1=np.nan, x2=np.nan, y2=np.nan)
    report = evaluate_people(truth, pd.concat([prediction, found, missed, guess]), labels)
    assert report.officials_caught == 0.5
