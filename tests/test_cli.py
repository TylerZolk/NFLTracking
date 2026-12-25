import pandas as pd
import pytest

from nfltrack.cli import compare, main, summarise, verdict

GOOD = {
    "median_position_error_yd": 0.4,
    "median_speed_error_mph": 0.5,
    "coverage": 0.9,
    "identity_switches": 15.0,
}


def result(**plays) -> dict:
    rows = [{"play": name, **GOOD, **changes} for name, changes in plays.items()]
    return {"average": summarise(pd.DataFrame(rows)), "plays": rows}


def test_average_counts_each_play_once():
    table = pd.DataFrame([{"play": "a", "coverage": 1.0}, {"play": "b", "coverage": 0.5}])
    assert summarise(table) == {"coverage": 0.75}


def test_same_result_reports_nothing():
    assert compare(result(a={}, b={}), result(a={}, b={})) == []


def test_worse_and_better_are_told_apart():
    changed = result(a={"coverage": 0.7, "median_position_error_yd": 0.2})
    lines = compare(result(a={}), changed)
    assert any(x.startswith("WORSE") and "coverage 0.90 -> 0.70" in x for x in lines)
    assert any(x.startswith("better") and "position" in x for x in lines)


def test_a_play_that_stops_working_is_flagged():
    assert compare(result(a={}, b={}), result(a={})) == [
        "WORSE   b: scored before, now missing or failed"
    ]


def test_new_plays_do_not_move_the_average():
    lines = compare(result(a={}), result(a={}, hard={"coverage": 0.3}))
    assert lines == ["new     hard: was not scored before"]


def test_measures_missing_from_an_old_baseline_are_skipped():
    new = result(a={"team_accuracy": 0.9, "officials_caught": float("nan")})
    assert compare(result(a={}), new) == []


def test_a_missing_measurement_is_not_a_missed_target():
    assert verdict(float("nan"), 0.9, False) == "not measured"
    assert verdict(0.93, 0.95, False) == "MISSED"
    assert verdict(0.01, 0.02, True) == "met"


def test_unknown_command_is_refused():
    with pytest.raises(SystemExit):
        main(["dance"])
