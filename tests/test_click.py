import pytest

from nfltrack.click import BACKSPACE, Session, yard_to_x


def press(session: Session, keys: str) -> None:
    for k in keys:
        session.key(ord(k))


def test_yard_numbers_become_field_positions():
    assert yard_to_x(0, "l") == 10
    assert yard_to_x(20, "l") == 30
    assert yard_to_x(20, "r") == 90
    assert yard_to_x(50, "l") == yard_to_x(50, "r") == 60
    with pytest.raises(ValueError):
        yard_to_x(23, "l")


def test_marking_a_point():
    s = Session()
    s.click(100, 200)
    press(s, "30RN")
    assert s.points == [{"x": 80.0, "row": "sideline_near", "u": 100, "v": 200}]
    assert s.pending is None


def test_bad_yard_number_is_refused_then_corrected():
    s = Session()
    s.click(1, 2)
    press(s, "33l")
    assert s.points == [] and "fives" in s.message
    press(s, "35lf")
    assert s.points[0]["x"] == 45


def test_backspace_cancels_then_removes():
    s = Session()
    s.click(1, 2)
    press(s, "10lf")
    s.click(5, 6)
    s.key(BACKSPACE)
    assert s.pending is None and len(s.points) == 1
    s.key(BACKSPACE)
    assert s.points == []


def test_keys_without_a_click_do_nothing():
    s = Session()
    press(s, "20lf")
    assert s.points == []
