import numpy as np
import pandas as pd
import pytest

from nfltrack.jerseys import NUMBERS, number_chances, patch, untangle

T = np.arange(0, 6, 1 / 30)


def letters(text: str, sure: float = 0.9) -> np.ndarray:
    """What the reader gives when it is this `sure` of each character."""
    out = np.full((1, 4, 95), (1 - sure) / 94)
    for place, character in enumerate(text):
        out[0, place] = (1 - sure) / 94
        out[0, place, 1 + int(character)] = sure
    out[0, len(text)] = (1 - sure) / 94
    out[0, len(text), 0] = sure
    return out


@pytest.mark.parametrize("text", ["7", "0", "54", "90"])
def test_numbers_are_put_together_from_digits(text):
    chances = number_chances(letters(text))
    assert chances.argmax() == int(text)
    assert chances.max() == pytest.approx(0.9 ** (len(text) + 1), rel=0.02)
    assert chances.sum() <= 1


def test_words_are_not_numbers():
    word = np.full((1, 4, 95), 1e-4)
    word[0, :, 30] = 0.99
    assert number_chances(word).max() < 0.01


def test_patches_past_the_edge_still_have_a_size():
    image = np.zeros((100, 200, 3), np.uint8)
    for box in ([-20, -20, 10, 30], [190, 80, 240, 160], [300, 300, 340, 380]):
        assert patch(image, box, (0.2, 0.5, 0.2, 0.8)).shape == (32, 128, 3)


def person(track_id: int, x, y: float, team: str = "light") -> pd.DataFrame:
    frame = (T * 60).round().astype(int)
    return pd.DataFrame(
        {"frame": frame, "t": T, "track_id": track_id, "team": team, "x": x, "y": y}
    )


def look(track_id: int, seconds: float, number: int, chance: float = 0.95) -> dict:
    frame = round(round(seconds * 30) / 30 * 60)
    row = {"frame": frame, "track_id": track_id, **dict.fromkeys(NUMBERS, 0.0)}
    return {**row, f"n{number}": chance}


def looks(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["frame", "track_id", *NUMBERS])


def test_a_clear_look_outweighs_many_guesses():
    seen = [look(1, 0.2 * k, 17, 0.32) for k in range(6)] + [look(1, 3, 54), look(1, 4, 54)]
    out = untangle(person(1, 50.0, 20.0), looks(*seen))
    assert out["number"].unique().tolist() == [54]


def test_teammates_who_swapped_are_swapped_back():
    # They run through each other at 3 seconds, and the tracker mixes them up there.
    a_true, b_true = 50 + 2 * T, 62 - 2 * T
    late = T > 3
    people = pd.concat(
        [
            person(1, np.where(late, b_true, a_true), 20.0),
            person(2, np.where(late, a_true, b_true), 20.5),
        ]
    )
    seen = [look(1, s, 55) for s in (0.5, 1, 1.5)] + [look(1, s, 54) for s in (4, 4.5, 5)]
    seen += [look(2, s, 54) for s in (0.5, 1, 1.5)] + [look(2, s, 55) for s in (4, 4.5, 5)]
    out = untangle(people, looks(*seen))
    assert sorted(out["number"].unique()) == [54, 55]
    for number, true in ((55, a_true), (54, b_true)):
        g = out[out["number"] == number].sort_values("t")
        assert g["track_id"].nunique() == 1
        assert np.abs(g["x"].to_numpy() - true).max() < 1


def test_players_far_apart_are_never_swapped():
    people = pd.concat([person(1, 30.0, 20.0), person(2, 80.0, 20.0)])
    seen = [look(1, 1, 55), look(1, 5, 54), look(2, 1, 54), look(2, 5, 55)]
    out = untangle(people, looks(*seen))
    assert np.array_equal(out["track_id"], people["track_id"])


def test_pieces_with_the_same_number_are_joined():
    whole = person(1, 50 + T, 20.0)
    people = pd.concat([whole[T < 2], whole[T > 4].assign(track_id=2)])
    out = untangle(people, looks(look(1, 1, 12), look(1, 1.5, 12), look(2, 5, 12)))
    assert out["track_id"].nunique() == 1


def test_two_teammates_cannot_wear_the_same_number_at_once():
    people = pd.concat([person(1, 40.0, 20.0), person(2, 60.0, 20.0)])
    seen = looks(look(1, 1, 12), look(1, 2, 12), look(2, 1, 12))
    out = untangle(people, seen).drop_duplicates("track_id").set_index("track_id")["number"]
    assert out.to_dict() == {1: 12, 2: -1}


def test_opponents_can():
    people = pd.concat([person(1, 40.0, 20.0), person(2, 60.0, 20.0, "dark")])
    out = untangle(people, looks(look(1, 1, 12), look(2, 1, 12)))
    assert out["number"].unique().tolist() == [12]
    assert out["track_id"].nunique() == 2


def test_nothing_readable_changes_nothing():
    people = pd.concat([person(1, 40.0, 20.0), person(2, 41.0, 20.0)])
    out = untangle(people, looks())
    assert (out["number"] == -1).all()
    assert np.array_equal(out["track_id"], people["track_id"])
