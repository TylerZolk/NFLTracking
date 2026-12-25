import numpy as np
import pandas as pd
import pytest

from nfltrack.jerseys import NUMBERS, number_chances, patch, support, votes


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


def look(number: int, chance: float = 0.95, view: str = "Endzone", margin: float = 1.0) -> dict:
    row = {"view": view, "margin": margin, **dict.fromkeys(NUMBERS, 0.0)}
    return {**row, f"n{number}": chance}


def test_a_clear_look_outweighs_many_guesses():
    worth = votes(pd.DataFrame([look(17, 0.32) for _ in range(6)] + [look(54)])).sum(axis=0)
    assert worth.argmax() == 54


def test_faint_readings_are_ignored():
    assert votes(pd.DataFrame([look(17, 0.2)])).sum() == 0


def test_a_look_counts_for_less_when_it_could_be_someone_else():
    clear, doubtful, hopeless = votes(
        pd.DataFrame([look(17), look(17, margin=0.1), look(17, margin=-0.2)])
    )[:, 17]
    assert clear > 2 * doubtful > 0
    assert hopeless == 0


def test_a_lone_digit_is_weak_and_backs_the_numbers_that_contain_it():
    five, end, whole = votes(pd.DataFrame([look(5, view="Sideline"), look(5), look(54)]))
    assert five[5] < end[5] < whole[54]
    backed = support(five[None])[0]
    assert backed[5] == five[5]
    assert 0 < backed[54] == backed[45] == backed[55] < five[5]
    assert backed[64] == 0


def test_no_looks_no_votes():
    assert votes(pd.DataFrame([look(17)]).iloc[:0]).shape == (0, 100)
