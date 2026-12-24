"""letter_accuracy: the reader-accuracy column of the T1 experiments (it used to be NaN for every row)."""
import cv2
import numpy as np
import pytest

from ar_wordsearch.contracts import CELL_SIZE, GridResult
from ar_wordsearch.reader import read_grid
from experiments.accuracy import letter_accuracy

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _letters(n, seed):
    rng = np.random.default_rng(seed)
    return [[LETTERS[i] for i in rng.integers(0, 26, n)] for _ in range(n)]


def _grid_from(letters, turns=0):
    """A GridResult whose warped picture shows `letters` (cells of CELL_SIZE px), turned by 90 degrees `turns` times."""
    rows, cols = len(letters), len(letters[0])
    img = np.full((rows * CELL_SIZE, cols * CELL_SIZE), 225, np.uint8)
    for r in range(rows):
        for c in range(cols):
            (tw, th), _ = cv2.getTextSize(letters[r][c], cv2.FONT_HERSHEY_SIMPLEX, 1.7, 3)
            org = (c * CELL_SIZE + (CELL_SIZE - tw) // 2, r * CELL_SIZE + (CELL_SIZE + th) // 2)
            cv2.putText(img, letters[r][c], org, cv2.FONT_HERSHEY_SIMPLEX, 1.7, 30, 3, cv2.LINE_AA)
    img = np.ascontiguousarray(np.rot90(img, turns))
    eye = np.eye(3)
    return GridResult(np.zeros((4, 2), np.float32), eye, eye, img.shape[0] // CELL_SIZE, img.shape[1] // CELL_SIZE, img)


def _truth(letters):
    return ["".join(row) for row in letters]


def test_upright_grid_is_read_perfectly():
    letters = _letters(10, 1)
    assert letter_accuracy(_grid_from(letters), _truth(letters), read_grid) == 1.0


@pytest.mark.parametrize("turns", [1, 2, 3])
def test_grid_seen_turned_is_still_scored_against_the_printed_letters(turns):
    letters = _letters(10, 2)
    assert letter_accuracy(_grid_from(letters, turns), _truth(letters), read_grid) == 1.0


def test_non_square_grid_turned_by_90_degrees():
    rng = np.random.default_rng(3)
    letters = [[LETTERS[i] for i in rng.integers(0, 26, 12)] for _ in range(9)]       # 9 x 12
    assert letter_accuracy(_grid_from(letters, 1), _truth(letters), read_grid) == 1.0


def test_wrong_detected_size_scores_zero():
    assert letter_accuracy(_grid_from(_letters(12, 4)), _truth(_letters(10, 4)), read_grid) == 0.0


def test_wrong_letters_lower_the_score():
    letters = _letters(10, 5)
    shown = [row[:] for row in letters]
    for r in range(3):
        for c in range(10):
            shown[r][c] = "Q" if shown[r][c] != "Q" else "Z"             # 30 of the 100 cells differ from the truth
    score = letter_accuracy(_grid_from(shown), _truth(letters), read_grid)
    assert 0.65 < score < 0.75
