from ar_wordsearch.contracts import CellReading
from ar_wordsearch_b2.freepath import search_paths, select_paths
from tests.helpers_b import reading_from


def is_path(cells):
    return len(set(cells)) == len(cells) and all(
        max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1 for a, b in zip(cells, cells[1:]))


def test_bent_word():
    match = search_paths(reading_from(["CAX", "XXM", "XAE"]), ["CAMEA"])[0]
    assert match.found and match.direction is None
    assert match.cells == [(0, 0), (0, 1), (1, 2), (2, 2), (2, 1)] and is_path(match.cells)


def test_no_cell_reuse():
    assert not search_paths(reading_from(["AB"]), ["ABA"])[0].found


def test_all_paths_and_cycling():
    matches = search_paths(reading_from(["BAB"]), ["AB"])
    assert len(matches[0].alternatives) == 1
    assert select_paths(matches, 1)[0].cells == matches[0].alternatives[0]
    assert select_paths(matches, 2)[0].cells == matches[0].cells


def test_palindrome_once():
    assert search_paths(reading_from(["ABA"]), ["ABA"])[0].alternatives == []


def test_shared_prefix_and_order():
    result = search_paths(reading_from(["CAR", "XXT"]), ["CAT", "CAR", "DOG"])
    assert [m.found for m in result] == [True, True, False]


def test_tolerant_one_letter_only():
    reading = reading_from(["ABCDE"])
    for c in (1, 3):
        reading.cells[0][c] = CellReading([("Z", 0.80), ("ABCDE"[c], 0.78), ("Q", 0.5)])
    assert not search_paths(reading, ["ABCDE"])[0].found          # two doubtful letters: refused
    reading.cells[0][3] = CellReading([("D", 0.9)])
    match = search_paths(reading, ["ABCDE"])[0]
    assert match.found and match.doubtful
