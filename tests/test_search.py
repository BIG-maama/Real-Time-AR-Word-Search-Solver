from ar_wordsearch.contracts import CellReading
from ar_wordsearch.search import load_words, search_words
from .helpers_b import TRUTH, WORDS_FILE, reading_from

def test_example_1():
    result = {m.word: m for m in search_words(reading_from(TRUTH), load_words(WORDS_FILE))}
    assert result["CAMERA"].cells[0] == (4, 0) and result["CAMERA"].direction == (0, 1)
    assert result["EDGE"].direction == (-1, -1)
    assert not result["ROBOT"].found
    assert sum(m.found for m in result.values()) == 8

def test_palindrome_and_repeat():
    once = search_words(reading_from(["ABA"]), ["ABA"])[0]
    assert once.found and once.alternatives == []
    assert len(search_words(reading_from(["ABAB"]), ["AB"])[0].alternatives) == 2

def test_tolerant():
    reading = reading_from(["XOG"])
    reading.cells[0][0] = CellReading([("O", 0.80), ("X", 0.78), ("Q", 0.5)])
    match = search_words(reading, ["XOG"])[0]
    assert match.found and match.doubtful
