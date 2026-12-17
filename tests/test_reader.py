from ar_wordsearch.reader import detect_rotation, read_grid
from ar_wordsearch.search import load_words, search_words
from .helpers_b import TRUTH, WORDS_FILE, fake_grid_example1

def test_accuracy_and_words():
    grid = fake_grid_example1()
    reading = read_grid(grid)
    correct = sum(reading.cells[r][c].letter == TRUTH[r][c] for r in range(10) for c in range(10))
    assert correct >= 95
    matches = search_words(reading, load_words(WORDS_FILE))
    assert [m.word for m in matches if not m.found] == ["ROBOT"]

def test_rotation():
    assert detect_rotation(fake_grid_example1(), load_words(WORDS_FILE)) == 0
