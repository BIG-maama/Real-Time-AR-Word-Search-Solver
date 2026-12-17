"""Word loading and 8-direction search (exact, then tolerant)."""
from .contracts import ReadResult, WordMatch
from .words_io import read_words_file

DIRECTIONS = [(0, 1), (1, 0), (1, 1), (-1, 1), (0, -1), (-1, 0), (1, -1), (-1, -1)]
MARGIN = 0.08  # a 2nd/3rd candidate is usable only if this close to the best one

def load_words(path):
    """Same reader as person A (comments, blank lines, duplicates, upper case)."""
    return read_words_file(path)

def _paths(rows, cols, length):
    """Every straight path of `length` cells inside the grid."""
    for r in range(rows):
        for c in range(cols):
            for dr, dc in DIRECTIONS:
                end_r, end_c = r + dr * (length - 1), c + dc * (length - 1)
                if 0 <= end_r < rows and 0 <= end_c < cols:
                    yield [(r + dr * i, c + dc * i) for i in range(length)], (dr, dc)

def _substitutions(reading, path, word):
    """(number of replaced letters, total score), or None if the path cannot spell the word."""
    subs, score = 0, 0.0
    for (r, c), letter in zip(path, word):
        cell = reading.cells[r][c]
        value = dict(cell.candidates).get(letter)
        if value is None or cell.confidence - value > MARGIN:
            return None
        subs += letter != cell.letter
        score += value
    return subs, score

def search_words(reading: ReadResult, words, tolerant=True):
    rows, cols = len(reading.cells), len(reading.cells[0])
    results = []
    for word in words:
        max_subs = (1 if len(word) <= 4 else 2) if tolerant else 0
        exact, doubtful, seen = [], [], set()
        for path, direction in _paths(rows, cols, len(word)):
            fit = _substitutions(reading, path, word)
            if fit is None or fit[0] > max_subs:
                continue
            if fit[0] == 0:
                if frozenset(path) not in seen:  # a palindrome is reported once
                    seen.add(frozenset(path))
                    exact.append((path, direction))
            else:
                doubtful.append((fit[0], -fit[1], path, direction))
        if exact:
            path, direction = exact[0]
            results.append(WordMatch(word, True, False, path, direction, [p for p, _ in exact[1:]]))
        elif doubtful:
            _, _, path, direction = min(doubtful)
            results.append(WordMatch(word, True, True, path, direction))
        else:
            results.append(WordMatch(word, False, False, [], None))
    return results
