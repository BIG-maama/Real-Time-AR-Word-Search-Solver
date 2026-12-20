"""Word loading and 8-direction search (exact, then tolerant).

Same results as the original version, much faster:
  * the per-cell candidate dictionaries are built ONCE per reading (the old code
    rebuilt `dict(cell.candidates)` for every cell of every path);
  * a start cell is tried only if it can spell the first letter of the word
    (index letter -> cells), instead of every cell x 8 directions;
  * a path is walked letter by letter and abandoned at the first letter that does
    not fit (the old code built the whole list of cells before looking at it).
"""
from .contracts import ReadResult, WordMatch
from .words_io import read_words_file

DIRECTIONS = [(0, 1), (1, 0), (1, 1), (-1, 1), (0, -1), (-1, 0), (1, -1), (-1, -1)]
MARGIN = 0.08  # a 2nd/3rd candidate is usable only if this close to the best one


def load_words(path):
    """Same reader as person A (comments, blank lines, duplicates, upper case)."""
    return read_words_file(path)


def _prepare(reading: ReadResult):
    """allowed[r][c] = {letter: score} of the usable candidates, top[r][c] = best letter,
    starts[letter] = cells (row-major) that may hold that letter."""
    allowed, top, starts = [], [], {}
    for r, row in enumerate(reading.cells):
        allowed_row, top_row = [], []
        for c, cell in enumerate(row):
            best = cell.confidence
            usable = {letter: value for letter, value in cell.candidates if best - value <= MARGIN}
            allowed_row.append(usable)
            top_row.append(cell.letter)
            for letter in usable:
                starts.setdefault(letter, []).append((r, c))
        allowed.append(allowed_row)
        top.append(top_row)
    return allowed, top, starts


def _find_word(word, rows, cols, allowed, top, starts, max_subs):
    n = len(word)
    exact, doubtful, seen = [], [], set()
    for r, c in starts.get(word[0], ()):
        for dr, dc in DIRECTIONS:
            end_r, end_c = r + dr * (n - 1), c + dc * (n - 1)
            if not (0 <= end_r < rows and 0 <= end_c < cols):
                continue
            subs, score, rr, cc = 0, 0.0, r, c
            for letter in word:
                value = allowed[rr][cc].get(letter)
                if value is None:
                    break
                if letter != top[rr][cc]:
                    subs += 1
                    if subs > max_subs:
                        break
                score += value
                rr += dr
                cc += dc
            else:
                path = [(r + dr * i, c + dc * i) for i in range(n)]
                if subs == 0:
                    key = frozenset(path)
                    if key not in seen:        # a palindrome is reported once
                        seen.add(key)
                        exact.append((path, (dr, dc)))
                else:
                    doubtful.append((subs, -score, path, (dr, dc)))
    return exact, doubtful


def search_words(reading: ReadResult, words, tolerant=True):
    rows, cols = len(reading.cells), len(reading.cells[0])
    allowed, top, starts = _prepare(reading)
    results = []
    for word in words:
        if not word:
            results.append(WordMatch(word, False, False, [], None))
            continue
        max_subs = (1 if len(word) <= 4 else 2) if tolerant else 0
        exact, doubtful = _find_word(word, rows, cols, allowed, top, starts, max_subs)
        if exact:
            path, direction = exact[0]
            results.append(WordMatch(word, True, False, path, direction, [p for p, _ in exact[1:]]))
        elif doubtful:
            _, _, path, direction = min(doubtful)
            results.append(WordMatch(word, True, True, path, direction))
        else:
            results.append(WordMatch(word, False, False, [], None))
    return results
