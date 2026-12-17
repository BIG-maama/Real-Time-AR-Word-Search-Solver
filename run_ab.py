"""AR Word Search: person A (video, grid detection, warp, status bar) + person B
(letter reading, word search, voting) in ONE runnable file.

Put this file in the project root, next to the ar_wordsearch/ folder, and run:

    python run_ab.py                                   # laptop camera, words.txt
    python run_ab.py --source phone --phone-url http://192.168.43.1:8080/video
    python run_ab.py --source data/examples/example_2.jpg

It accepts every option of `python -m ar_wordsearch` (--mirror, --debug, --words ...).
The video loop, camera, keys and status bar are person A's; the reading, search and the
coloured lines are person B's code below. It needs nothing else from person B's files.
"""
import atexit
import glob
import os
import sys
import threading
from collections import defaultdict, deque
from functools import lru_cache

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ar_wordsearch.contracts import CellReading, ReadResult, State, WordMatch, word_color
from ar_wordsearch.words_io import read_words_file

# ======================================================================
# templates.py
# ======================================================================
SIZE = 32
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
FONTS = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX,
         cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX]

def normalize_glyph(mask):
    """White-on-black letter -> centred SIZE x SIZE image, aspect ratio kept."""
    ys, xs = np.nonzero(mask)
    out = np.zeros((SIZE, SIZE), np.uint8)
    if len(xs) == 0:
        return out
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    scale = (SIZE - 4) / max(crop.shape)
    w = max(1, round(crop.shape[1] * scale))
    h = max(1, round(crop.shape[0] * scale))
    y, x = (SIZE - h) // 2, (SIZE - w) // 2
    out[y:y + h, x:x + w] = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)
    return out

@lru_cache(maxsize=None)
def build_templates(folder="data/templates"):
    """List of (letter, image). Extra crops are files such as data/templates/A_1.png (black on white)."""
    templates = []
    for letter in LETTERS:
        for font in FONTS:
            for thickness in (5, 9):
                canvas = np.zeros((160, 160), np.uint8)
                cv2.putText(canvas, letter, (30, 125), font, 4, 255, thickness, cv2.LINE_AA)
                templates.append((letter, normalize_glyph((canvas > 127).astype(np.uint8) * 255)))
    for path in glob.glob(os.path.join(folder, "*.png")):
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        _, mask = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        templates.append((os.path.basename(path)[0].upper(), normalize_glyph(mask)))
    return templates


@lru_cache(maxsize=None)
def template_matrix(folder="data/templates"):
    """(letter index of every template, matrix of zero-mean unit-norm vectors) for fast matching."""
    templates = build_templates(folder)
    vectors = np.array([t.astype(np.float32).ravel() for _, t in templates])
    vectors -= vectors.mean(axis=1, keepdims=True)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-6)
    return np.array([LETTERS.index(letter) for letter, _ in templates]), vectors


# ======================================================================
# reader.py
# ======================================================================
HOLES = {"A": 1, "B": 2, "D": 1, "O": 1, "P": 1, "Q": 1, "R": 1}
HOLE_PENALTY = 0.06
EMPTY = [("?", 0.0)] * 3

def extract_letter(cell):
    """Return the normalized letter, or None for an empty cell."""
    margin = cell.shape[0] // 12  # cut away frame / cell lines
    inner = cell[margin:-margin, margin:-margin]
    if int(inner.max()) - int(inner.min()) < 50:
        return None
    # TODO: switch to preprocess.binarize once person A provides it
    _, mask = cv2.threshold(inner, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    best, best_area = None, 20  # smaller blobs are noise
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        touches = x == 0 or y == 0 or x + w == mask.shape[1] or y + h == mask.shape[0]
        if touches and min(w, h) < 6:  # leftover of a line
            continue
        if area > best_area:
            best, best_area = i, area
    if best is None:
        return None
    return normalize_glyph((labels == best).astype(np.uint8) * 255)

def count_holes(glyph):
    mask = (glyph > 127).astype(np.uint8)
    _, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    return 0 if hierarchy is None else int(sum(h[3] >= 0 for h in hierarchy[0]))

def read_cell(cell, use_holes=True):
    glyph = extract_letter(cell)
    if glyph is None:
        return CellReading(list(EMPTY))
    padded = cv2.copyMakeBorder(glyph, 2, 2, 2, 2, cv2.BORDER_CONSTANT)  # allow 2px shift
    # Template Matching (normalized correlation, same value as cv2.TM_CCOEFF_NORMED),
    # tried at every 2px shift and computed for all templates at once.
    owner, matrix = template_matrix()
    windows = sliding_window_view(padded, (SIZE, SIZE)).reshape(-1, SIZE * SIZE).astype(np.float32)
    windows -= windows.mean(axis=1, keepdims=True)
    windows /= np.maximum(np.linalg.norm(windows, axis=1, keepdims=True), 1e-6)
    best = np.full(len(LETTERS), -1.0)
    np.maximum.at(best, owner, (windows @ matrix.T).max(axis=0))
    scores = {letter: float(best[i]) for i, letter in enumerate(LETTERS)}
    if use_holes:
        holes = count_holes(glyph)
        for letter in scores:
            scores[letter] -= HOLE_PENALTY * abs(holes - HOLES.get(letter, 0))
    return CellReading(sorted(scores.items(), key=lambda s: -s[1])[:3])

def read_grid(grid, rotation=0, use_holes=True):
    """rotation = counter-clockwise degrees applied to each cell image."""
    k = rotation // 90
    cells = [[read_cell(np.ascontiguousarray(np.rot90(grid.cell_image(r, c), k)), use_holes)
              for c in range(grid.cols)] for r in range(grid.rows)]
    return ReadResult(cells, rotation)

def detect_rotation(grid, words):
    """The rotation with the most words found; mean confidence only breaks ties."""
    def quality(rotation):
        reading = read_grid(grid, rotation)
        found = sum(m.found and not m.doubtful for m in search_words(reading, words))
        confidence = np.mean([c.confidence for row in reading.cells for c in row])
        return found, confidence
    return max((0, 90, 180, 270), key=quality)


# ======================================================================
# search.py
# ======================================================================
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


# ======================================================================
# voting.py
# ======================================================================
class Voter:
    def __init__(self, window=7, min_frames=4):
        self.window, self.min_frames = window, min_frames
        self.reset()

    def reset(self):
        self.history = {}
        self.shape, self.rotation, self.frames = None, 0, 0
        self.changed = False
        self._letters = None

    @property
    def stable(self):
        return self.frames >= self.min_frames

    def add(self, reading, covered=frozenset()):
        shape = (len(reading.cells), len(reading.cells[0]))
        if shape != self.shape:
            self.reset()
            self.shape = shape
        self.rotation = reading.rotation
        self.frames += 1
        for r, row in enumerate(reading.cells):
            for c, cell in enumerate(row):
                if (r, c) not in covered and cell.letter != "?":
                    self.history.setdefault((r, c), deque(maxlen=self.window)).append(cell)

    def _vote(self, key):
        seen = self.history.get(key)
        if not seen:
            return CellReading([("?", 0.0)] * 3)
        totals = defaultdict(float)
        for cell in seen:
            for letter, score in cell.candidates:
                totals[letter] += score
        best = sorted(totals.items(), key=lambda s: -s[1])[:3]
        return CellReading([(letter, total / len(seen)) for letter, total in best])

    def result(self):
        rows, cols = self.shape
        cells = [[self._vote((r, c)) for c in range(cols)] for r in range(rows)]
        letters = [[cell.letter for cell in row] for row in cells]
        self.changed = letters != self._letters
        self._letters = letters
        return ReadResult(cells, self.rotation)

    def is_new_sheet(self, reading, limit=0.35):
        if self._letters is None:
            return False
        if (len(reading.cells), len(reading.cells[0])) != self.shape:
            return True
        pairs = [(old, new.letter) for olds, news in zip(self._letters, reading.cells)
                 for old, new in zip(olds, news) if old != "?" and new.letter != "?"]
        return bool(pairs) and sum(a != b for a, b in pairs) / len(pairs) > limit


# ======================================================================
# engine_b.py
# ======================================================================
READ_EVERY = 5      # start a new reading every N frames (when the previous one is done)
LOST_AFTER = 30     # frames without a grid before the sheet is forgotten


class ReadSearchEngine:
    is_stand_in = False

    def __init__(self, words, detector):
        self.words, self.detector = words, detector
        self.timings = {}
        self.reset()
        atexit.register(self._finish)

    def reset(self):
        self.voter, self.rotation, self.matches = Voter(), None, []
        self.state, self._grid, self._frames, self._missing = State.SEARCH, None, 0, 0
        self._worker, self._ready = None, None
        self._epoch = getattr(self, "_epoch", 0) + 1     # drops readings started before the reset

    def _finish(self):
        if self._worker is not None:                      # let a running reading end before Python exits
            self._worker.join(10)

    def _read(self, grid, epoch):
        try:
            if self.rotation is None:
                self.rotation = detect_rotation(grid, self.words)
            reading = read_grid(grid, self.rotation)
            if epoch == self._epoch:
                self._ready = reading
        except Exception as error:                        # never kill the video
            print(f"[reader] {error}")

    def step(self, packet):
        grid = self.detector.detect(packet, None if self._grid is None else self._grid.corners)
        self.timings = {"detect": self.detector.last_ms}
        if grid is None:
            self._missing += 1
            if self._missing > LOST_AFTER:
                self.reset()
            elif self._grid is not None:
                self.state = State.LOST
            return self.state, self.matches, None, set()
        self._missing, self._grid, self._frames = 0, grid, self._frames + 1

        reading, self._ready = self._ready, None
        if reading is not None:
            if self.voter.is_new_sheet(reading):          # another paper: start again
                self.reset()
                self._grid = grid
            else:
                self.voter.add(reading)
                if self.voter.stable:
                    result = self.voter.result()
                    if self.voter.changed:
                        self.matches = search_words(result, self.words)

        busy = self._worker is not None and self._worker.is_alive()
        if not busy and not packet.is_blurry and self._frames % READ_EVERY == 1:
            self._worker = threading.Thread(target=self._read, args=(grid, self._epoch), daemon=True)
            self._worker.start()

        self.state = State.TRACK if self.matches else (State.READ if self._frames > 1 else State.LOCK)
        return self.state, self.matches, grid, set()


def draw_matches(frame, grid, matches, covered=()):
    """Semi-transparent coloured line over every word found, on the camera frame."""
    if grid is None or not matches:
        return frame
    layer = frame.copy()
    for i, m in enumerate(matches):
        if m.found:
            a = tuple(int(v) for v in grid.cell_center_in_frame(*m.cells[0]))
            b = tuple(int(v) for v in grid.cell_center_in_frame(*m.cells[-1]))
            cv2.line(layer, a, b, word_color(i), 14, cv2.LINE_AA)
    return cv2.addWeighted(layer, 0.45, frame, 0.55, 0)

# ======================================================================
# glue: use person B's engine inside person A's application
# ======================================================================
def main(argv=None):
    from ar_wordsearch import app
    from ar_wordsearch.__main__ import main as app_main

    def make_engine(words, detector):
        return ReadSearchEngine(words, detector)

    app.make_engine = make_engine
    app._draw_overlay = draw_matches
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--source" not in argv:
        argv += ["--source", "laptop"]
    if "--words" not in argv:
        argv += ["--words", "words.txt"]
    return app_main(argv)


if __name__ == "__main__":
    sys.exit(main())
