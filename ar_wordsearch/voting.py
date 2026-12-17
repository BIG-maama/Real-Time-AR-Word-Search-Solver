"""Stabilise letters over several frames and detect a replaced sheet."""
from collections import defaultdict, deque
from .contracts import CellReading, ReadResult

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
