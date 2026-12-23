"""B2, free-path words:  python -m ar_wordsearch_b2 --source laptop

The main project (ar_wordsearch) is not edited. This launcher replaces, only while it runs,
the parts of ar_wordsearch.app that differ: the search, the drawing and the key `n`.
It accepts the same options as ar_wordsearch. Its results go to ar_wordsearch_b2/output/.
"""
import sys
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch import app
from ar_wordsearch.__main__ import main
from ar_wordsearch.reader import read_grid
from ar_wordsearch.state import Backend, StateMachine

from .freepath import search_paths, select_paths
from .overlay import PathRenderer

HERE = Path(__file__).resolve().parent


def detect_rotation(grid, words):
    """Like reader.detect_rotation, but counting words with the free-path search."""
    best, best_key = 0, None
    for rotation in (0, 90, 180, 270):
        reading = read_grid(grid, rotation)
        found = sum(m.found and not m.doubtful for m in search_paths(reading, words))
        key = (found, float(np.mean([c.confidence for row in reading.cells for c in row])))
        if best_key is None or key > best_key:
            best, best_key = rotation, key
        if found == len(words):
            break
    return best


class Session:
    def __init__(self):
        self.choice, self.matches, self.renderer = 0, [], PathRenderer()

    def make_engine(self, words, detector):
        backend = Backend.default()
        backend.search_words = search_paths
        backend.detect_rotation = detect_rotation
        engine = StateMachine(words, backend)
        engine.is_stand_in = False
        return engine

    def draw(self, frame, grid, matches, covered):
        self.matches = matches
        return self.renderer.draw(frame, grid, select_paths(matches, self.choice), covered)

    def wait_key(self, delay):
        key = cv2.waitKey(delay)
        if key & 0xFF == ord("n"):
            self.choice += 1
            for m in self.matches:
                if m.found and m.alternatives:
                    total = len(m.alternatives) + 1
                    print(f"[path] {m.word}: {self.choice % total + 1}/{total}")
        elif key & 0xFF == ord("r"):
            self.choice = 0
        return key


class _Cv2WithKeys:
    """cv2 as seen by app.py, with our key handling added to waitKey."""
    def __init__(self, session):
        self.waitKey = session.wait_key

    def __getattr__(self, name):
        return getattr(cv2, name)


def run(argv=None):
    session = Session()
    app.make_engine = session.make_engine
    app._draw_overlay = session.draw
    app.cv2 = _Cv2WithKeys(session)
    defaults = ["--words", str(HERE / "words.txt"), "--results-dir", str(HERE / "output"),
                "--snapshots-dir", str(HERE / "output")]
    return main(defaults + (sys.argv[1:] if argv is None else argv))     # the user's options win


if __name__ == "__main__":
    sys.exit(run())
