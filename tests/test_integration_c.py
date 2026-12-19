"""Person C + A + B together: the real reader on a real photo (data/examples/example_1.png)."""
from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from ar_wordsearch.contracts import CellReading, ReadResult, State, WordMatch
from ar_wordsearch.detect import GridDetector
from ar_wordsearch.grid import warp_grid
from ar_wordsearch.overlay import draw_overlay
from ar_wordsearch.preprocess import Preprocessor
from ar_wordsearch.state import Backend, StateConfig, StateMachine
from tests.helpers_b import EXAMPLE_1, WORDS_FILE

reader = pytest.importorskip("ar_wordsearch.reader")


def _frame():
    image = cv2.imread(EXAMPLE_1)
    scale = 720 / image.shape[0]
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def test_real_reader_finds_the_words_without_freezing_the_video():
    from ar_wordsearch.search import load_words
    words = load_words(WORDS_FILE)
    frame, pre = _frame(), Preprocessor()
    machine = StateMachine(words, Backend.default(), StateConfig(async_reading=True))
    slowest, start = 0.0, time.time()
    for i in range(2000):
        t = time.perf_counter()
        state, matches, grid, covered = machine.step(pre(frame.copy(), i, i / 30))
        slowest = max(slowest, time.perf_counter() - t)
        if state is State.TRACK and any(m.found for m in matches):
            break
        time.sleep(0.02)                                   # a camera frame every ~20 ms
    assert state is State.TRACK and time.time() - start < 60
    assert sorted(m.word for m in matches if not m.found) == ["ROBOT"]    # the only word that is not in the grid
    assert slowest < 0.4                                   # the reading (0.5 s - 2 s) happened in the background
    out = frame.copy()
    draw_overlay(out, grid, matches, covered)
    assert np.abs(out.astype(int) - frame.astype(int)).max() > 30          # something was drawn


def test_read_timeout_without_any_reading_does_not_crash():
    """The real Voter has no result before its first reading; READ must still end safely."""
    from ar_wordsearch.search import load_words
    words = load_words(WORDS_FILE)
    frame, pre = _frame(), Preprocessor()
    machine = StateMachine(words, Backend.default(), StateConfig(async_reading=False, read_max_frames=6))
    i = 0
    while machine.state is not State.READ and i < 40:
        machine.step(pre(frame.copy(), i, 0))
        i += 1
    assert machine.state is State.READ
    for _ in range(10):                                       # only blurry frames: nothing is ever read
        packet = pre(frame.copy(), i, 0)
        packet.is_blurry = True
        machine.step(packet)
        i += 1
    assert machine.state is State.TRACK and not any(m.found for m in machine.matches)
