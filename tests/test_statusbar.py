import numpy as np

from ar_wordsearch.contracts import State, WordMatch, word_color
from ar_wordsearch.statusbar import draw_status


def test_bar_is_drawn_on_the_frame_itself_and_uses_word_colours():
    frame = np.full((720, 1280, 3), 200, np.uint8)
    words = ["CAMERA", "PIXEL", "ROBOT"]
    matches = [WordMatch("CAMERA", True, False, [(0, 0)], (0, 1)),
               WordMatch("PIXEL", True, True, [(1, 0)], (1, 0)),
               WordMatch("ROBOT", False, False, [], None)]
    out = draw_status(frame, words, matches, State.TRACK, 23.4)
    assert out is frame
    assert (frame[:300] == 200).all()                              # only the bottom changed
    bottom = frame[-110:]
    assert (bottom == np.array(word_color(0), np.uint8)).all(axis=2).any()   # CAMERA chip colour
    assert (bottom == np.array(word_color(1), np.uint8)).all(axis=2).any()   # PIXEL chip colour


def test_works_without_matches_and_wraps_long_word_lists():
    frame = np.full((480, 640, 3), 128, np.uint8)
    words = [f"LONGWORD{chr(65 + i)}{chr(65 + i)}" for i in range(10)]
    draw_status(frame, words, [], "SEARCH", 0.0)
    assert (frame != 128).any()
