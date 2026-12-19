"""T5 tests (person C): the AR overlay and the projection error."""
from __future__ import annotations

import numpy as np
import pytest

from ar_wordsearch.contracts import CELL_SIZE, WordMatch, word_color
from ar_wordsearch.detect import GridDetector
from ar_wordsearch.overlay import OverlayRenderer, draw_overlay, draw_word, projection_error
from ar_wordsearch.preprocess import Preprocessor
from tests.fakes import fake_grid
from tests.synth_motion import MovingSheet


def _differs(a, b, point, radius=2) -> bool:
    x, y = int(round(point[0])), int(round(point[1]))
    patch = (slice(y - radius, y + radius + 1), slice(x - radius, x + radius + 1))
    return bool(np.abs(a[patch].astype(int) - b[patch].astype(int)).max() > 12)


@pytest.fixture(scope="module")
def tilted():
    """A rotated and tilted sheet, its detected grid, and the clean frame."""
    sheet = MovingSheet(10, 10, seed=3)
    pose = sheet.pose(angle=25, tilt_deg=30, dx=20)
    frame = sheet.render(pose, noise=2)
    grid = GridDetector().detect(Preprocessor()(frame, 0, 0))
    return sheet, pose, frame, grid


def test_the_line_runs_through_the_cells_of_the_word_and_nowhere_else(tilted):
    sheet, pose, frame, grid = tilted
    cells = [(2, c) for c in range(1, 7)]
    out = frame.copy()
    draw_overlay(out, grid, [WordMatch("W", True, False, cells, (0, 1))], set())
    for cell in cells:
        assert _differs(out, frame, grid.cell_center_in_frame(*cell))
    for cell in [(4, 3), (0, 9), (9, 0), (2, 8)]:                 # not on the word
        assert not _differs(out, frame, grid.cell_center_in_frame(*cell))
    assert np.array_equal(out[:30], frame[:30])                   # far from the grid: untouched


def test_word_colour_follows_the_word_order(tilted):
    sheet, pose, frame, grid = tilted
    matches = [WordMatch("A", False, False, [], None),
               WordMatch("B", True, False, [(3, c) for c in range(0, 5)], (0, 1))]
    out = frame.copy()
    draw_overlay(out, grid, matches, set())
    x, y = (int(round(v)) for v in grid.cell_center_in_frame(3, 2))
    shift = out[y - 1:y + 2, x - 1:x + 2].astype(int).mean(axis=(0, 1)) - frame[y - 1:y + 2, x - 1:x + 2].astype(int).mean(axis=(0, 1))
    wanted = np.array(word_color(1), float) - frame[y - 1:y + 2, x - 1:x + 2].astype(int).mean(axis=(0, 1))
    assert np.dot(shift, wanted) > 0                              # moved towards the colour of word number 1


def test_the_line_stops_at_covered_cells_and_goes_on_behind_them(tilted):
    sheet, pose, frame, grid = tilted
    cells = [(5, c) for c in range(0, 10)]
    out = frame.copy()
    draw_overlay(out, grid, [WordMatch("W", True, False, cells, (0, 1))], {(5, 4), (5, 5)})
    assert _differs(out, frame, grid.cell_center_in_frame(5, 2))
    assert not _differs(out, frame, grid.cell_center_in_frame(5, 4))
    assert not _differs(out, frame, grid.cell_center_in_frame(5, 5))
    assert _differs(out, frame, grid.cell_center_in_frame(5, 7))


def test_a_doubtful_word_is_paler(tilted):
    sheet, pose, frame, grid = tilted
    cells = [(3, c) for c in range(0, 6)]
    sure, doubt = frame.copy(), frame.copy()
    draw_overlay(sure, grid, [WordMatch("W", True, False, cells, (0, 1))], set())
    draw_overlay(doubt, grid, [WordMatch("W", True, True, cells, (0, 1))], set())
    x, y = (int(round(v)) for v in grid.cell_center_in_frame(3, 2))
    change = lambda img: float(np.abs(img[y - 1:y + 2, x - 1:x + 2].astype(int) - frame[y - 1:y + 2, x - 1:x + 2].astype(int)).mean())  # noqa: E731
    assert 0 < change(doubt) < change(sure)


def test_nothing_is_drawn_without_a_grid_or_without_found_words(tilted):
    sheet, pose, frame, grid = tilted
    for g, m in ((None, [WordMatch("W", True, False, [(0, 0), (0, 1)], (0, 1))]),
                 (grid, [WordMatch("W", False, False, [], None)]), (grid, [])):
        out = frame.copy()
        assert draw_overlay(out, g, m, set()) is None
        assert np.array_equal(out, frame)


def test_draw_overlay_returns_none_so_that_app_py_can_write_or_frame(tilted):
    sheet, pose, frame, grid = tilted
    out = frame.copy()
    result = draw_overlay(out, grid, [WordMatch("W", True, False, [(1, 1), (1, 2)], (0, 1))], set())
    assert result is None and (result or out) is out


def test_the_layer_is_redrawn_only_when_the_results_change(tilted):
    sheet, pose, frame, grid = tilted
    renderer = OverlayRenderer()
    one = [WordMatch("W", True, False, [(1, c) for c in range(5)], (0, 1))]
    for _ in range(5):
        renderer.draw(frame.copy(), grid, one, set())
    assert renderer.redraws == 1
    renderer.draw(frame.copy(), grid, one, {(1, 2), (1, 3)})      # a hand arrives (a lone cell is ignored)
    assert renderer.redraws == 2
    renderer.draw(frame.copy(), grid, one + [WordMatch("X", True, False, [(4, 4), (5, 5)], (1, 1))], {(1, 2), (1, 3)})
    assert renderer.redraws == 3


def test_a_grid_partly_outside_the_picture_does_not_crash():
    grid = fake_grid()
    frame = np.full((300, 300, 3), 200, np.uint8)                 # the fake grid lies mostly outside
    draw_overlay(frame, grid, [WordMatch("W", True, False, [(0, 0), (0, 1), (0, 2)], (0, 1))], set())
    far = np.full((100, 100, 3), 200, np.uint8)
    draw_overlay(far, grid, [WordMatch("W", True, False, [(0, 0), (0, 1)], (0, 1))], set())
    assert np.array_equal(far, np.full((100, 100, 3), 200, np.uint8))


def test_a_bent_path_can_be_drawn():
    canvas = np.zeros((5 * CELL_SIZE, 5 * CELL_SIZE, 4), np.uint8)
    draw_word(canvas, [(0, 0), (0, 1), (1, 2), (2, 2), (3, 1)], (0, 0, 255), 0.5)
    assert canvas[:, :, 3].max() > 100 and canvas[3 * CELL_SIZE + 32, 1 * CELL_SIZE + 32, 3] > 100


def test_projection_error_is_zero_for_the_true_corners_and_grows_with_a_shift(tilted):
    sheet, pose, frame, grid = tilted
    exact = projection_error(grid, grid.corners)
    assert exact["corner_max"] < 1e-3 and exact["centre_max"] < 1e-3
    moved = projection_error(grid, grid.corners + np.float32([3, 4]))
    assert moved["corner_mean"] == pytest.approx(5.0, abs=1e-3)
    assert moved["centre_mean"] == pytest.approx(5.0, abs=0.5)