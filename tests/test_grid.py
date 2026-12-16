"""Grid detection (T2): rows/columns, corners, rejection, cell map, warp."""
import time

import cv2
import numpy as np
import pytest

from ar_wordsearch.contracts import CELL_SIZE
from ar_wordsearch.detect import GridDetector, detect_grid
from ar_wordsearch.grid import align_to_reference, order_corners, warp_grid
from ar_wordsearch.preprocess import Preprocessor
from tests.fakes import (CORNERS, fake_no_grid_packet, fake_packet, fake_packet_with_paper,
                         fake_rotated)
from tests.synth import make_scene, no_grid_scene

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def _example(name):
    img = cv2.imread(str(ROOT / "data" / "examples" / name))
    assert img is not None, name
    if img.shape[1] > 1280:
        img = cv2.resize(img, (1280, int(img.shape[0] * 1280 / img.shape[1])), interpolation=cv2.INTER_AREA)
    return img


def _max_corner_error(found, truth):
    aligned, _ = align_to_reference(np.asarray(found, np.float32), order_corners(truth))
    return float(np.linalg.norm(aligned - order_corners(truth), axis=1).max())


# ---------------- real examples ----------------
def test_example_1_is_10x10():
    grid = GridDetector().detect(Preprocessor()(_example("example_1.png")))
    assert grid is not None and (grid.rows, grid.cols) == (10, 10)
    assert grid.warped.shape == (10 * CELL_SIZE, 10 * CELL_SIZE)


def test_example_2_tilted_is_12x12():
    grid = GridDetector().detect(Preprocessor()(_example("example_2.jpg")))
    assert grid is not None and (grid.rows, grid.cols) == (12, 12)


# ---------------- fake scene ----------------
def test_fake_packet_8x8_and_corners():
    grid = detect_grid(fake_packet())
    assert grid is not None and (grid.rows, grid.cols) == (8, 8)
    # fake letters are left-aligned in their cells, so the letter lattice sits a few px off the drawn frame
    assert _max_corner_error(grid.corners, CORNERS) < 6.0


@pytest.mark.parametrize("k", [1, 2, 3])
def test_fake_rotated_is_still_8x8(k):
    grid = detect_grid(fake_rotated(k))
    assert grid is not None and (grid.rows, grid.cols) == (8, 8)


def test_paper_edge_is_not_chosen_instead_of_the_grid():
    packet = fake_packet_with_paper()
    grid = GridDetector().detect(Preprocessor("none")(packet.frame))
    assert grid is not None and (grid.rows, grid.cols) == (8, 8)
    assert _max_corner_error(grid.corners, CORNERS) < 6.0


# ---------------- sizes 8..16, any rotation ----------------
@pytest.mark.parametrize("rows,cols,seed", [(8, 8, 1), (9, 9, 2), (12, 12, 3), (14, 14, 4), (16, 16, 5), (8, 13, 6), (15, 10, 7)])
def test_unknown_size_and_rotation(rows, cols, seed):
    frame, _, truth = make_scene(rows, cols, seed, noise=3.0, gradient=0.2)
    grid = GridDetector().detect(Preprocessor()(frame))
    assert grid is not None
    assert sorted((grid.rows, grid.cols)) == sorted((rows, cols))
    assert _max_corner_error(grid.corners, truth) < 9.0


def test_detection_rate_on_random_scenes():
    good = 0
    total = 24
    for seed in range(total):
        rng = np.random.default_rng(seed)
        rows = int(rng.integers(8, 17))
        cols = rows if seed % 3 else int(rng.integers(8, 17))
        frame, _, truth = make_scene(rows, cols, seed, noise=(seed % 4) * 3.0, gradient=0.25 * (seed % 2))
        grid = GridDetector().detect(Preprocessor()(frame))
        if grid is not None and sorted((grid.rows, grid.cols)) == sorted((rows, cols)) \
                and _max_corner_error(grid.corners, truth) < 9.0:
            good += 1
    assert good >= int(0.9 * total)


# ---------------- rejection ----------------
@pytest.mark.parametrize("kind", ["blank", "wood", "text", "empty_frame"])
def test_no_grid_is_rejected(kind):
    assert GridDetector().detect(Preprocessor()(no_grid_scene(kind))) is None


def test_text_page_is_rejected():
    assert detect_grid(fake_no_grid_packet()) is None


# ---------------- corner labelling ----------------
def test_order_corners_is_clockwise_and_rotation_independent():
    base = np.float32([[100, 100], [300, 110], [310, 260], [90, 250]])      # TL TR BR BL
    for shuffle in ([2, 0, 3, 1], [1, 3, 0, 2]):
        ordered = order_corners(base[shuffle])
        assert np.allclose(ordered, base, atol=1e-3)
    a, b = ordered[1] - ordered[0], ordered[2] - ordered[1]
    cross = a[0] * b[1] - a[1] * b[0]
    assert cross > 0                                                         # clockwise on screen


def test_ref_corners_keeps_the_same_physical_corner_and_the_size():
    """The paper turns from 40 to 50 degrees between two frames: without a reference the
    labelling jumps by one corner (rows and columns swap); with the previous corners it does not."""
    f1, _, truth1 = make_scene(8, 12, 11, angle=40, grid_width=420)
    f2, _, truth2 = make_scene(8, 12, 11, angle=50, grid_width=420)          # truth in sheet order
    det = GridDetector()
    first = det.detect(Preprocessor()(f1))
    assert first is not None and (first.rows, first.cols) == (8, 12)
    free = det.detect(Preprocessor()(f2))
    assert free is not None and (free.rows, free.cols) == (12, 8)
    tracked = det.detect(Preprocessor()(f2), ref_corners=first.corners)
    assert tracked is not None and (tracked.rows, tracked.cols) == (8, 12)
    assert np.linalg.norm(tracked.corners - truth2, axis=1).max() < 9.0      # sheet order kept


# ---------------- warp and cell map ----------------
def test_warp_grid_reproduces_detect_result():
    packet = Preprocessor()(_example("example_2.jpg"))
    grid = GridDetector().detect(packet)
    again = warp_grid(packet, grid.corners, grid.rows, grid.cols)
    assert np.array_equal(again.warped, grid.warped)
    assert np.allclose(again.H @ again.H_inv, np.eye(3), atol=1e-6)


def test_cell_centres_and_neighbors():
    grid = detect_grid(fake_packet())
    x, y = grid.cell_center_in_frame(0, 0)
    assert abs(x - (384 + CELL_SIZE / 2)) < 6 and abs(y - (104 + CELL_SIZE / 2)) < 6
    x, y = grid.cell_center_in_frame(7, 7)
    assert abs(x - (896 - CELL_SIZE / 2)) < 6 and abs(y - (616 - CELL_SIZE / 2)) < 6
    assert len(grid.neighbors(0, 0)) == 3
    assert len(grid.neighbors(0, 3)) == 5
    assert len(grid.neighbors(3, 3)) == 8
    assert (3, 4) in grid.neighbors(3, 3) and (3, 3) not in grid.neighbors(3, 3)


def test_detection_is_fast_enough_for_search_state():
    packet = Preprocessor()(_example("example_2.jpg"))
    det = GridDetector()
    det.detect(packet)
    start = time.perf_counter()
    for _ in range(5):
        det.detect(packet)
    assert (time.perf_counter() - start) / 5 < 0.25
