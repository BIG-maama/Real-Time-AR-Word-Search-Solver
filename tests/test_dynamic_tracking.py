"""T4 dynamic tests (person C): the lines must stay on the right letters while the sheet moves fast,
for any grid size, and after the sheet disappears and comes back (even turned).

Truth comes from the synthetic video (tests/synth_motion.py): the error is the distance between where
the machine puts the centre of every cell and where that cell really is, in CELLS.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from ar_wordsearch.contracts import CELL_SIZE, State
from ar_wordsearch.preprocess import Preprocessor
from ar_wordsearch.state import StateMachine
from ar_wordsearch.tracking import project
from tests.synth_motion import MovingSheet
from tests.test_tracking import WORDS, FakeBackend, cfg


def fast_path(speed: float, n: int = 90, still: int = 20):
    """Smooth, fast, three-dimensional motion; `speed` = peak speed of the grid centre (px/frame)."""
    f = speed / (2 * np.pi * 120.0)
    out = [dict(angle=10, dx=0, dy=0, scale=1.0, tilt_deg=0)] * still
    for i in range(n):
        r = min(1.0, i / 12.0)
        ramp = r * r * (3 - 2 * r)
        out.append(dict(angle=10 + ramp * 35 * np.sin(2 * np.pi * f * i * 0.8),
                        dx=ramp * 120 * np.sin(2 * np.pi * f * i + 1.0),
                        dy=ramp * 70 * np.sin(2 * np.pi * f * i * 1.3 + 2.0),
                        scale=1.0 + ramp * 0.2 * np.sin(2 * np.pi * f * i * 0.7),
                        tilt_deg=ramp * 18 * np.sin(2 * np.pi * f * i * 0.9)))
    return out


def overlay_error_cells(grid, first_corners, first_pose, pose) -> float:
    """Mean distance (in cells) between the machine's cell centres and the true ones."""
    truth = project(pose @ np.linalg.inv(first_pose), first_corners)
    rect = np.float32([[0, 0], [grid.cols * CELL_SIZE, 0], [grid.cols * CELL_SIZE, grid.rows * CELL_SIZE],
                       [0, grid.rows * CELL_SIZE]])
    H_true = cv2.getPerspectiveTransform(rect, truth)
    centres = np.float32([[(c + .5) * CELL_SIZE, (r + .5) * CELL_SIZE]
                          for r in range(grid.rows) for c in range(grid.cols)])
    ours, theirs = project(grid.H_inv, centres), project(H_true, centres)
    cell_px = float(np.linalg.norm(truth[1] - truth[0]) / grid.cols)
    return float(np.linalg.norm(ours - theirs, axis=1).mean()) / cell_px


def play(sheet, params, **render):
    """Run the state machine; returns (machine, backend, list of (shown, error_in_cells))."""
    backend = FakeBackend(sheet.letters)
    machine = StateMachine(WORDS, backend, cfg())
    pre = Preprocessor()
    poses = [sheet.pose(**p) for p in params]
    first = None
    log, prev = [], poses[0]
    for i, pose in enumerate(poses):
        speed = float(np.linalg.norm(sheet.corners(pose) - sheet.corners(prev), axis=1).mean())
        frame = sheet.render(pose, noise=2, seed=i, motion_blur=int(min(21, speed / 2)), **render)
        state, matches, grid, _ = machine.step(pre(frame, i, i / 15))
        prev = pose
        if grid is None:
            log.append((False, 0.0))
            continue
        if first is None:
            first = (grid.corners.copy(), pose)
        shown = any(m.found for m in matches)
        log.append((shown, overlay_error_cells(grid, first[0], first[1], pose) if shown else 0.0))
    return machine, backend, log


def summarize(log, skip=20):
    tail = log[skip:]
    shown = sum(1 for s, _ in tail if s)
    wrong = sum(1 for s, e in tail if s and e > 0.35)
    return shown / len(tail), wrong / len(tail)


def test_lines_stay_on_the_letters_when_the_sheet_moves_fast():
    sheet = MovingSheet(10, 10, seed=3)
    _, _, log = play(sheet, fast_path(40))
    shown, wrong = summarize(log)
    assert wrong <= 0.02, f"lines drawn on a wrong letter in {wrong:.0%} of the frames"
    assert shown >= 0.85, f"words visible in only {shown:.0%} of the frames"


@pytest.mark.parametrize("rows,cols", [(8, 8), (12, 12), (9, 13), (16, 16)])
def test_any_grid_size_is_followed(rows, cols):
    sheet = MovingSheet(rows, cols, seed=5)
    _, _, log = play(sheet, fast_path(22, n=70))
    shown, wrong = summarize(log)
    assert wrong <= 0.02 and shown >= 0.9, (shown, wrong)


def test_the_same_sheet_comes_back_turned_and_keeps_its_words():
    """The sheet leaves the picture and returns rotated by 90 degrees: the words must still sit on the
    right cells and the letters must not be read again."""
    sheet = MovingSheet(10, 10, seed=4)
    base = dict(angle=10, dx=0, dy=0, scale=1.0, tilt_deg=0)
    away = dict(base, dx=4000)
    back = dict(base, angle=100, dx=40, dy=10)
    params = [base] * 25 + [away] * 6 + [back] * 25
    machine, backend, log = play(sheet, params)
    reads_before = backend.reads
    assert machine.state in (State.TRACK, State.READ, State.LOCK)
    assert any(m.found for m in machine.matches)
    # the grid must keep the labelling of the first lock: corner k is still the same physical corner
    pose0, pose1 = sheet.pose(**base), sheet.pose(**back)
    expected = project(pose1 @ np.linalg.inv(pose0), sheet.corners(pose0))
    first_lock = min(np.linalg.norm(machine.grid.corners - np.roll(expected, -k, axis=0), axis=1).mean()
                     for k in range(4))
    exact = np.linalg.norm(machine.grid.corners - expected, axis=1).mean()
    tol = 0.15 * np.linalg.norm(expected[1] - expected[0]) / machine.grid.cols
    assert first_lock < tol
    assert exact < tol, "the sheet came back with another orientation: the found words would be on the wrong cells"
    assert reads_before == backend.reads


def test_a_bigger_sheet_replaces_the_old_one():
    small = MovingSheet(8, 8, seed=1)
    big = MovingSheet(14, 14, seed=2)
    backend = FakeBackend(small.letters)
    machine = StateMachine(WORDS, backend, cfg())
    pre = Preprocessor()
    base = dict(angle=5, dx=0, dy=0, scale=1.0, tilt_deg=0)
    for i in range(25):
        machine.step(pre(small.render(small.pose(**base), noise=2, seed=i), i, i / 15))
    assert (machine.rows, machine.cols) == (8, 8)
    backend.letters = big.letters
    for i in range(70):
        machine.step(pre(big.render(big.pose(**base), noise=2, seed=i), i, i / 15))
    assert (machine.rows, machine.cols) == (14, 14)
    assert machine.state is State.TRACK
