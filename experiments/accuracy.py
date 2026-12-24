"""Letter accuracy of the reader against a known letter matrix (T1 experiments, person A).

Kept in its own small file (NumPy only) so that it can be tested without the whole package.
"""
from __future__ import annotations

import numpy as np


def letter_accuracy(grid, truth: list[str], read_grid) -> float:
    """Share of the cells whose best letter equals the true letter.

    grid       the detected GridResult (rows, cols, warped picture)
    truth      the letters AS PRINTED, one string per row (the paper may be seen turned by 90/180/270)
    read_grid  the reader of person B: read_grid(grid, rotation) -> ReadResult

    The sheet can be turned in the picture, so the 4 rotations of the cell images and the 4 turns of
    the true matrix are tried and the best score is kept (a wrong combination scores about 1/26 by chance,
    so the maximum is not flattered). 0.0 when the detected size does not fit the truth.
    """
    letters = np.array([list(row) for row in truth])
    rows, cols = letters.shape
    if (grid.rows, grid.cols) not in ((rows, cols), (cols, rows)):
        return 0.0
    best = 0.0
    for rotation in (0, 90, 180, 270):
        reading = read_grid(grid, rotation)
        read = np.array([[cell.letter for cell in row] for row in reading.cells])
        for turn in range(4):
            expected = np.rot90(letters, turn)
            if expected.shape == read.shape:
                best = max(best, float((expected == read).mean()))
    return best
