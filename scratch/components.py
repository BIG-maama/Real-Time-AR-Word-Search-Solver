"""T6 (B/C) - Connected Components Labeling from scratch. NumPy only.

No OpenCV in this file. In the project cv2.connectedComponentsWithStats separates a letter
from its background and from leftover frame lines (reader.py, grid.py); here we rebuild it.

Result (same layout as cv2.connectedComponentsWithStats):
    count      number of labels, the background (label 0) included
    labels     int32 image, 0 = background, 1..count-1 = the components in raster order
               (component 1 is the one whose first pixel comes first when reading row by row).
               OpenCV uses the same numbering for 4-connectivity; for 8-connectivity it numbers
               in the order of a 2 x 2 block scan, so only the NUMBERS differ - the pixels of
               every component, its area, box and centroid are identical (see check_b.py).
    stats      (count, 5) int32: LEFT, TOP, WIDTH, HEIGHT, AREA
    centroids  (count, 2) float64: x, y of the centre of mass

Algorithm: run-based two-pass labeling with union-find
------------------------------------------------------
The classic two-pass algorithm visits every pixel and looks at its already visited neighbours
(left, up, and the two upper diagonals for 8-connectivity). We do the same thing on RUNS:

  pass 0  a run is a maximal horizontal stretch of foreground pixels. All the runs of the
          image are found at once with one np.diff (no loop over pixels).
  pass 1  two runs of NEIGHBOURING rows touch if their column ranges overlap (8-connectivity:
          overlap or touch diagonally; 4-connectivity: overlap). All the touching pairs are
          found with np.searchsorted. Every pair is an "equivalence": the two runs are the same
          component. Union-find (with path compression) merges the equivalences; the smallest
          run index is always kept as the root.
  pass 2  every run gets the number of its root, renumbered 1, 2, 3... in raster order, and the
          label image is filled with one fancy-indexing assignment.
  stats   area, bounding box and centroid come from the runs (np.bincount / np.minimum.at),
          not from the pixels.

The only Python loop is over the touching PAIRS of runs (hundreds or a few thousands for a
letter grid), never over the pixels.
"""
from __future__ import annotations

import numpy as np

LEFT, TOP, WIDTH, HEIGHT, AREA = range(5)


def _find_runs(foreground: np.ndarray):
    """(row, first column, last column) of every horizontal run, in raster order."""
    h, w = foreground.shape
    padded = np.zeros((h, w + 2), np.int8)
    padded[:, 1:-1] = foreground
    change = np.diff(padded, axis=1)                    # +1 where a run starts, -1 just after it ends
    rows, starts = np.nonzero(change == 1)
    _, after = np.nonzero(change == -1)                 # same order as the starts (raster order)
    return rows.astype(np.int64), starts.astype(np.int64), (after - 1).astype(np.int64)


def _touching_pairs(rows, starts, ends, width: int, connectivity: int):
    """Indices (a, b) of the runs a (row y) and b (row y + 1) that belong to the same component."""
    reach = 1 if connectivity == 8 else 0
    k = width + 3                                       # row stride of the sort keys (bigger than any column)
    start_key = rows * k + starts
    end_key = rows * k + ends
    lo = np.searchsorted(end_key, (rows + 1) * k + starts - reach, side="left")     # first b ending late enough
    hi = np.searchsorted(start_key, (rows + 1) * k + ends + reach, side="right")    # one past the last b starting early enough
    count = np.maximum(hi - lo, 0)
    total = int(count.sum())
    a = np.repeat(np.arange(len(rows)), count)
    first = np.cumsum(count) - count
    b = np.arange(total) - np.repeat(first, count) + np.repeat(lo, count)
    return a, b


def _union_find(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Root of every item; the root is the smallest index of its group."""
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]               # path compression (halving)
            i = parent[i]
        return i

    for x, y in zip(a.tolist(), b.tolist()):
        rx, ry = find(x), find(y)
        if rx != ry:
            if rx < ry:
                parent[ry] = rx
            else:
                parent[rx] = ry
    roots = np.asarray(parent, np.int64)
    while True:                                         # pointer jumping: every item points to its root
        jumped = roots[roots]
        if np.array_equal(jumped, roots):
            return roots
        roots = jumped


def connected_components(binary: np.ndarray, connectivity: int = 8):
    """Label the non-zero pixels of a 2D image. Returns (count, labels, stats, centroids)."""
    image = np.asarray(binary)
    if image.ndim != 2:
        raise ValueError("expected a 2D (binary) image")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    h, w = image.shape
    foreground = image != 0

    labels = np.zeros((h, w), np.int32)
    rows, starts, ends = _find_runs(foreground)
    n = len(rows)

    if n == 0:
        stats = np.zeros((1, 5), np.int32)
        stats[0] = (0, 0, w, h, h * w) if h * w else 0
        centroids = np.array([[(w - 1) / 2.0, (h - 1) / 2.0]]) if h * w else np.zeros((1, 2))
        return 1, labels, stats, centroids

    a, b = _touching_pairs(rows, starts, ends, w, connectivity)
    roots = _union_find(n, a, b)
    _, run_label = np.unique(roots, return_inverse=True)
    run_label = run_label.astype(np.int64) + 1          # roots are sorted = raster order of the first run
    count = int(run_label.max()) + 1

    # --- pass 2: write the labels (one assignment for all the runs) ---
    lengths = ends - starts + 1
    first = np.cumsum(lengths) - lengths
    flat = np.arange(int(lengths.sum())) - np.repeat(first, lengths) + np.repeat(rows * w + starts, lengths)
    labels.reshape(-1)[flat] = np.repeat(run_label, lengths).astype(np.int32)

    # --- statistics from the runs ---
    area = np.bincount(run_label, weights=lengths, minlength=count)
    left = np.full(count, w, np.int64)
    right = np.zeros(count, np.int64)
    top = np.full(count, h, np.int64)
    bottom = np.zeros(count, np.int64)
    np.minimum.at(left, run_label, starts)
    np.maximum.at(right, run_label, ends)
    np.minimum.at(top, run_label, rows)
    np.maximum.at(bottom, run_label, rows)
    sum_x = np.bincount(run_label, weights=lengths * (starts + ends) / 2.0, minlength=count)
    sum_y = np.bincount(run_label, weights=lengths * rows, minlength=count)

    stats = np.zeros((count, 5), np.int32)
    stats[:, LEFT], stats[:, TOP] = left, top
    stats[:, WIDTH], stats[:, HEIGHT] = right - left + 1, bottom - top + 1
    stats[:, AREA] = area
    centroids = np.zeros((count, 2))
    centroids[1:, 0] = sum_x[1:] / area[1:]
    centroids[1:, 1] = sum_y[1:] / area[1:]

    background = ~foreground                             # label 0: the background is described the same way
    if background.any():
        ys, xs = np.nonzero(background)
        stats[0] = (xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1, len(xs))
        centroids[0] = (xs.mean(), ys.mean())
    else:                                                # no background pixel at all: an empty box, area 0
        stats[0] = 0
        centroids[0] = 0.0
    return count, labels, stats, centroids


def component_mask(labels: np.ndarray, label: int) -> np.ndarray:
    """uint8 0/255 mask of one component (what reader.py needs to cut one letter out)."""
    return (labels == label).astype(np.uint8) * 255
