"""Cell image -> letter candidates, and grid orientation.

Same results as the original version, much faster: instead of calling
cv2.matchTemplate once per (cell x template) - 200+ calls per cell - all the
cells are matched against all the templates with ONE matrix product
(zero-mean normalised correlation == TM_CCOEFF_NORMED, for every +-2 px shift).
"""
from functools import lru_cache

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .contracts import CellReading, ReadResult
from .search import search_words
from .templates import SIZE, build_templates, normalize_glyph

HOLES = {"A": 1, "B": 2, "D": 1, "O": 1, "P": 1, "Q": 1, "R": 1}
HOLE_PENALTY = 0.06
EMPTY = [("?", 0.0)] * 3
SHIFT = 2                     # the glyph may sit +-2 px away from the template


def extract_letter(cell):
    """Return the normalized letter, or None for an empty cell."""
    margin = cell.shape[0] // 12  # cut away frame / cell lines
    inner = cell[margin:-margin, margin:-margin]
    if int(inner.max()) - int(inner.min()) < 50:
        return None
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


@lru_cache(maxsize=None)
def _bank():
    """All templates as one matrix (zero mean, unit norm), grouped by letter."""
    templates = build_templates()
    order = {}
    for letter, _ in templates:
        order.setdefault(letter, len(order))
    idx = sorted(range(len(templates)), key=lambda i: order[templates[i][0]])   # stable
    matrix = np.stack([templates[i][1].ravel() for i in idx]).astype(np.float32)
    matrix -= matrix.mean(axis=1, keepdims=True)
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-6)
    ids = np.array([order[templates[i][0]] for i in idx])
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    letters = list(order)
    expected_holes = np.array([HOLES.get(letter, 0) for letter in letters], np.float32)
    return np.ascontiguousarray(matrix.T), starts, letters, expected_holes


def _match(glyphs, use_holes):
    """(B, letters) score matrix for B normalised glyphs."""
    bank, starts, letters, expected_holes = _bank()
    padded = np.pad(np.stack(glyphs), ((0, 0), (SHIFT, SHIFT), (SHIFT, SHIFT)))
    windows = sliding_window_view(padded, (SIZE, SIZE), axis=(1, 2))        # (B, 5, 5, 32, 32)
    shifts = windows.shape[1] * windows.shape[2]
    x = windows.reshape(-1, SIZE * SIZE).astype(np.float32)
    x -= x.mean(axis=1, keepdims=True)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
    scores = (x @ bank).reshape(len(glyphs), shifts, -1).max(axis=1)          # best shift per template
    scores = np.maximum.reduceat(scores, starts, axis=1)                      # best template per letter
    if use_holes:
        holes = np.array([count_holes(g) for g in glyphs], np.float32)
        scores = scores - HOLE_PENALTY * np.abs(holes[:, None] - expected_holes[None, :])
    return scores, letters


def read_cells(images, use_holes=True):
    """CellReading for each cell image (a list), all matched in one go."""
    out = [None] * len(images)
    glyphs, where = [], []
    for i, image in enumerate(images):
        glyph = extract_letter(image)
        if glyph is None:
            out[i] = CellReading(list(EMPTY))
        else:
            glyphs.append(glyph)
            where.append(i)
    if glyphs:
        scores, letters = _match(glyphs, use_holes)
        best3 = np.argsort(-scores, axis=1, kind="stable")[:, :3]
        for i, row, picks in zip(where, scores.tolist(), best3.tolist()):
            out[i] = CellReading([(letters[j], row[j]) for j in picks])
    return out


def read_cell(cell, use_holes=True):
    return read_cells([cell], use_holes)[0]


def read_grid(grid, rotation=0, use_holes=True):
    """rotation = counter-clockwise degrees applied to each cell image."""
    k = rotation // 90
    images = [np.ascontiguousarray(np.rot90(grid.cell_image(r, c), k))
              for r in range(grid.rows) for c in range(grid.cols)]
    flat = read_cells(images, use_holes)
    cells = [flat[r * grid.cols:(r + 1) * grid.cols] for r in range(grid.rows)]
    return ReadResult(cells, rotation)


def detect_rotation(grid, words):
    """The rotation with the most words found; mean confidence only breaks ties.

    Stops as soon as a rotation finds every word (no other rotation can find more)."""
    best, best_key = 0, None
    for rotation in (0, 90, 180, 270):
        reading = read_grid(grid, rotation)
        found = sum(m.found and not m.doubtful for m in search_words(reading, words))
        confidence = float(np.mean([c.confidence for row in reading.cells for c in row]))
        key = (found, confidence)
        if best_key is None or key > best_key:
            best, best_key = rotation, key
        if found == len(words):
            break
    return best
