"""Cell image -> letter candidates, and grid orientation."""
import cv2
import numpy as np
from .contracts import CellReading, ReadResult
from .search import search_words
from .templates import build_templates, normalize_glyph

HOLES = {"A": 1, "B": 2, "D": 1, "O": 1, "P": 1, "Q": 1, "R": 1}
HOLE_PENALTY = 0.06
EMPTY = [("?", 0.0)] * 3

def extract_letter(cell):
    """Return the normalized letter, or None for an empty cell."""
    margin = cell.shape[0] // 12  # cut away frame / cell lines
    inner = cell[margin:-margin, margin:-margin]
    if int(inner.max()) - int(inner.min()) < 50:
        return None
    # TODO: switch to preprocess.binarize once person A provides it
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

def read_cell(cell, use_holes=True):
    glyph = extract_letter(cell)
    if glyph is None:
        return CellReading(list(EMPTY))
    padded = cv2.copyMakeBorder(glyph, 2, 2, 2, 2, cv2.BORDER_CONSTANT)  # allow 2px shift
    scores = {}
    for letter, template in build_templates():
        value = float(cv2.matchTemplate(padded, template, cv2.TM_CCOEFF_NORMED).max())
        scores[letter] = max(value, scores.get(letter, -1.0))
    if use_holes:
        holes = count_holes(glyph)
        for letter in scores:
            scores[letter] -= HOLE_PENALTY * abs(holes - HOLES.get(letter, 0))
    return CellReading(sorted(scores.items(), key=lambda s: -s[1])[:3])

def read_grid(grid, rotation=0, use_holes=True):
    """rotation = counter-clockwise degrees applied to each cell image."""
    k = rotation // 90
    cells = [[read_cell(np.ascontiguousarray(np.rot90(grid.cell_image(r, c), k)), use_holes)
              for c in range(grid.cols)] for r in range(grid.rows)]
    return ReadResult(cells, rotation)

def detect_rotation(grid, words):
    """The rotation with the most words found; mean confidence only breaks ties."""
    def quality(rotation):
        reading = read_grid(grid, rotation)
        found = sum(m.found and not m.doubtful for m in search_words(reading, words))
        confidence = np.mean([c.confidence for row in reading.cells for c in row])
        return found, confidence
    return max((0, 90, 180, 270), key=quality)
