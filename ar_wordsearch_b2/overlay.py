"""The normal overlay plus the direction marks of a bent word (ring = start, arrow = end)."""
import cv2
import numpy as np

from ar_wordsearch.contracts import CELL_SIZE, word_color
from ar_wordsearch.overlay import OverlayRenderer


def _centre(cell):
    r, c = cell
    return np.array([(c + 0.5) * CELL_SIZE, (r + 0.5) * CELL_SIZE])


def draw_path_ends(canvas, cells, color, covered):
    if len(cells) < 2:
        return
    value = (color[0], color[1], color[2], 255)
    first, before, last = cells[0], cells[-2], cells[-1]
    if first not in covered:
        cv2.circle(canvas, tuple(int(v) for v in _centre(first)), int(CELL_SIZE * 0.42), value, 4, cv2.LINE_AA)
    if last not in covered and before not in covered:
        a, b = _centre(before), _centre(last)
        unit = (b - a) / np.linalg.norm(b - a)
        side = np.array([-unit[1], unit[0]])
        tip = b + unit * CELL_SIZE * 0.45
        base = tip - unit * CELL_SIZE * 0.32
        head = np.array([tip, base + side * CELL_SIZE * 0.22, base - side * CELL_SIZE * 0.22])
        cv2.fillConvexPoly(canvas, np.round(head).astype(np.int32), value, cv2.LINE_AA)


class PathRenderer(OverlayRenderer):
    def canvas(self, grid, matches, covered):
        before = self.redraws
        canvas = super().canvas(grid, matches, covered)
        if self.redraws != before:                  # add the marks only to a freshly drawn canvas
            for index, m in enumerate(matches):
                if m.found and m.cells:
                    draw_path_ends(canvas, m.cells, word_color(index), covered)
        return canvas
