"""T5 - draw the found words on the video as if they were printed on the paper (person C).

    draw_overlay(frame, grid, matches, covered)      draws IN PLACE, returns None

How it works
------------
1. LAYER. A canvas with the size of the warped grid (rows*64 x cols*64). For every
   found word a thick semi-transparent line is drawn through the centres of its cells,
   from the first letter to the last, with round ends. Cells in `covered` (a hand, a pen)
   are skipped, so the line stops at the hand and starts again behind it.
   [FIX] an ISOLATED covered cell (fewer than 2 covered neighbours) is ignored: a real
   hand covers a connected group of cells, so a lone cell is a false positive and must
   not cut the line.
   The canvas is only redrawn when the results or the covered cells change.
2. PROJECTION. The canvas is moved onto the camera picture with the INVERSE homography
   (`grid.H_inv`: warped -> frame), so the lines stay glued to the letters whatever the
   rotation, tilt and distance. Only the rectangle around the grid is processed.
3. BLEND. Where the projected canvas has ink the frame is mixed with the word colour.

Also here: `projection_error` - the reprojection error at the corners of the grid.
"""
from __future__ import annotations

import cv2
import numpy as np

from .contracts import CELL_SIZE, Covered, GridResult, WordMatch, word_color

LINE_THICKNESS = int(CELL_SIZE * 0.55)       # in canvas pixels (the canvas is the rectified grid)
ALPHA = 0.45
ALPHA_DOUBTFUL = 0.28                         # a word found "with doubt" is drawn paler
MIN_COVERED_NEIGHBOURS = 1                    # [FIX] a LONE covered cell is not a hand (a pen covers 2+ cells in a chain)


def _real_cover(covered: Covered) -> Covered:
    """[FIX] keep only covered cells that have at least 1 covered neighbour (8-neighbourhood)."""
    if not covered:
        return set()
    cov = {tuple(c) for c in covered}
    out = set()
    for (r, c) in cov:
        n = sum((r + dr, c + dc) in cov
                for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0))
        if n >= MIN_COVERED_NEIGHBOURS:
            out.add((r, c))
    return out


def _centre(cell) -> tuple[int, int]:
    r, c = cell
    return int(round((c + 0.5) * CELL_SIZE)), int(round((r + 0.5) * CELL_SIZE))


def _runs(cells: list, covered: Covered) -> list[list]:
    """Consecutive cells of a word that are not covered: the pieces that are drawn."""
    runs, current = [], []
    for cell in cells:
        if tuple(cell) in covered:
            if current:
                runs.append(current)
            current = []
        else:
            current.append(tuple(cell))
    if current:
        runs.append(current)
    return runs


def draw_word(canvas: np.ndarray, cells: list, color, alpha: float, covered: Covered | None = None,
              thickness: int = LINE_THICKNESS) -> None:
    """One word on the premultiplied BGRA canvas. Works for a straight word and for a bent path."""
    covered = covered or set()
    value = (color[0] * alpha, color[1] * alpha, color[2] * alpha, 255 * alpha)
    for run in _runs(cells, covered):
        points = np.array([_centre(c) for c in run], np.int32)
        if len(points) > 1:
            cv2.polylines(canvas, [points], False, value, thickness, cv2.LINE_AA)
        for x, y in points:                                       # round ends and round joints
            cv2.circle(canvas, (int(x), int(y)), thickness // 2, value, -1, cv2.LINE_AA)


class OverlayRenderer:
    """Keeps the canvas between frames: it is redrawn only when the content changes."""

    def __init__(self):
        self._key = None
        self._canvas: np.ndarray | None = None
        self.redraws = 0                       # for the tests and the report

    @staticmethod
    def _content_key(grid: GridResult, matches: list[WordMatch], covered: Covered):
        words = tuple((i, tuple(map(tuple, m.cells)), m.doubtful)
                      for i, m in enumerate(matches) if m.found and m.cells)
        return grid.rows, grid.cols, words, frozenset(covered)

    def canvas(self, grid: GridResult, matches: list[WordMatch], covered: Covered) -> np.ndarray:
        key = self._content_key(grid, matches, covered)
        if key != self._key:
            canvas = np.zeros((grid.rows * CELL_SIZE, grid.cols * CELL_SIZE, 4), np.uint8)
            for index, match in enumerate(matches):
                if match.found and match.cells:
                    draw_word(canvas, match.cells, word_color(index),
                              ALPHA_DOUBTFUL if match.doubtful else ALPHA, covered)
            self._key, self._canvas = key, canvas
            self.redraws += 1
        return self._canvas

    def draw(self, frame: np.ndarray, grid: GridResult | None, matches: list[WordMatch],
             covered: Covered | None = None) -> np.ndarray:
        covered = _real_cover(covered or set())          # [FIX] ignore isolated cells
        if grid is None or not any(m.found and m.cells for m in matches):
            return frame
        canvas = self.canvas(grid, matches, covered)

        h, w = frame.shape[:2]
        rect = np.float32([[0, 0], [grid.cols * CELL_SIZE, 0],
                           [grid.cols * CELL_SIZE, grid.rows * CELL_SIZE], [0, grid.rows * CELL_SIZE]])
        quad = cv2.perspectiveTransform(rect.reshape(1, 4, 2), np.asarray(grid.H_inv, np.float64))[0]
        x0, y0 = max(0, int(np.floor(quad[:, 0].min())) - 2), max(0, int(np.floor(quad[:, 1].min())) - 2)
        x1, y1 = min(w, int(np.ceil(quad[:, 0].max())) + 2), min(h, int(np.ceil(quad[:, 1].max())) + 2)
        if x1 <= x0 or y1 <= y0:
            return frame                                           # the grid is outside the picture
        shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
        projected = cv2.warpPerspective(canvas, shift @ grid.H_inv, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)

        roi = frame[y0:y1, x0:x1]
        alpha = projected[:, :, 3:4].astype(np.float32) / 255.0
        mixed = roi.astype(np.float32) * (1.0 - alpha) + projected[:, :, :3].astype(np.float32)
        roi[:] = np.clip(mixed + 0.5, 0, 255).astype(np.uint8)
        return frame


_default = OverlayRenderer()


def draw_overlay(frame: np.ndarray, grid: GridResult | None, matches: list[WordMatch],
                 covered: Covered | None = None) -> None:
    """Contract function used by app.py. Draws on `frame` itself and returns None
    (app.py writes `draw_overlay(...) or frame`, which would fail for a returned array)."""
    _default.draw(frame, grid, matches, covered)


def reset_overlay() -> None:
    global _default
    _default = OverlayRenderer()


# ----------------------------------------------------------------------
# accuracy of the projection
# ----------------------------------------------------------------------
def projection_error(grid: GridResult, true_corners: np.ndarray) -> dict:
    """Reprojection error of the overlay in pixels (at the 4 corners and at all cell centres)."""
    true_corners = np.asarray(true_corners, np.float32).reshape(4, 2)
    rect = np.float32([[0, 0], [grid.cols * CELL_SIZE, 0],
                       [grid.cols * CELL_SIZE, grid.rows * CELL_SIZE], [0, grid.rows * CELL_SIZE]])
    ours = cv2.perspectiveTransform(rect.reshape(1, 4, 2), np.asarray(grid.H_inv, np.float64))[0]
    H_true = cv2.getPerspectiveTransform(rect, true_corners)
    centres = np.float32([[(c + 0.5) * CELL_SIZE, (r + 0.5) * CELL_SIZE]
                          for r in range(grid.rows) for c in range(grid.cols)]).reshape(-1, 1, 2)
    ours_c = cv2.perspectiveTransform(centres, np.asarray(grid.H_inv, np.float64)).reshape(-1, 2)
    true_c = cv2.perspectiveTransform(centres, H_true).reshape(-1, 2)
    corner = np.linalg.norm(ours - true_corners, axis=1)
    centre = np.linalg.norm(ours_c - true_c, axis=1)
    return {"corner_mean": float(corner.mean()), "corner_max": float(corner.max()),
            "centre_mean": float(centre.mean()), "centre_max": float(centre.max())}