"""T4 / T5 - which cells of the grid are covered by a hand or a pen? (person C)

Modified version:
- slightly more tolerant NCC threshold/fraction so rotation/tilt/motion
  does not immediately trigger `suspect_alignment`.
- [FIX] thin letters (I, L, 1) have little ink, so their contrast is low even
  on a clean sheet. Lower contrast thresholds + a cell that still MATCHES its
  stored reference is never flagged as covered just because of low contrast.

Dynamic version: `content_changed` = share of cells whose letters have looked DIFFERENT from the
reference (normal contrast but low NCC) for several frames in a row. A hand has no letter
contrast, so it does not count; another sheet put in the same place does. The state machine
uses it to read the letters again at once.
"""
from __future__ import annotations

import numpy as np
import cv2

from .contracts import CELL_SIZE, Cell, Covered, GridResult

TILE = 16
INNER = 12


def cell_tiles(warped: np.ndarray, rows: int, cols: int) -> np.ndarray:
    small = cv2.resize(warped, (cols * TILE, rows * TILE), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32).reshape(rows, TILE, cols, TILE).transpose(0, 2, 1, 3)


def cell_contrast(tiles: np.ndarray) -> np.ndarray:
    m = (TILE - INNER) // 2
    inner = tiles[:, :, m:m + INNER, m:m + INNER].reshape(tiles.shape[0], tiles.shape[1], -1)
    ordered = np.sort(inner, axis=2)
    n = ordered.shape[2]
    return ordered[:, :, int(0.95 * (n - 1))] - ordered[:, :, int(0.05 * (n - 1))]


def _normalised(tiles: np.ndarray) -> np.ndarray:
    flat = tiles.reshape(tiles.shape[0], tiles.shape[1], -1)
    flat = flat - flat.mean(axis=2, keepdims=True)
    norm = np.linalg.norm(flat, axis=2, keepdims=True)
    return flat / np.maximum(norm, 1e-6)


class OcclusionDetector:
    # [FIX] contrast_ratio 0.35 -> 0.15 and min_contrast 12 -> 6 (thin letters like I)
    def __init__(self, contrast_ratio: float = 0.15, min_contrast: float = 6.0,
                 ncc_threshold: float = 0.72, max_ncc_fraction: float = 0.60,
                 clear_frames: int = 3, motion_cells: float = 0.05,
                 settle_frames: int = 2, confirm_frames: int = 2, changed_frames: int = 6):
        # [FIX-MOTION] freeze while the paper moves (more than `motion_cells` of a cell per frame),
        # wait `settle_frames` steady frames afterwards, and confirm a covered cell
        # only after `confirm_frames` consecutive suspicious frames.
        self.motion_cells = motion_cells
        self.settle_frames = settle_frames
        self.confirm_frames = confirm_frames
        self.contrast_ratio = contrast_ratio
        self.min_contrast = min_contrast
        self.ncc_threshold = ncc_threshold
        self.max_ncc_fraction = max_ncc_fraction
        self.clear_frames = clear_frames
        self.changed_frames = changed_frames
        self.reset()

    def reset(self) -> None:
        self.shape: tuple[int, int] | None = None
        self.usual_contrast: float | None = None
        self.reference: np.ndarray | None = None
        self.has_reference: np.ndarray | None = None
        self.state: np.ndarray | None = None
        self.clean_streak: np.ndarray | None = None
        self.ratio = 0.0
        self.suspect_alignment = False
        self.last_ncc_median = 1.0
        self.changed_streak: np.ndarray | None = None
        self.content_changed = 0.0
        self.prev_corners: np.ndarray | None = None
        self.steady_streak = 0
        self.flag_streak: np.ndarray | None = None
        self.moving = False

    def _is_moving(self, grid: GridResult) -> bool:
        corners = np.asarray(grid.corners, np.float32)
        moving = False
        if self.prev_corners is not None and self.prev_corners.shape == corners.shape:
            cell_px = max(1.0, float(np.linalg.norm(corners[1] - corners[0])) / max(1, grid.cols))
            shift = float(np.linalg.norm(corners - self.prev_corners, axis=1).mean())
            moving = shift > self.motion_cells * cell_px
        self.prev_corners = corners.copy()
        self.steady_streak = 0 if moving else self.steady_streak + 1
        return moving or self.steady_streak < self.settle_frames

    def _prepare(self, rows: int, cols: int) -> None:
        if self.shape != (rows, cols):
            self.reset()
            self.shape = (rows, cols)
            self.reference = np.zeros((rows, cols, TILE * TILE), np.float32)
            self.has_reference = np.zeros((rows, cols), bool)
            self.state = np.zeros((rows, cols), bool)
            self.clean_streak = np.zeros((rows, cols), int)
            self.changed_streak = np.zeros((rows, cols), int)
            self.flag_streak = np.zeros((rows, cols), int)

    def update(self, grid: GridResult, is_blurry: bool = False) -> Covered:
        self._prepare(grid.rows, grid.cols)
        self.moving = self._is_moving(grid)
        if is_blurry or self.moving:
            return self.covered()          # [FIX-MOTION] keep the last state, change nothing

        tiles = cell_tiles(grid.warped, grid.rows, grid.cols)
        contrast = cell_contrast(tiles)
        if self.usual_contrast is None:
            self.usual_contrast = float(np.median(contrast))
        low_contrast = contrast < max(self.contrast_ratio * self.usual_contrast, self.min_contrast)

        normalised = _normalised(tiles)
        ncc = np.sum(normalised * self.reference, axis=2)
        usable = self.has_reference & ~low_contrast

        # [FIX] a cell that still matches its own reference is NOT covered,
        # even if its contrast is low (thin letter such as I or L).
        still_matches = self.has_reference & (ncc >= self.ncc_threshold)
        flagged = low_contrast & ~still_matches

        self.suspect_alignment = False
        changed = np.zeros_like(usable)
        if usable.any():
            changed = usable & (ncc < self.ncc_threshold)
            self.last_ncc_median = float(np.median(ncc[usable]))
            if changed.sum() > self.max_ncc_fraction * usable.sum():
                self.suspect_alignment = True
            else:
                flagged |= changed

        self.changed_streak = np.where(changed, self.changed_streak + 1, 0)
        self.content_changed = float((self.changed_streak >= self.changed_frames).mean())

        clean = ~flagged
        new_reference = clean & ~self.has_reference
        if new_reference.any():
            self.reference[new_reference] = normalised[new_reference]
            self.has_reference |= new_reference
        if clean.sum() >= 0.5 * clean.size:
            self.usual_contrast = 0.9 * self.usual_contrast + 0.1 * float(np.median(contrast[clean]))

        self.clean_streak = np.where(flagged, 0, self.clean_streak + 1)
        self.flag_streak = np.where(flagged, self.flag_streak + 1, 0)
        confirmed = self.flag_streak >= self.confirm_frames
        self.state = np.where(confirmed, True, self.state & (self.clean_streak < self.clear_frames))
        self.ratio = float(self.state.mean())
        return self.covered()

    def covered(self) -> Covered:
        if self.state is None:
            return set()
        return {(int(r), int(c)) for r, c in np.argwhere(self.state)}


def cells_under_polygon(grid: GridResult, polygon: np.ndarray, min_fraction: float = 0.15) -> Covered:
    mask = np.zeros(grid.warped.shape[:2], np.uint8)
    quad = cv2.perspectiveTransform(np.asarray(polygon, np.float32).reshape(-1, 1, 2), grid.H).reshape(-1, 2)
    cv2.fillPoly(mask, [np.round(quad).astype(np.int32)], 255)
    out: set[Cell] = set()
    for r in range(grid.rows):
        for c in range(grid.cols):
            part = mask[r * CELL_SIZE:(r + 1) * CELL_SIZE, c * CELL_SIZE:(c + 1) * CELL_SIZE]
            if part.mean() / 255.0 >= min_fraction:
                out.add((r, c))
    return out