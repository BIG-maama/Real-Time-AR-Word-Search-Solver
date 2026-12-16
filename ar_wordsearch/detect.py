"""Find the letter grid in a frame (or say there is none).

1. work on a small copy (width 640) to find quadrilateral candidates fast;
2. each candidate is checked on the full-resolution gray image: a real grid
   contains *regular rows and columns of letters* (lattice test, grid.py). The
   biggest quadrilateral (the paper edge) is not chosen unless it is the grid;
3. the best candidate gives corners, rows and columns. If no candidate looks
   like a letter grid the answer is None (Rejection).
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .contracts import FramePacket, GridResult
from .grid import (analyze_quad, align_to_reference, build_grid, order_corners,
                   refine_subpixel)

DETECT_WIDTH = 640
MAX_CANDIDATES = 6
MIN_AREA_FRACTION = 0.008
ACCEPT_SCORE = 0.55          # fill * purity of the lattice fit


def find_quad_candidates(small_gray: np.ndarray, max_candidates: int = MAX_CANDIDATES):
    """Convex quadrilaterals (4x2 float32, small-image coordinates), biggest first."""
    h, w = small_gray.shape
    total = float(h * w)
    blurred = cv2.GaussianBlur(small_gray, (3, 3), 0)
    binaries = [
        cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY_INV, 31, 10),
        cv2.dilate(cv2.Canny(blurred, 40, 120), np.ones((3, 3), np.uint8)),
    ]
    quads: list[tuple[float, np.ndarray]] = []
    for binary in binaries:
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < MIN_AREA_FRACTION * total or area > 0.97 * total:
                continue
            perimeter = cv2.arcLength(contour, True)
            for eps in (0.02, 0.04):
                approx = cv2.approxPolyDP(contour, eps * perimeter, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    quad = approx.reshape(4, 2).astype(np.float32)
                    sides = [np.linalg.norm(quad[i] - quad[(i + 1) % 4]) for i in range(4)]
                    if min(sides) / max(sides) < 0.2:
                        break
                    quads.append((cv2.contourArea(quad), quad))
                    break
    quads.sort(key=lambda t: -t[0])
    kept: list[tuple[float, np.ndarray]] = []
    diagonal = float(np.hypot(h, w))
    for area, quad in quads:
        centre = quad.mean(axis=0)
        duplicate = any(abs(area - a) / a < 0.06 and
                        np.linalg.norm(centre - q.mean(axis=0)) < 0.03 * diagonal
                        for a, q in kept)
        if not duplicate:
            kept.append((area, quad))
        if len(kept) >= max_candidates:
            break
    return [q for _, q in kept]


class GridDetector:
    """Stateless detector that remembers debug information of its last call."""

    def __init__(self, detect_width: int = DETECT_WIDTH, accept_score: float = ACCEPT_SCORE):
        self.detect_width = detect_width
        self.accept_score = accept_score
        self.last_candidates: list[np.ndarray] = []   # full-frame coordinates
        self.last_score = 0.0
        self.last_ms = 0.0

    def detect(self, packet: FramePacket, ref_corners=None) -> GridResult | None:
        start = time.perf_counter()
        gray = packet.gray
        h, w = gray.shape[:2]
        scale = min(1.0, self.detect_width / w)
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \
            if scale < 1.0 else gray
        candidates = [q / scale for q in find_quad_candidates(small)]
        self.last_candidates = candidates

        fits = []
        for quad in candidates:
            quad = refine_subpixel(gray, order_corners(quad))
            fit = analyze_quad(gray, quad)
            if fit is not None and fit.score >= self.accept_score:
                fits.append(fit)
        best = None
        if fits:
            # 1) keep the candidates that look most like a regular letter grid
            #    (this drops the paper edge, which also holds title and word list);
            # 2) among those, a part of the grid scores the same as the whole grid,
            #    so take the one that explains the most letters.
            top = max(f.score for f in fits)
            best = max((f for f in fits if f.score >= top - 0.03), key=lambda f: f.quality)
        self.last_score = 0.0 if best is None else best.score
        self.last_ms = (time.perf_counter() - start) * 1000.0
        if best is None or best.score < self.accept_score:
            return None

        corners, rows, cols = best.corners, best.rows, best.cols
        if ref_corners is not None:
            corners, shift = align_to_reference(corners, ref_corners)
            if shift % 2 == 1:
                rows, cols = cols, rows
        inside = (corners[:, 0] > -0.1 * w).all() and (corners[:, 0] < 1.1 * w).all() \
            and (corners[:, 1] > -0.1 * h).all() and (corners[:, 1] < 1.1 * h).all()
        if not inside:
            return None
        return build_grid(gray, corners, rows, cols)


_default = GridDetector()


def detect_grid(packet: FramePacket, ref_corners=None) -> GridResult | None:
    """Contract function. GridResult, or None when the frame has no letter grid.

    `ref_corners` (4x2, the corners found before) keeps the corner labelling
    stable when the grid is detected again while the paper is being tracked.
    """
    return _default.detect(packet, ref_corners)
