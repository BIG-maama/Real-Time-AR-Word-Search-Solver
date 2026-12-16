"""Grid geometry: corner ordering, rectification, rows/columns counting, cell map.

Pipeline for one quadrilateral candidate (all in `analyze_quad`):

1. order the four corners (same rule whatever the paper rotation);
2. warp the candidate to a temporary rectangle (long side 640 px);
3. binarize, keep letter-like connected components, drop frame lines / noise;
4. count columns and rows in two ways: the ink *projection profile*
   (auto-correlation of the column / row ink sums) and 1-D clustering of the
   letter centres; the answer with the best lattice fit wins;
5. fit a regular lattice to the letter centres: this gives the exact cell
   pitch and the exact rectangle that tiles the cells (sub-pixel);
6. map that rectangle back to the frame: these are the refined corners;
7. repeat once with the refined corners (the first warp was only approximate).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .contracts import CELL_SIZE, FramePacket, GridResult

MIN_CELLS = 8
MAX_CELLS = 16
ANALYSIS_SIDE = 640          # long side of the temporary warp used for counting
INLIER_TOL = 0.25            # letter centre within 25 % of a pitch of its lattice node


# ----------------------------------------------------------------------
# corners
# ----------------------------------------------------------------------
def order_corners(pts) -> np.ndarray:
    """Return the 4 points as TL, TR, BR, BL (clockwise on screen).

    The first corner is the one whose direction from the centre is closest to
    "up-left". It only depends on the geometry, so the rule is the same for
    every rotation of the paper.
    """
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    centre = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    order = np.argsort(angles)
    pts, angles = pts[order], angles[order]          # clockwise on screen (y is down)
    distance = np.abs(np.angle(np.exp(1j * (angles + 3 * np.pi / 4))))
    return np.roll(pts, -int(np.argmin(distance)), axis=0).astype(np.float32)


def align_to_reference(corners: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, int]:
    """Cyclically relabel `corners` so each one is closest to the same-index reference corner.

    Returns (relabelled corners, shift). An odd shift means the grid is seen
    turned by 90 degrees compared with the reference, so rows and columns swap.
    """
    reference = np.asarray(reference, np.float32).reshape(4, 2)
    best, best_cost = 0, float("inf")
    for shift in range(4):
        rolled = np.roll(corners, -shift, axis=0)
        cost = float(np.linalg.norm(rolled - reference, axis=1).sum())
        if cost < best_cost:
            best, best_cost = shift, cost
    return np.roll(corners, -best, axis=0).astype(np.float32), best


def refine_subpixel(gray: np.ndarray, corners: np.ndarray, window: int = 7) -> np.ndarray:
    """Move each corner to its sub-pixel position (cv2.cornerSubPix)."""
    pts = np.asarray(corners, np.float32).reshape(-1, 1, 2).copy()
    h, w = gray.shape[:2]
    if (pts[:, 0, 0] < window + 1).any() or (pts[:, 0, 0] > w - window - 2).any() \
            or (pts[:, 0, 1] < window + 1).any() or (pts[:, 0, 1] > h - window - 2).any():
        return np.asarray(corners, np.float32).reshape(4, 2)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    refined = cv2.cornerSubPix(gray, pts, (window, window), (-1, -1), criteria)
    # never trust a move of more than a few pixels
    if np.linalg.norm(refined - pts, axis=2).max() > window:
        return np.asarray(corners, np.float32).reshape(4, 2)
    return refined.reshape(4, 2)


# ----------------------------------------------------------------------
# warping
# ----------------------------------------------------------------------
def target_rectangle(rows: int, cols: int) -> np.ndarray:
    w, h = cols * CELL_SIZE, rows * CELL_SIZE
    return np.float32([[0, 0], [w, 0], [w, h], [0, h]])


def build_grid(gray: np.ndarray, corners, rows: int, cols: int) -> GridResult:
    """GridResult from known corners (TL, TR, BR, BL) and size."""
    corners = np.asarray(corners, np.float32).reshape(4, 2)
    H = cv2.getPerspectiveTransform(corners, target_rectangle(rows, cols))
    warped = cv2.warpPerspective(gray, H, (cols * CELL_SIZE, rows * CELL_SIZE),
                                 flags=cv2.INTER_LINEAR)
    return GridResult(corners.copy(), H, np.linalg.inv(H), rows, cols, warped)


def warp_grid(packet: FramePacket, corners, rows: int, cols: int) -> GridResult:
    """Contract function used while tracking: new corners, same rows and columns."""
    return build_grid(packet.gray, corners, rows, cols)


def _warp_to_side(gray: np.ndarray, quad: np.ndarray, side: int = ANALYSIS_SIDE):
    tl, tr, br, bl = quad
    width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    scale = side / max(width, height, 1.0)
    w, h = max(96, int(round(width * scale))), max(96, int(round(height * scale)))
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    H = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(gray, H, (w, h), flags=cv2.INTER_LINEAR), H


# ----------------------------------------------------------------------
# letters
# ----------------------------------------------------------------------
def letter_components(tmp: np.ndarray):
    """Letter-like connected components of a rectified grid image.

    Returns (centres Nx2 [x, y], boxes Nx4 [w, h], ink mask of those letters).
    Frame lines (touch the border or are huge), dust and text of other sizes
    are removed.
    """
    _, binary = cv2.threshold(tmp, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    count, labels, stats, cents = cv2.connectedComponentsWithStats(binary, connectivity=8)
    height, width = tmp.shape
    empty = (np.zeros((0, 2)), np.zeros((0, 2)), np.zeros_like(binary))
    if count <= 1:
        return empty
    x, y, w, h, area = (stats[1:, i] for i in range(5))
    big = 0.25 * max(height, width)
    keep = ((area >= 20) & (h >= 7) & (h <= big) & (w >= 2) & (w <= big)
            & (x > 0) & (y > 0) & (x + w < width) & (y + h < height)
            & (w / np.maximum(h, 1) > 0.1) & (w / np.maximum(h, 1) < 2.2)
            & (area / np.maximum(w * h, 1) > 0.12))
    if keep.sum() < 8:
        return empty
    median_h = np.median(h[keep])
    keep &= (h >= 0.6 * median_h) & (h <= 1.6 * median_h)
    if keep.sum() < 8:
        return empty
    ids = np.flatnonzero(keep) + 1
    centres = np.stack([x[keep] + w[keep] / 2.0, y[keep] + h[keep] / 2.0], axis=1)
    boxes = np.stack([w[keep], h[keep]], axis=1).astype(float)
    ink = np.isin(labels, ids).astype(np.uint8) * 255
    return centres, boxes, ink


# ----------------------------------------------------------------------
# counting rows / columns
# ----------------------------------------------------------------------
def _otsu_1d(values: np.ndarray) -> float:
    """Threshold that best splits 1-D values in two groups (between-class variance)."""
    v = np.sort(values)
    best, best_t = -1.0, float(v[-1])
    for i in range(1, len(v)):
        if v[i] == v[i - 1]:
            continue
        a, b = v[:i], v[i:]
        score = len(a) * len(b) * (a.mean() - b.mean()) ** 2
        if score > best:
            best, best_t = score, (v[i] + v[i - 1]) / 2
    return best_t


def count_by_clusters(values: np.ndarray) -> int:
    """Number of columns (or rows): group the 1-D letter centres separated by big gaps."""
    v = np.sort(values)
    if len(v) < 4:
        return 0
    gaps = np.diff(v)
    if gaps.max() < 4:
        return 1
    threshold = _otsu_1d(gaps)
    big = gaps[gaps > threshold]
    if len(big) == 0:
        return 1
    pitch = float(np.median(big))
    cuts = np.flatnonzero(gaps > 0.5 * pitch)
    groups = np.split(v, cuts + 1)
    sizes = np.array([len(g) for g in groups])
    groups = [g for g in groups if len(g) >= 0.25 * np.median(sizes)]
    return len(groups)


def count_by_projection(ink: np.ndarray, centres_1d: np.ndarray, axis: int) -> int:
    """Number of columns (axis=0) or rows (axis=1) from the ink projection profile.

    The profile is the ink amount per column (or row). Letters repeat every
    `pitch` pixels, so the auto-correlation of the profile peaks at the pitch.
    The count is (distance between first and last letter centre) / pitch + 1.
    """
    profile = ink.sum(axis=axis).astype(np.float64) / 255.0
    lo, hi = int(max(0, np.floor(centres_1d.min()) - 5)), int(np.ceil(centres_1d.max()) + 6)
    p = profile[lo:hi]
    if len(p) < 40:
        return 0
    p = p - p.mean()
    r = np.correlate(p, p, mode="full")[len(p) - 1:]
    if r[0] <= 0:
        return 0
    r = r / r[0]
    lag_min, lag_max = 12, min(len(p) - 2, int(len(p) / 1.5))
    if lag_max <= lag_min + 2:
        return 0
    peaks = [i for i in range(lag_min, lag_max) if r[i] > r[i - 1] and r[i] >= r[i + 1] and r[i] > 0.1]
    if not peaks:
        return 0
    strongest = max(r[i] for i in peaks)
    pitch = next(i for i in peaks if r[i] >= 0.6 * strongest)
    # parabolic refinement of the peak position
    a, b, c = r[pitch - 1], r[pitch], r[pitch + 1]
    denom = a - 2 * b + c
    pitch = pitch + (0.5 * (a - c) / denom if abs(denom) > 1e-9 else 0.0)
    extent = float(centres_1d.max() - centres_1d.min())
    return int(round(extent / pitch)) + 1


def fit_axis(values: np.ndarray, n: int):
    """Fit centre = c0 + pitch * k (k = 0..n-1) to 1-D letter centres, robustly.

    Returns (c0, pitch, inlier mask) or None.
    """
    if n < 2 or len(values) < n:
        return None
    lo, hi = np.percentile(values, 2), np.percentile(values, 98)
    pitch = (hi - lo) / (n - 1)
    if pitch < 6:
        return None
    c0 = lo
    inliers = np.ones(len(values), bool)
    for _ in range(5):
        k = np.clip(np.round((values - c0) / pitch), 0, n - 1)
        inliers = np.abs(values - (c0 + pitch * k)) < INLIER_TOL * pitch
        if inliers.sum() < max(6, n):
            return None
        design = np.stack([np.ones(inliers.sum()), k[inliers]], axis=1)
        (c0, pitch), *_ = np.linalg.lstsq(design, values[inliers], rcond=None)
        if pitch < 6:
            return None
    k = np.clip(np.round((values - c0) / pitch), 0, n - 1)
    inliers = np.abs(values - (c0 + pitch * k)) < INLIER_TOL * pitch
    return float(c0), float(pitch), inliers


@dataclass
class Lattice:
    rows: int
    cols: int
    x0: float          # left edge of the first column (rectified px)
    y0: float
    pitch_x: float
    pitch_y: float
    fill: float        # inlier letters / (rows * cols)
    purity: float      # inlier letters / all letter-like blobs
    letters: int

    @property
    def score(self) -> float:
        return self.fill * self.purity

    def rectangle(self) -> np.ndarray:
        x1 = self.x0 + self.cols * self.pitch_x
        y1 = self.y0 + self.rows * self.pitch_y
        return np.float32([[self.x0, self.y0], [x1, self.y0], [x1, y1], [self.x0, y1]])


def fit_lattice(centres: np.ndarray, cols: int, rows: int) -> Lattice | None:
    if not (MIN_CELLS <= cols <= MAX_CELLS and MIN_CELLS <= rows <= MAX_CELLS):
        return None
    fx = fit_axis(centres[:, 0], cols)
    fy = fit_axis(centres[:, 1], rows)
    if fx is None or fy is None:
        return None
    (cx, px, ix), (cy, py, iy) = fx, fy
    if not 0.5 < px / py < 2.0:           # cells must be roughly square
        return None
    inliers = int((ix & iy).sum())
    return Lattice(rows, cols, cx - px / 2, cy - py / 2, px, py,
                   fill=min(1.0, inliers / (rows * cols)),
                   purity=inliers / len(centres), letters=len(centres))


def estimate_lattice(centres: np.ndarray, ink: np.ndarray) -> Lattice | None:
    """Best lattice for the letter centres, trying both counting methods."""
    if len(centres) < 0.5 * MIN_CELLS * MIN_CELLS:
        return None
    col_options = {count_by_clusters(centres[:, 0]), count_by_projection(ink, centres[:, 0], 0)}
    row_options = {count_by_clusters(centres[:, 1]), count_by_projection(ink, centres[:, 1], 1)}
    best = None
    for cols in col_options:
        for rows in row_options:
            lattice = fit_lattice(centres, cols, rows)
            if lattice and (best is None or lattice.score > best.score):
                best = lattice
    return best


# ----------------------------------------------------------------------
# one candidate quadrilateral
# ----------------------------------------------------------------------
@dataclass
class GridFit:
    rows: int
    cols: int
    corners: np.ndarray       # refined TL, TR, BR, BL in frame coordinates
    score: float
    fill: float
    purity: float

    @property
    def quality(self) -> float:
        """Letters explained by the lattice, discounted by the foreign blobs.

        A part of the grid has the same score as the whole grid, but explains
        fewer letters; the paper edge explains as many letters but is less pure.
        """
        return self.fill * self.rows * self.cols * self.purity


def analyze_quad(gray: np.ndarray, quad, iterations: int = 2) -> GridFit | None:
    """Count rows/columns and refine the corners of one candidate. None if it is no letter grid."""
    quad = order_corners(quad)
    fit: GridFit | None = None
    for _ in range(iterations):
        tmp, H_tmp = _warp_to_side(gray, quad)
        centres, _, ink = letter_components(tmp)
        if len(centres) == 0:
            return fit
        lattice = estimate_lattice(centres, ink)
        if lattice is None:
            return fit
        rect = lattice.rectangle().reshape(1, 4, 2)
        refined = cv2.perspectiveTransform(rect, np.linalg.inv(H_tmp))[0].astype(np.float32)
        fit = GridFit(lattice.rows, lattice.cols, refined, lattice.score, lattice.fill, lattice.purity)
        quad = refined
    return fit
