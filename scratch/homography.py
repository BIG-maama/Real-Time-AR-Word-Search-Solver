"""T6 (C) - Homography from scratch: DLT with coordinate normalization, and RANSAC. NumPy only.

No OpenCV in this file. In the project the app calls cv2.getPerspectiveTransform /
cv2.findHomography; here we rebuild the same idea so that we understand it.

A homography H (3 x 3) maps a point (x, y) of image 1 to a point (u, v) of image 2:

        [u']       [x]
        [v']  = H  [y]          u = u'/w' ,  v = v'/w'      (perspective division)
        [w']       [1]

H is known only up to a scale, so it has 8 degrees of freedom -> 4 point pairs are
the minimum (each pair gives 2 equations).

DLT (Direct Linear Transform)
-----------------------------
Every pair gives two LINEAR equations in the 9 numbers of H (h = the 9 numbers as a vector):

    -x*h1 - y*h2 - h3                + u*x*h7 + u*y*h8 + u*h9 = 0
                   -x*h4 - y*h5 - h6 + v*x*h7 + v*y*h8 + v*h9 = 0

Stacking all pairs gives A h = 0. With noise there is no exact solution, so we take the
h with ||h|| = 1 that makes ||A h|| smallest: it is the right singular vector of A that
belongs to the SMALLEST singular value (last row of Vt in the SVD).

Coordinate normalization (Hartley)
----------------------------------
With pixel coordinates (x ~ 1000) the columns of A have very different sizes
(1, x, x*u ~ 10^6), so the SVD is badly conditioned and the result is noisy. Fix:
move both point sets so that their centre is (0, 0) and scale them so that the mean
distance to the centre is sqrt(2); run the DLT; then undo the two transforms:  H = T2^-1 Hn T1.

RANSAC
------
Some matches are wrong (outliers). One wrong pair can destroy the DLT. RANSAC:
repeat { pick 4 random pairs -> H -> count the pairs that agree with H (inliers) }
and keep the H with most inliers; finally refit with DLT on all its inliers.
The number of rounds adapts: if a fraction w of the pairs are inliers, a sample of 4 is
all-good with probability w^4, so  rounds = log(1 - confidence) / log(1 - w^4).
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


# ----------------------------------------------------------------------
# basic helpers
# ----------------------------------------------------------------------
def _points(pts) -> np.ndarray:
    arr = np.asarray(pts, np.float64).reshape(-1, 2)
    return arr


def apply_homography(H: np.ndarray, pts) -> np.ndarray:
    """Move points (N, 2) with H, including the perspective division. Returns (N, 2)."""
    pts = _points(pts)
    homogeneous = np.hstack([pts, np.ones((len(pts), 1))]) @ np.asarray(H, np.float64).T
    w = homogeneous[:, 2:3]
    w = np.where(np.abs(w) < EPS, EPS, w)                  # a point at infinity would divide by 0
    return homogeneous[:, :2] / w


def transfer_error(H: np.ndarray, src, dst) -> np.ndarray:
    """Distance in pixels between H(src) and dst, one number per pair."""
    return np.linalg.norm(apply_homography(H, src) - _points(dst), axis=1)


def normalize_points(pts) -> tuple[np.ndarray, np.ndarray]:
    """Hartley normalization. Returns (T, normalized_points) with  normalized = T * points.

    After it the centre of the points is (0, 0) and their mean distance to it is sqrt(2).
    """
    pts = _points(pts)
    centre = pts.mean(axis=0)
    mean_distance = np.linalg.norm(pts - centre, axis=1).mean()
    scale = np.sqrt(2.0) / mean_distance if mean_distance > EPS else 1.0
    T = np.array([[scale, 0.0, -scale * centre[0]],
                  [0.0, scale, -scale * centre[1]],
                  [0.0, 0.0, 1.0]])
    return T, (pts - centre) * scale


# ----------------------------------------------------------------------
# DLT
# ----------------------------------------------------------------------
def dlt(src, dst, normalize: bool = True) -> np.ndarray:
    """Homography from N >= 4 point pairs (src -> dst). Returns H with H[2, 2] = 1.

    N = 4: exact solution (like cv2.getPerspectiveTransform).
    N > 4: least-squares solution (algebraic error).
    normalize=False is only for the experiment that shows why normalization matters.
    """
    src, dst = _points(src), _points(dst)
    if len(src) != len(dst):
        raise ValueError(f"src and dst must have the same number of points ({len(src)} vs {len(dst)})")
    if len(src) < 4:
        raise ValueError("a homography needs at least 4 point pairs")

    if normalize:
        T1, src_n = normalize_points(src)
        T2, dst_n = normalize_points(dst)
    else:
        T1 = T2 = np.eye(3)
        src_n, dst_n = src, dst

    x, y = src_n[:, 0], src_n[:, 1]
    u, v = dst_n[:, 0], dst_n[:, 1]
    zeros, ones = np.zeros_like(x), np.ones_like(x)
    A = np.empty((2 * len(x), 9))
    A[0::2] = np.stack([-x, -y, -ones, zeros, zeros, zeros, u * x, u * y, u], axis=1)
    A[1::2] = np.stack([zeros, zeros, zeros, -x, -y, -ones, v * x, v * y, v], axis=1)

    # 4 pairs -> A is 8 x 9: we need the FULL Vt to get the 9th (null-space) vector.
    _, _, Vt = np.linalg.svd(A, full_matrices=(A.shape[0] < 9))
    Hn = Vt[-1].reshape(3, 3)

    H = np.linalg.inv(T2) @ Hn @ T1                         # undo the normalization
    if abs(H[2, 2]) > EPS:
        H = H / H[2, 2]
    return H


def get_perspective_transform(src4, dst4) -> np.ndarray:
    """Same meaning as cv2.getPerspectiveTransform: exactly 4 point pairs."""
    if len(_points(src4)) != 4:
        raise ValueError("get_perspective_transform needs exactly 4 points")
    return dlt(src4, dst4)


# ----------------------------------------------------------------------
# RANSAC
# ----------------------------------------------------------------------
def _is_degenerate(pts: np.ndarray) -> bool:
    """True when 3 of the 4 points lie (almost) on one line: no unique homography."""
    for i in range(4):
        a, b, c = np.delete(pts, i, axis=0)
        ab, ac = b - a, c - a
        cross = abs(ab[0] * ac[1] - ab[1] * ac[0])
        if cross <= 1e-3 * max(np.linalg.norm(ab) * np.linalg.norm(ac), EPS):
            return True
    return False


def _rounds_needed(inlier_ratio: float, confidence: float, max_iters: int) -> int:
    w4 = inlier_ratio ** 4
    if w4 <= EPS:
        return max_iters
    if w4 >= 1.0 - EPS:
        return 1
    return int(min(max_iters, np.ceil(np.log(1.0 - confidence) / np.log(1.0 - w4))))


def ransac_homography(src, dst, threshold: float = 3.0, max_iters: int = 2000,
                      confidence: float = 0.995, seed: int | None = 0):
    """Robust homography. Returns (H, inlier_mask). H is None when no good model was found.

    threshold  - a pair is an inlier when the transfer error is below this many pixels.
    max_iters  - upper limit of the rounds (the adaptive formula usually stops earlier).
    confidence - wanted probability that at least one sample of 4 was free of outliers.
    seed       - fixed seed = repeatable results (important for tests and for the report).
    """
    src, dst = _points(src), _points(dst)
    n = len(src)
    if n != len(dst):
        raise ValueError("src and dst must have the same number of points")
    if n < 4:
        raise ValueError("RANSAC needs at least 4 point pairs")

    rng = np.random.default_rng(seed)
    best_H, best_mask = None, np.zeros(n, bool)
    best_count, best_error = -1, np.inf
    rounds, done = max_iters, 0
    while done < rounds:
        done += 1
        sample = rng.choice(n, size=4, replace=False)
        if _is_degenerate(src[sample]) or _is_degenerate(dst[sample]):
            continue
        H = dlt(src[sample], dst[sample])
        if not np.all(np.isfinite(H)):
            continue
        error = transfer_error(H, src, dst)
        mask = error < threshold
        count, error_sum = int(mask.sum()), float(error[mask].sum())
        if count > best_count or (count == best_count and error_sum < best_error):   # more inliers, then smaller error
            best_H, best_mask, best_count, best_error = H, mask, count, error_sum
            rounds = _rounds_needed(count / n, confidence, max_iters)               # fewer rounds when we are lucky

    if best_H is None or best_mask.sum() < 4:
        return None, np.zeros(n, bool)

    # refit on ALL inliers (least squares, better than the 4-point model), a few times
    mask = best_mask
    H = best_H
    for _ in range(5):
        refined = dlt(src[mask], dst[mask])
        new_mask = transfer_error(refined, src, dst) < threshold
        if new_mask.sum() < 4:
            break
        H = refined
        if np.array_equal(new_mask, mask):
            break
        mask = new_mask
    return H, transfer_error(H, src, dst) < threshold
