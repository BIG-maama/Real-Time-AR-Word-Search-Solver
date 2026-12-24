"""T6 (B) - Template matching with Normalized Cross-Correlation (NCC), NumPy only.

No OpenCV in this file. In the project the letter reader calls cv2.matchTemplate(...,
cv2.TM_CCOEFF_NORMED); here we rebuild it to show what that call computes.

Slide the template T (h x w) over the image I. At every position (x, y) the window is
W = I[y:y+h, x:x+w]  and we get one number that says "how much does W look like T":

    SSD   (TM_SQDIFF)        sum (W - T)^2                       0 = identical, grows with the difference
    NCC   (TM_CCORR_NORMED)  sum W*T / sqrt(sum W^2 * sum T^2)   the cosine of the angle between W and T
    ZNCC  (TM_CCOEFF_NORMED) the same after subtracting the mean of W and of T   -> in [-1, 1]

ZNCC is the one used for letters. Writing W0 = W - mean(W) and T0 = T - mean(T):

    ZNCC = sum(W0 * T0) / sqrt( sum(W0^2) * sum(T0^2) )

Why it tolerates a change of light: if the light changes the window to a*W + b (more contrast
and/or brighter), subtracting the mean removes b and dividing by the norm removes a, so ZNCC
stays the same. SSD grows with (a-1) and b, so a good match under other light looks like a bad one.

Fast computation (no Python loop over the positions)
----------------------------------------------------
  * numerator: sum(W0 * T0) = sum(W * T0)  because sum(T0) = 0, so the mean of the window drops
    out and the numerator is a plain cross-correlation of I with T0. It is computed either
    directly (engine="direct": all windows at once with sliding_window_view + einsum) or
    with the FFT (engine="fft": correlation = product in the Fourier domain).
  * the window sums  sum(W)  and  sum(W^2)  come from INTEGRAL IMAGES (cumulative sums): four
    look-ups per position, whatever the template size.   sum(W0^2) = sum(W^2) - sum(W)^2 / n.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

EPS = 1e-12
METHODS = ("zncc", "ncc", "ssd")
ENGINES = ("fft", "direct")


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _prepare(image, template) -> tuple[np.ndarray, np.ndarray]:
    image = np.asarray(image, np.float64)
    template = np.asarray(template, np.float64)
    if image.ndim != 2 or template.ndim != 2:
        raise ValueError("image and template must be 2D (gray) arrays")
    if template.shape[0] > image.shape[0] or template.shape[1] > image.shape[1]:
        raise ValueError("the template is bigger than the image")
    if template.size == 0:
        raise ValueError("empty template")
    return image, template


def window_sums(a: np.ndarray, h: int, w: int) -> np.ndarray:
    """Sum of every h x w window of `a` ('valid' positions), from an integral image."""
    integral = np.zeros((a.shape[0] + 1, a.shape[1] + 1))
    integral[1:, 1:] = a.cumsum(axis=0).cumsum(axis=1)
    return integral[h:, w:] - integral[:-h, w:] - integral[h:, :-w] + integral[:-h, :-w]


def cross_correlate(image: np.ndarray, kernel: np.ndarray, engine: str = "fft") -> np.ndarray:
    """out[y, x] = sum_ij image[y+i, x+j] * kernel[i, j]   ('valid' positions only)."""
    h, w = kernel.shape
    if engine == "direct":
        windows = sliding_window_view(image, (h, w))               # a view, no copy
        return np.einsum("yxij,ij->yx", windows, kernel)
    if engine == "fft":
        rows, cols = image.shape
        spectrum = np.fft.rfft2(image) * np.conj(np.fft.rfft2(kernel, s=(rows, cols)))
        full = np.fft.irfft2(spectrum, s=(rows, cols))
        return full[:rows - h + 1, :cols - w + 1]                  # these positions never wrap around
    raise ValueError(f"engine must be one of {ENGINES}")


# ----------------------------------------------------------------------
# the three scores
# ----------------------------------------------------------------------
def ssd_map(image, template, engine: str = "fft") -> np.ndarray:
    """sum (W - T)^2 = sum W^2 - 2 sum W*T + sum T^2   (0 = perfect, no upper limit)."""
    image, template = _prepare(image, template)
    h, w = template.shape
    out = window_sums(image * image, h, w) - 2.0 * cross_correlate(image, template, engine) + (template ** 2).sum()
    return np.maximum(out, 0.0)


def ncc_map(image, template, engine: str = "fft") -> np.ndarray:
    """sum W*T / sqrt(sum W^2 * sum T^2)  (cosine; light-sensitive because the mean is kept)."""
    image, template = _prepare(image, template)
    h, w = template.shape
    denominator = np.sqrt(window_sums(image * image, h, w) * (template ** 2).sum())
    numerator = cross_correlate(image, template, engine)
    return np.where(denominator > EPS, numerator / np.maximum(denominator, EPS), 0.0)


def zncc_map(image, template, engine: str = "fft") -> np.ndarray:
    """Zero-mean NCC in [-1, 1]: the same as cv2.TM_CCOEFF_NORMED."""
    image, template = _prepare(image, template)
    h, w = template.shape
    n = template.size
    t0 = template - template.mean()
    numerator = cross_correlate(image, t0, engine)                  # mean of the window drops out (sum t0 = 0)
    s1 = window_sums(image, h, w)
    s2 = window_sums(image * image, h, w)
    window_energy = np.maximum(s2 - s1 * s1 / n, 0.0)               # sum (W - mean W)^2
    denominator = np.sqrt(window_energy * (t0 ** 2).sum())
    flat = denominator < 1e-6 * max(1.0, np.sqrt(n) * np.abs(image).max())   # flat window or flat template
    return np.where(flat, 0.0, numerator / np.maximum(denominator, EPS))


def match_template(image, template, method: str = "zncc", engine: str = "fft") -> np.ndarray:
    """Score map of shape (H - h + 1, W - w + 1). method: 'zncc' | 'ncc' | 'ssd'."""
    if method == "zncc":
        return zncc_map(image, template, engine)
    if method == "ncc":
        return ncc_map(image, template, engine)
    if method == "ssd":
        return ssd_map(image, template, engine)
    raise ValueError(f"method must be one of {METHODS}")


def best_match(scores: np.ndarray, method: str = "zncc") -> tuple[tuple[int, int], float]:
    """((x, y), score) of the best position: the maximum, or the minimum for 'ssd'."""
    flat = np.argmin(scores) if method == "ssd" else np.argmax(scores)
    y, x = np.unravel_index(flat, scores.shape)
    return (int(x), int(y)), float(scores[y, x])
