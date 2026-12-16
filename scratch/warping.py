"""T6 - Inverse warping with bilinear interpolation, NumPy only.

No OpenCV in this file, and no Python loop over the pixels: every pixel of the
output is computed at once with array operations (vectorization).

Inverse warping: for each OUTPUT pixel (x, y) find where it comes from in the
SOURCE image with the inverse homography, then read the source there. Going
backwards guarantees that no output pixel is left empty (forward mapping would
leave holes). The source position is rarely an integer, so the value is the
weighted mean of the 4 nearest source pixels (bilinear interpolation).
"""
import numpy as np


def bilinear_sample(img: np.ndarray, xs: np.ndarray, ys: np.ndarray, border_value: float = 0.0) -> np.ndarray:
    """Sample `img` (H x W or H x W x C) at float positions (xs, ys) of any shape.

    Pixels outside the image count as `border_value` (like OpenCV's constant border).
    """
    h, w = img.shape[:2]
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    fx = xs - x0
    fy = ys - y0
    if img.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]

    def corner(ix, iy):
        inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        values = img[np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)].astype(np.float64)
        if img.ndim == 3:
            inside = inside[..., None]
        return np.where(inside, values, border_value)

    top = corner(x0, y0) * (1 - fx) + corner(x0 + 1, y0) * fx
    bottom = corner(x0, y0 + 1) * (1 - fx) + corner(x0 + 1, y0 + 1) * fx
    return top * (1 - fy) + bottom * fy


def warp_perspective_bilinear(src: np.ndarray, H: np.ndarray, out_size: tuple[int, int]) -> np.ndarray:
    """Same meaning as cv2.warpPerspective(src, H, (width, height)).

    H maps SOURCE points to OUTPUT points. out_size is (width, height).
    """
    width, height = out_size
    inverse = np.linalg.inv(np.asarray(H, np.float64))
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    denominator = inverse[2, 0] * xs + inverse[2, 1] * ys + inverse[2, 2]
    safe = np.where(np.abs(denominator) < 1e-12, np.nan, denominator)
    src_x = (inverse[0, 0] * xs + inverse[0, 1] * ys + inverse[0, 2]) / safe
    src_y = (inverse[1, 0] * xs + inverse[1, 1] * ys + inverse[1, 2]) / safe
    bad = np.isnan(src_x) | np.isnan(src_y)
    src_x = np.where(bad, -10.0, src_x)          # outside the image -> border value
    src_y = np.where(bad, -10.0, src_y)
    out = bilinear_sample(src, src_x, src_y)
    out = np.clip(np.rint(out), 0, 255) if src.dtype == np.uint8 else out
    return out.astype(src.dtype)
