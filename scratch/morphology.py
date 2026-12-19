"""T6 (C) - Morphology from scratch: erosion, dilation, opening, closing. NumPy only.

No OpenCV in this file. In the project the app uses cv2.erode / cv2.dilate /
cv2.morphologyEx (for example to clean the hand mask in occlusion detection);
here we rebuild them.

The structuring element (kernel) is a small 0/1 matrix. Its "anchor" (the pixel of the
kernel that sits on the output pixel) is the centre: (k // 2).

    erosion :  out(x, y) = MIN of src over the pixels covered by the 1s of the kernel
    dilation:  out(x, y) = MAX of src over the pixels covered by the 1s of the kernel

For a binary image (0 / 255) this is the familiar rule: erosion keeps a pixel only if the
WHOLE kernel fits inside the white shape; dilation turns a pixel white if the kernel
touches the shape anywhere. It also works unchanged on gray images (min / max filter).

    opening  = erosion then dilation   (removes small white specks, keeps big shapes)
    closing  = dilation then erosion   (fills small black holes and gaps)
    gradient = dilation - erosion      (the outline of the shapes)

Vectorization: there is no loop over the PIXELS. We loop only over the 1s of the kernel
(for example 9 times for a 3 x 3 kernel); each time the WHOLE image, shifted, is combined
with np.minimum / np.maximum.

Borders: like OpenCV, pixels outside the image never change the result
(they count as the highest value for erosion and as the lowest value for dilation).
"""
from __future__ import annotations

import numpy as np


# ----------------------------------------------------------------------
# kernels
# ----------------------------------------------------------------------
def structuring_element(shape: str = "rect", ksize: int | tuple[int, int] = 3) -> np.ndarray:
    """A uint8 kernel of 0/1. shape is 'rect' or 'cross'. ksize is (width, height) or one number."""
    width, height = (ksize, ksize) if isinstance(ksize, int) else ksize
    if width < 1 or height < 1:
        raise ValueError("kernel size must be at least 1")
    kernel = np.zeros((height, width), np.uint8)
    if shape == "rect":
        kernel[:] = 1
    elif shape == "cross":
        kernel[height // 2, :] = 1
        kernel[:, width // 2] = 1
    else:
        raise ValueError("shape must be 'rect' or 'cross'")
    return kernel


# ----------------------------------------------------------------------
# core: one erosion / dilation pass
# ----------------------------------------------------------------------
def _outside_value(dtype: np.dtype, highest: bool):
    """The value used for pixels outside the image (the neutral element of min / max)."""
    if dtype == np.bool_:
        return highest
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return info.max if highest else info.min
    return np.inf if highest else -np.inf


def _filter(img: np.ndarray, kernel, combine, outside) -> np.ndarray:
    kernel = np.asarray(kernel) != 0
    if img.ndim != 2:
        raise ValueError("expected a 2D (gray or binary) image")
    if kernel.ndim != 2 or not kernel.any():
        raise ValueError("the kernel must be a 2D matrix with at least one 1")
    kh, kw = kernel.shape
    ay, ax = kh // 2, kw // 2                                   # anchor = centre
    h, w = img.shape
    padded = np.pad(img, ((ay, kh - 1 - ay), (ax, kw - 1 - ax)), constant_values=outside)
    result = None
    for i, j in zip(*np.nonzero(kernel)):                      # loop over the kernel, NOT over pixels
        shifted = padded[i:i + h, j:j + w]                     # the image seen from kernel cell (i, j)
        if result is None:
            result = shifted.copy()
        else:
            combine(result, shifted, out=result)
    return result


def erosion(img: np.ndarray, kernel=None, iterations: int = 1) -> np.ndarray:
    """Same meaning as cv2.erode(img, kernel, iterations=iterations)."""
    kernel = structuring_element("rect", 3) if kernel is None else kernel
    out = np.asarray(img)
    outside = _outside_value(out.dtype, highest=True)
    for _ in range(max(0, iterations)):
        out = _filter(out, kernel, np.minimum, outside)
    return out.copy() if iterations <= 0 else out


def dilation(img: np.ndarray, kernel=None, iterations: int = 1) -> np.ndarray:
    """Same meaning as cv2.dilate(img, kernel, iterations=iterations)."""
    kernel = structuring_element("rect", 3) if kernel is None else kernel
    out = np.asarray(img)
    outside = _outside_value(out.dtype, highest=False)
    for _ in range(max(0, iterations)):
        out = _filter(out, kernel, np.maximum, outside)
    return out.copy() if iterations <= 0 else out


# ----------------------------------------------------------------------
# combinations
# ----------------------------------------------------------------------
def opening(img: np.ndarray, kernel=None, iterations: int = 1) -> np.ndarray:
    """cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel): erosion(s), then dilation(s)."""
    return dilation(erosion(img, kernel, iterations), kernel, iterations)


def closing(img: np.ndarray, kernel=None, iterations: int = 1) -> np.ndarray:
    """cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel): dilation(s), then erosion(s)."""
    return erosion(dilation(img, kernel, iterations), kernel, iterations)


def gradient(img: np.ndarray, kernel=None, iterations: int = 1) -> np.ndarray:
    """cv2.morphologyEx(img, cv2.MORPH_GRADIENT, kernel): dilation - erosion (the outline)."""
    big = dilation(img, kernel, iterations).astype(np.int32)
    small = erosion(img, kernel, iterations).astype(np.int32)
    return (big - small).astype(np.asarray(img).dtype)
