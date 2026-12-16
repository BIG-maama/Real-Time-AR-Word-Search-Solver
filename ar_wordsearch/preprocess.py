"""Frame preprocessing: gray, illumination correction, blur flag, thresholding."""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from .contracts import FramePacket

ILLUMINATION_METHODS = ("background", "clahe", "none")


def to_gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def normalize_background(gray: np.ndarray, work_width: int = 320) -> np.ndarray:
    """Divide the image by an estimate of its background (paper + shadows).

    The background is the grey-level closing (removes thin dark ink) followed
    by a blur. After the division the paper is flat white and the ink is dark,
    whatever the light gradient or the soft shadow was. The background is
    smooth, so it is computed on a small copy (fast) and scaled back up.
    """
    h, w = gray.shape[:2]
    scale = min(1.0, work_width / w)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
    k = max(9, (min(small.shape[:2]) // 6) | 1)
    background = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    background = cv2.GaussianBlur(background, (0, 0), k / 3)
    if scale < 1.0:
        background = cv2.resize(background, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.divide(gray, background, scale=255)


def apply_clahe(gray: np.ndarray, clip: float = 2.0, tiles: int = 8) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(gray)


def enhance(gray: np.ndarray, method: str = "background") -> np.ndarray:
    """Illumination correction: 'background' | 'clahe' | 'none'."""
    if method == "background":
        return normalize_background(gray)
    if method == "clahe":
        return apply_clahe(gray)
    if method == "none":
        return gray
    raise ValueError(f"unknown illumination method {method!r}; use {ILLUMINATION_METHODS}")


def binarize(img: np.ndarray, method: str = "otsu", invert: bool = True,
             block: int | None = None, offset: int = 10) -> np.ndarray:
    """Black/white image where the ink (letters, lines) is 255 when `invert`.

    method 'otsu'     : one global threshold (fast, needs even light)
    method 'adaptive' : local threshold (works with shadows / uneven light)
    """
    gray = to_gray(img)
    mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    if method == "otsu":
        _, out = cv2.threshold(gray, 0, 255, mode | cv2.THRESH_OTSU)
        return out
    if method == "adaptive":
        if block is None:
            block = max(11, (min(gray.shape[:2]) // 16) | 1)
        if block % 2 == 0:
            block += 1
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     mode, block, offset)
    raise ValueError("binarize method must be 'otsu' or 'adaptive'")


def sharpness(gray: np.ndarray, width: int = 480) -> float:
    """Variance of the Laplacian on a small copy: low value = blurry image."""
    if gray.shape[1] > width:
        scale = width / gray.shape[1]
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class Preprocessor:
    """Builds FramePackets. Keeps a short history to decide `is_blurry`.

    A frame is blurry when its sharpness drops well below the recent sharp
    frames (relative test, so it works for any scene) or below a tiny absolute
    floor.
    """

    def __init__(self, method: str = "background", blur_ratio: float = 0.45,
                 history: int = 30, floor: float = 2.0):
        self.method = method
        self.blur_ratio = blur_ratio
        self.floor = floor
        self._history: deque[float] = deque(maxlen=history)
        self.last_sharpness = 0.0

    def is_blurry(self, gray: np.ndarray) -> bool:
        value = sharpness(gray)
        self.last_sharpness = value
        blurry = value < self.floor
        if len(self._history) >= 5:
            reference = float(np.percentile(self._history, 80))
            blurry = blurry or value < self.blur_ratio * reference
        if not blurry:
            self._history.append(value)   # only sharp frames form the reference
        return blurry

    def __call__(self, frame: np.ndarray, index: int = 0, timestamp: float = 0.0) -> FramePacket:
        gray = enhance(to_gray(frame), self.method)
        return FramePacket(frame, gray, index, timestamp, self.is_blurry(gray))

    def reset(self) -> None:
        self._history.clear()


_default = Preprocessor()


def preprocess(frame: np.ndarray, index: int = 0, timestamp: float = 0.0) -> FramePacket:
    """Contract function: BGR frame -> FramePacket (illumination-corrected gray + is_blurry)."""
    return _default(frame, index, timestamp)
