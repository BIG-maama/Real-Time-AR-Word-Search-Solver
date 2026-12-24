"""Helpers shared by the T1 experiments (A)."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ar_wordsearch.contracts import CELL_SIZE          # noqa: E402
from ar_wordsearch.detect import GridDetector          # noqa: E402
from ar_wordsearch.preprocess import Preprocessor, binarize  # noqa: E402
from experiments.accuracy import letter_accuracy       # noqa: E402


def psnr(clean: np.ndarray, test: np.ndarray) -> float:
    mse = float(np.mean((clean.astype(np.float64) - test.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)


def add_gaussian_noise(img: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def add_salt_pepper(img: np.ndarray, amount: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = img.copy()
    mask = rng.random(img.shape[:2])
    out[mask < amount / 2] = 0
    out[mask > 1 - amount / 2] = 255
    return out


def add_motion_blur(img: np.ndarray, length: int, angle: float = 0.0) -> np.ndarray:
    """Linear motion blur: average along a line of `length` pixels at `angle` degrees."""
    if length <= 1:
        return img.copy()
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1.0
    rotation = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rotation, (length, length))
    kernel /= max(kernel.sum(), 1e-6)
    return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REPLICATE)


def load_example(name: str) -> np.ndarray:
    img = cv2.imread(str(ROOT / "data" / "examples" / name))
    if img is None:
        raise FileNotFoundError(name)
    if img.shape[1] > 1280:
        img = cv2.resize(img, (1280, int(img.shape[0] * 1280 / img.shape[1])), interpolation=cv2.INTER_AREA)
    return img


def _reader_accuracy(grid, truth: list[str]) -> float:
    """Letter accuracy of person B's reader on the detected grid (NaN while the reader does not exist)."""
    try:
        from ar_wordsearch.reader import read_grid
    except ImportError:
        return float("nan")
    return letter_accuracy(grid, truth, read_grid)


def readability(frame_bgr: np.ndarray, rows: int, cols: int, illumination: str = "background",
                truth: list[str] | None = None) -> dict:
    """How well can the letters be read in this (degraded) frame?

    Detects the grid, then in the warped grid counts the cells holding exactly one
    letter-sized blob (`cells_with_letter`, ideally 1.0) and the blobs that are
    not letters (`noise_blobs`).

    `reader_accuracy` is the share of cells whose best letter is the true letter. It needs the true
    letters (`truth`, one string per row as printed on the paper); without them it stays NaN
    ("not measured"). It is 0.0 when the grid was not found or was found with a wrong size.
    """
    packet = Preprocessor(illumination)(frame_bgr)
    detector = GridDetector()
    grid = detector.detect(packet)
    out = {"detected": grid is not None, "size_ok": False, "cells_with_letter": 0.0,
           "noise_blobs": 0, "reader_accuracy": float("nan")}
    if grid is None:
        if truth is not None:
            out["reader_accuracy"] = 0.0
        return out
    out["size_ok"] = sorted((grid.rows, grid.cols)) == sorted((rows, cols))
    binary = binarize(grid.warped, "otsu")
    count, labels, stats, cents = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cells = np.zeros((grid.rows, grid.cols), int)
    noise = 0
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        cx, cy = cents[i]
        letter_like = 0.25 * CELL_SIZE <= h <= 0.95 * CELL_SIZE and w <= 0.95 * CELL_SIZE and area >= 40
        if letter_like:
            r, c = int(cy // CELL_SIZE), int(cx // CELL_SIZE)
            if 0 <= r < grid.rows and 0 <= c < grid.cols:
                cells[r, c] += 1
                continue
        if area >= 6 and not (x <= 1 or y <= 1):
            noise += 1
    out["cells_with_letter"] = float((cells == 1).mean())
    out["noise_blobs"] = noise
    if truth is not None:
        out["reader_accuracy"] = _reader_accuracy(grid, truth)
    return out
