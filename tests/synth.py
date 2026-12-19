"""Synthetic word-search sheets on a table, for testing the grid detector.

make_scene() draws a sheet (title, framed letter grid, word list), puts it on a
wood-like background with a random rotation / tilt / distance / lighting, and
returns the BGR frame together with the true corners of the letter grid.
"""
from __future__ import annotations

import string

import cv2
import numpy as np


DIRECTIONS = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]   # 8 directions


def plant_words(letters: list[list[str]], words: list[str], seed: int = 0) -> list[dict]:
    """Write `words` into the letter matrix (in place) in random directions, without clashes.

    Uses its own random generator, so the other letters of the sheet stay exactly as they were.
    Returns where each word was put: [{"word", "start": (row, col), "step": (dr, dc)}].
    A word that does not fit after many tries (or is longer than the grid) is skipped.
    """
    rows, cols = len(letters), len(letters[0])
    rng = np.random.default_rng(10_000 + seed)
    placed, taken = [], {}                                   # taken: (row, col) -> letter
    for word in words:
        for _ in range(300):
            dr, dc = DIRECTIONS[int(rng.integers(len(DIRECTIONS)))]
            r0, c0 = int(rng.integers(rows)), int(rng.integers(cols))
            cells = [(r0 + k * dr, c0 + k * dc) for k in range(len(word))]
            if not all(0 <= r < rows and 0 <= c < cols for r, c in cells):
                continue
            if any(taken.get(cell, ch) != ch for cell, ch in zip(cells, word)):
                continue
            for (r, c), ch in zip(cells, word):
                letters[r][c] = ch
                taken[(r, c)] = ch
            placed.append({"word": word, "start": (r0, c0), "step": (dr, dc)})
            break
    return placed


def make_sheet(rows: int, cols: int, seed: int = 0, font=cv2.FONT_HERSHEY_DUPLEX, plant: list[str] | None = None):
    """Flat sheet image (BGR 800x1100) and the letter matrix. Grid area is x 100..700.

    plant: optional list of words that are written into the grid (default None = random letters only)."""
    rng = np.random.default_rng(seed)
    sheet = np.full((1100, 800, 3), 252, np.uint8)
    cell = 600 // max(rows, cols)
    width, height = cols * cell, rows * cell
    x0, y0 = 400 - width // 2, 200
    letters = [[string.ascii_uppercase[i] for i in rng.integers(0, 26, cols)] for _ in range(rows)]
    if plant:
        plant_words(letters, plant, seed)
    scale = cell / 46.0
    thick = max(1, int(round(cell / 14)))
    for r in range(rows):
        for c in range(cols):
            (tw, th), _ = cv2.getTextSize(letters[r][c], font, scale, thick)
            org = (x0 + c * cell + (cell - tw) // 2, y0 + r * cell + (cell + th) // 2)
            cv2.putText(sheet, letters[r][c], org, font, scale, (10, 10, 10), thick, cv2.LINE_AA)
    cv2.rectangle(sheet, (x0 - 8, y0 - 8), (x0 + width + 8, y0 + height + 8), (0, 0, 0), 6)
    cv2.putText(sheet, "WORD SEARCH", (170, 120), cv2.FONT_HERSHEY_DUPLEX, 2.0, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(sheet, "FIND THESE WORDS", (110, y0 + height + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2, cv2.LINE_AA)
    for i, word in enumerate(["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "EDGE"]):
        cv2.putText(sheet, word, (110 + 220 * (i % 3), y0 + height + 120 + 45 * (i // 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2, cv2.LINE_AA)
    corners = np.float32([[x0, y0], [x0 + width, y0], [x0 + width, y0 + height], [x0, y0 + height]])
    return sheet, letters, corners


def wood_background(width=1280, height=720, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.full((height, width, 3), (95, 135, 175), np.float32)
    streaks = rng.normal(0, 14, (height, 1)).astype(np.float32)
    streaks = cv2.GaussianBlur(np.repeat(streaks, width, axis=1), (1, 9), 0)[..., None]
    noise = rng.normal(0, 6, (height, width, 1)).astype(np.float32)
    return np.clip(base + streaks + noise, 0, 255).astype(np.uint8)


def make_scene(rows: int = 10, cols: int = 10, seed: int = 0, angle: float | None = None,
               tilt: float = 0.12, grid_width: float | None = None, noise: float = 0.0,
               blur: int = 0, gradient: float = 0.0, size=(1280, 720)):
    """Returns (frame, letters, true_corners TL,TR,BR,BL ordered by position in the frame).

    The whole letter grid is always inside the frame (the sheet is shrunk until it is).
    """
    rng = np.random.default_rng(seed + 1000)
    sheet, letters, grid_corners = make_sheet(rows, cols, seed)
    w, h = size
    angle = rng.uniform(0, 360) if angle is None else angle
    gw = rng.uniform(300, 520) if grid_width is None else grid_width
    offset = np.float32([w / 2 + rng.uniform(-60, 60), h / 2 + rng.uniform(-30, 30)])
    jitter = rng.uniform(-tilt, tilt, (4, 2)).astype(np.float32)
    src_rect = np.float32([[0, 0], [800, 0], [800, 1100], [0, 1100]])
    for _ in range(25):
        scale = gw / (grid_corners[1, 0] - grid_corners[0, 0])
        rot = cv2.getRotationMatrix2D((400, 500), -angle, scale)
        dst = cv2.transform(src_rect.reshape(1, 4, 2), rot)[0]
        dst = dst - dst.mean(axis=0) + offset + jitter * (gw * 0.6)
        H = cv2.getPerspectiveTransform(src_rect, dst.astype(np.float32))
        truth = cv2.perspectiveTransform(grid_corners.reshape(1, 4, 2), H)[0]
        if (truth[:, 0] > 8).all() and (truth[:, 0] < w - 8).all() and \
                (truth[:, 1] > 8).all() and (truth[:, 1] < h - 8).all():
            break
        gw *= 0.9
    frame = wood_background(w, h, seed)
    paper = cv2.warpPerspective(sheet, H, (w, h), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full(sheet.shape[:2], 255, np.uint8), H, (w, h))
    shadow = cv2.GaussianBlur(mask, (0, 0), 12)
    frame = (frame * (1 - 0.35 * shadow[..., None] / 255.0)).astype(np.uint8)
    frame = np.where(mask[..., None] > 0, paper, frame)
    if gradient:
        ramp = np.linspace(1 - gradient, 1 + gradient * 0.2, w, dtype=np.float32)[None, :, None]
        frame = np.clip(frame.astype(np.float32) * ramp, 0, 255).astype(np.uint8)
    if blur:
        frame = cv2.GaussianBlur(frame, (0, 0), blur)
    if noise:
        frame = np.clip(frame.astype(np.float32) + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
    return frame, letters, truth.astype(np.float32)


def no_grid_scene(kind: str, size=(1280, 720), seed=0) -> np.ndarray:
    """Frames that must be rejected: 'blank', 'wood', 'text', 'empty_frame'."""
    w, h = size
    if kind == "blank":
        return np.full((h, w, 3), 235, np.uint8)
    if kind == "wood":
        return wood_background(w, h, seed)
    frame = np.full((h, w, 3), 245, np.uint8)
    rng = np.random.default_rng(seed)
    if kind == "text":
        for line in range(16):
            text = " ".join("".join(rng.choice(list(string.ascii_lowercase), rng.integers(2, 9))) for _ in range(7))
            cv2.putText(frame, text, (60, 60 + 40 * line), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)
        return frame
    if kind == "empty_frame":
        cv2.rectangle(frame, (400, 100), (900, 600), (0, 0, 0), 6)
        return frame
    raise ValueError(kind)
