"""Status bar drawn on the video frame itself.

Shows: how many words were found, one coloured chip per word (same colour as
its line), the current state and the FPS. Words not found are grey, words
found with doubt get a "?" and a yellow border.
"""
from __future__ import annotations

import cv2
import numpy as np

from .contracts import State, WordMatch, word_color

NAVY = (92, 58, 24)            # BGR of the dark blue bar
NOT_FOUND_FILL = (128, 128, 128)
NOT_FOUND_EDGE = (110, 110, 235)
DOUBT_EDGE = (0, 215, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text_color(bgr) -> tuple[int, int, int]:
    b, g, r = bgr
    return (0, 0, 0) if 0.114 * b + 0.587 * g + 0.299 * r > 150 else (255, 255, 255)


def _chip(frame, x, y, label, fill, edge, scale, thick, h):
    (tw, _), _ = cv2.getTextSize(label, FONT, scale, thick)
    w = tw + 20
    cv2.rectangle(frame, (x, y), (x + w, y + h), fill, -1, cv2.LINE_AA)
    if edge is not None:
        cv2.rectangle(frame, (x, y), (x + w, y + h), edge, 2, cv2.LINE_AA)
    cv2.putText(frame, label, (x + 10, y + h - 8), FONT, scale, _text_color(fill), thick, cv2.LINE_AA)
    return w


def status_bar_height(frame_width: int, words: list[str]) -> int:
    """Height of the bar so that the chips fit on as many rows as needed."""
    return 0 if not words else 64 + 38 * _rows_needed(frame_width, words)


def _rows_needed(frame_width: int, words: list[str]) -> int:
    scale = max(0.45, min(0.7, frame_width / 1900))
    x, rows = 150, 1
    for word in words:
        (tw, _), _ = cv2.getTextSize(word + " ?", FONT, scale, 2)
        step = tw + 20 + 8
        if x + step > frame_width - 12:
            rows, x = rows + 1, 150
        x += step
    return rows


def draw_status(frame: np.ndarray, words: list[str], matches: list[WordMatch],
                state: State | str, fps: float) -> np.ndarray:
    """Draw the bar at the bottom of `frame` (in place) and return it.

    `matches` has the same order as `words`; it may be empty (nothing searched yet).
    """
    height, width = frame.shape[:2]
    scale = max(0.45, min(0.7, width / 1900))
    thick = 2 if scale >= 0.55 else 1
    rows = _rows_needed(width, words)
    bar_h = 40 + 38 * rows
    top = height - bar_h

    bar = frame[max(0, top):]                      # blend only the bar, not the whole picture
    cv2.addWeighted(np.full_like(bar, NAVY), 0.88, bar, 0.12, 0, dst=bar)

    by_word = {m.word: m for m in matches}
    found = sum(1 for w in words if by_word.get(w) and by_word[w].found)
    state_text = state.value if isinstance(state, State) else str(state)

    cv2.putText(frame, f"FOUND {found}/{len(words)}", (14, top + 28), FONT, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    right = f"{state_text}   {fps:4.1f} FPS"
    (rw, _), _ = cv2.getTextSize(right, FONT, 0.6, 2)
    cv2.putText(frame, right, (width - rw - 14, top + 28), FONT, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    x, y, chip_h = 150, top + 8, 30
    for index, word in enumerate(words):
        match = by_word.get(word)
        if match is not None and match.found:
            label = word + (" ?" if match.doubtful else "")
            fill, edge = word_color(index), (DOUBT_EDGE if match.doubtful else None)
        else:
            label, fill, edge = word, NOT_FOUND_FILL, NOT_FOUND_EDGE
        (tw, _), _ = cv2.getTextSize(label, FONT, scale, thick)
        if x + tw + 28 > width - 12:
            x, y = 150, y + 38
        x += _chip(frame, x, y, label, fill, edge, scale, thick, chip_h) + 8
    return frame
