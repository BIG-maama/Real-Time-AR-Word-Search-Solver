"""Take a photo of the puzzle with a camera (laptop or phone) and save it.

    python -m ar_wordsearch --capture --source laptop
    python -m ar_wordsearch --capture --source phone --phone-url http://192.168.1.20:8080/video --run

A live preview shows whether the grid is found. Press SPACE (or c) to take the photo,
or use --auto-capture to let the program shoot as soon as the grid has been seen sharp
and steady for a moment. The photo is saved in data/snapshots/ together with a .json
file (detected size and corners, empty ground_truth to fill in). With --run the
application starts on that photo straight away.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .detect import GridDetector
from .display import check_window_support, open_window
from .preprocess import Preprocessor
from .source import VideoSource

STEADY_FRAMES = 8          # auto-capture: this many good frames in a row


def save_photo(frame: np.ndarray, grid, folder: str | Path) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"photo_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    cv2.imwrite(str(path), frame)
    meta = {"grid_rows": None if grid is None else grid.rows,
            "grid_cols": None if grid is None else grid.cols,
            "corners": None if grid is None else np.round(grid.corners, 1).tolist(),
            "ground_truth": None, "notes": ""}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def _banner(frame, text, color):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 44), (0, 0, 0), -1)
    cv2.putText(frame, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)


def capture_photo(cfg, auto: bool = False, timeout: float = 0.0) -> Path | None:
    """Preview, then save one photo. Returns its path, or None if the user quit / the camera stopped."""
    if not cfg.display and not auto:
        raise RuntimeError("--capture without a window needs --auto-capture")
    if cfg.display:
        check_window_support()
    source = VideoSource(cfg.source, cfg.mirror, phone_url=cfg.phone_url, phone_index=cfg.phone_index,
                         camera_index=cfg.camera_index, width=cfg.width, height=cfg.height, loop=cfg.loop)
    pre, detector = Preprocessor(cfg.illumination), GridDetector()
    window = "Take a photo of the puzzle  (SPACE = shoot, m = mirror, q = quit)"
    if cfg.display:
        try:
            open_window(window)
        except Exception:
            source.release()
            raise
    grid, steady, index, started = None, 0, 0, time.time()
    try:
        while True:
            frame = source.read()
            if frame is None:
                print("[capture] the source stopped before a photo was taken")
                return None
            packet = pre(frame, index, 0.0)
            if index % 3 == 0:
                grid = detector.detect(packet, None if grid is None else grid.corners)
            index += 1
            ready = grid is not None and not packet.is_blurry
            steady = steady + 1 if ready else 0

            view = frame.copy()
            if grid is not None:
                cv2.polylines(view, [grid.corners.astype(np.int32)], True, (0, 255, 0), 3, cv2.LINE_AA)
            if grid is None:
                _banner(view, "No grid found: show the whole sheet, flat and well lit", (80, 80, 255))
            elif packet.is_blurry:
                _banner(view, "Hold still: the image is blurry", (0, 215, 255))
            else:
                _banner(view, f"Grid {grid.rows}x{grid.cols} found - press SPACE to take the photo", (0, 255, 0))

            take = auto and steady >= STEADY_FRAMES
            if cfg.display:
                cv2.imshow(window, view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    return None
                if key == ord("m"):
                    source.mirror = not source.mirror
                if key in (ord(" "), ord("c")):
                    take = True
                    if not ready:
                        print("[capture] photo taken although the grid is not clearly found")
            if take:
                path = save_photo(frame, grid, cfg.snapshots_dir)
                print(f"[capture] photo saved: {path}")
                print(f"[capture] to solve it:  python -m ar_wordsearch --source {path} --words {cfg.words_path}")
                return path
            if timeout and time.time() - started > timeout:
                print("[capture] timeout")
                return None
    finally:
        source.release()
        if cfg.display:
            cv2.destroyAllWindows()
