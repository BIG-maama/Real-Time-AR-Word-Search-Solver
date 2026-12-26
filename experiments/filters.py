"""T1 experiments (A): Gaussian / Median / Bilateral filters and synthetic Motion Blur.

    python -m experiments.filters            (from the project folder)

Writes  results/filters.csv  and  results/motion_blur.csv

`reader_accuracy` (share of cells read correctly by person B's reader) is filled for the pictures whose
true letters are known: example_1, the synthetic sheet, and every snapshot whose .json has a `ground_truth`
(python fill_ground_truth.py). The others stay NaN = not measured.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from experiments.common import (ROOT, add_gaussian_noise, add_motion_blur, add_salt_pepper,
                                load_example, psnr, readability)
from ar_wordsearch.preprocess import Preprocessor, sharpness, to_gray
from tests.synth import make_scene

FILTERS = {
    "none": lambda g: g,
    "gaussian_3": lambda g: cv2.GaussianBlur(g, (3, 3), 0),
    "gaussian_5": lambda g: cv2.GaussianBlur(g, (5, 5), 0),
    "median_3": lambda g: cv2.medianBlur(g, 3),
    "median_5": lambda g: cv2.medianBlur(g, 5),
    "bilateral_5_50": lambda g: cv2.bilateralFilter(g, 5, 50, 50),
    "bilateral_9_75": lambda g: cv2.bilateralFilter(g, 9, 75, 75),
}
NOISES = {
    "gaussian_s10": lambda img: add_gaussian_noise(img, 10),
    "gaussian_s25": lambda img: add_gaussian_noise(img, 25),
    "salt_pepper_3%": lambda img: add_salt_pepper(img, 0.03),
}


def snapshot_images() -> dict:
    """Your own snapshots (data/snapshots/snap_*.png, photo_*.png) with the grid size saved in their .json."""
    found = {}
    folder = ROOT / "data" / "snapshots"
    for path in sorted(folder.glob("*.png")) if folder.is_dir() else []:
        if path.stem.endswith("_overlay"):
            continue
        meta_path = path.with_suffix(".json")
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("grid_rows") and meta.get("grid_cols"):
            image = cv2.imread(str(path))
            if image is not None:
                found[path.stem] = (image, int(meta["grid_rows"]), int(meta["grid_cols"]))
    return found


def images():
    frame, _, _ = make_scene(10, 10, seed=3, angle=12, grid_width=480)
    chosen = {"example_1": (load_example("example_1.png"), 10, 10),
              "example_2": (load_example("example_2.jpg"), 12, 12),
              "synthetic_10x10": (frame, 10, 10)}
    chosen.update(snapshot_images())          # your real snapshots are included automatically
    return chosen


def truths() -> dict:
    """True letters (one string per row, as printed) of the pictures whose letters are known."""
    from tests.ground_truth import EXAMPLE_1_LETTERS
    _, letters, _ = make_scene(10, 10, seed=3, angle=12, grid_width=480)
    known = {"example_1": list(EXAMPLE_1_LETTERS), "synthetic_10x10": ["".join(row) for row in letters]}
    from experiments.confusion import SHEETS
    known["example_2"] = list(SHEETS["example_2"])
    folder = ROOT / "data" / "snapshots"
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta.get("ground_truth") and path.with_suffix(".png").exists():
            known[path.stem] = list(meta["ground_truth"])
    return known


def timing_ms(func, gray, repeats=5) -> float:
    start = time.perf_counter()
    for _ in range(repeats):
        func(gray)
    return (time.perf_counter() - start) / repeats * 1000.0


def run_filters(out_dir: Path) -> list[dict]:
    rows = []
    known = truths()
    for image_name, (clean, n_rows, n_cols) in images().items():
        clean_gray = to_gray(clean)
        for noise_name, make_noise in NOISES.items():
            noisy = make_noise(clean)
            noisy_gray = to_gray(noisy)
            for filter_name, filt in FILTERS.items():
                filtered_gray = filt(noisy_gray)
                filtered_bgr = cv2.cvtColor(filtered_gray, cv2.COLOR_GRAY2BGR)
                result = readability(filtered_bgr, n_rows, n_cols, truth=known.get(image_name))
                rows.append({"image": image_name, "noise": noise_name, "filter": filter_name,
                             "psnr_db": round(psnr(clean_gray, filtered_gray), 2),
                             "time_ms": round(timing_ms(filt, noisy_gray), 2), **result})
                print(f"{image_name:16s} {noise_name:15s} {filter_name:15s} PSNR {rows[-1]['psnr_db']:6.2f} dB  "
                      f"{rows[-1]['time_ms']:6.2f} ms  letters {result['cells_with_letter']:.2f}  noise {result['noise_blobs']}  "
                      f"reader {result['reader_accuracy']:.2f}")
    _write(out_dir / "filters.csv", rows)
    return rows


def run_motion_blur(out_dir: Path) -> list[dict]:
    rows = []
    known = truths()
    for image_name, (clean, n_rows, n_cols) in images().items():
        pre = Preprocessor()
        for _ in range(8):                                   # sharp frames build the reference
            pre(clean)
        for length in (1, 5, 9, 15, 25, 41):
            for angle in (0, 45):
                blurred = add_motion_blur(clean, length, angle)
                packet = pre(blurred)
                result = readability(blurred, n_rows, n_cols, truth=known.get(image_name))
                rows.append({"image": image_name, "length_px": length, "angle_deg": angle,
                             "sharpness": round(sharpness(packet.gray), 1),
                             "flagged_blurry": packet.is_blurry, **result})
                print(f"{image_name:16s} len {length:2d} angle {angle:2d}  sharpness {rows[-1]['sharpness']:8.1f}  "
                      f"blurry={packet.is_blurry!s:5}  detected={result['detected']!s:5} letters {result['cells_with_letter']:.2f}  "
                      f"reader {result['reader_accuracy']:.2f}")
    _write(out_dir / "motion_blur.csv", rows)
    return rows


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {path}")


if __name__ == "__main__":
    out = ROOT / "results"
    run_filters(out)
    run_motion_blur(out)
