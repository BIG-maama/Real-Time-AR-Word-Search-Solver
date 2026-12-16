"""T1 experiment (A): Otsu vs Adaptive threshold on uneven illumination.

    python -m experiments.thresholds        -> results/thresholds.csv

The reference ink mask comes from the clean image. Each lighting defect is
applied to the clean image, then the ink is extracted by 5 methods and scored
(F1 of the ink pixels) inside the grid area.
"""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from experiments.common import ROOT, load_example
from ar_wordsearch.preprocess import apply_clahe, binarize, normalize_background, to_gray
from tests.synth import make_sheet


def lighting(gray: np.ndarray, kind: str) -> np.ndarray:
    h, w = gray.shape
    xs = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    ys = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    if kind == "even":
        factor = np.ones((h, w), np.float32)
    elif kind == "gradient_30%":
        factor = 1.0 - 0.30 * xs + 0 * ys
    elif kind == "gradient_55%":
        factor = 1.0 - 0.55 * xs + 0 * ys
    elif kind == "soft_shadow":
        factor = 1.0 - 0.55 * np.clip((xs - 0.45) / 0.2, 0, 1) + 0 * ys
    elif kind == "vignette":
        d = np.sqrt((xs - 0.5) ** 2 + (ys - 0.5) ** 2)
        factor = 1.0 - 0.9 * np.clip(d / 0.7, 0, 1) ** 2
    else:
        raise ValueError(kind)
    return np.clip(gray.astype(np.float32) * factor, 0, 255).astype(np.uint8)


METHODS = {
    "otsu_raw": lambda g: binarize(g, "otsu"),
    "adaptive_raw": lambda g: binarize(g, "adaptive"),
    "otsu_after_background_norm": lambda g: binarize(normalize_background(g), "otsu"),
    "adaptive_after_background_norm": lambda g: binarize(normalize_background(g), "adaptive"),
    "otsu_after_clahe": lambda g: binarize(apply_clahe(g), "otsu"),
}


def f1(reference: np.ndarray, test: np.ndarray) -> float:
    ref, tst = reference > 0, test > 0
    tp = float((ref & tst).sum())
    precision = tp / max(tst.sum(), 1)
    recall = tp / max(ref.sum(), 1)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def cases():
    sheet, _, corners = make_sheet(10, 10, seed=1)
    x0, y0 = corners[0].astype(int)
    x1, y1 = corners[2].astype(int)
    g = to_gray(sheet)
    yield "synthetic_sheet", g, (slice(y0, y1), slice(x0, x1))
    ex = to_gray(load_example("example_1.png"))
    yield "example_1", ex, (slice(250, 1290), slice(100, 1140))


def run(out_dir: Path) -> list[dict]:
    rows = []
    for name, clean, roi in cases():
        reference = binarize(clean[roi], "otsu")
        for kind in ("even", "gradient_30%", "gradient_55%", "soft_shadow", "vignette"):
            lit = lighting(clean, kind)
            for method, func in METHODS.items():
                mask = func(lit)[roi]
                rows.append({"image": name, "lighting": kind, "method": method, "f1_ink": round(f1(reference, mask), 4)})
                print(f"{name:15s} {kind:13s} {method:32s} F1 {rows[-1]['f1_ink']:.3f}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "thresholds.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {out_dir / 'thresholds.csv'}")
    return rows


if __name__ == "__main__":
    run(ROOT / "results")
