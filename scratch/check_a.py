"""T6 (A) - compare scratch/warping.py (bilinear inverse warping, NumPy only) with OpenCV.

Run from the project folder:      python -m scratch.check_a

Writes:  results/warping_check.json

This file is the CHECKER, so it is allowed to use OpenCV. scratch/warping.py itself does not.
Real project pictures (data/examples) are used when they exist, otherwise a synthetic letter sheet.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scratch.warping import bilinear_sample, warp_perspective_bilinear   # noqa: E402

EXAMPLES = ROOT / "data" / "examples"
GRID_CORNERS = np.float32([[449, 139], [889, 206], [838, 676], [361, 600]])     # grid of example_2 in the frame
TOL = {"mean_gray_difference": 0.5, "max_gray_difference": 2, "identity_max_difference": 0}


def _picture(name: str = "example_2.jpg", color: bool = False) -> tuple[np.ndarray, str]:
    img = cv2.imread(str(EXAMPLES / name), cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
    if img is not None:
        return img, name
    rng = np.random.default_rng(3)                      # synthetic letter sheet (1000 x 720)
    sheet = np.full((720, 1000), 225, np.uint8)
    for r in range(12):
        for c in range(12):
            cv2.putText(sheet, "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[rng.integers(26)], (380 + c * 40, 120 + r * 40 + 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, 30, 2, cv2.LINE_AA)
    sheet = cv2.GaussianBlur(sheet, (0, 0), 1.0)
    return (cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR) if color else sheet), "synthetic letter sheet"


def _compare(mine: np.ndarray, ref: np.ndarray) -> dict:
    diff = np.abs(mine.astype(int) - ref.astype(int))
    return {"mean_gray_difference": round(float(diff.mean()), 5), "max_gray_difference": int(diff.max()),
            "pixels_different_percent": round(100.0 * float((diff > 0).mean()), 4),
            "pixels_different_by_more_than_1_percent": round(100.0 * float((diff > 1).mean()), 4)}


def _case(name: str, description: str, src: np.ndarray, H: np.ndarray, size: tuple[int, int]) -> dict:
    t0 = time.perf_counter()
    mine = warp_perspective_bilinear(src, H, size)
    t_mine = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    ref = cv2.warpPerspective(src, H, size, flags=cv2.INTER_LINEAR)
    t_ref = (time.perf_counter() - t0) * 1000
    result = _compare(mine, ref)
    ok = mine.shape == ref.shape and result["mean_gray_difference"] <= TOL["mean_gray_difference"] \
        and result["max_gray_difference"] <= TOL["max_gray_difference"]
    return {"name": name, "description": description, "output_size": list(size), **result,
            "time_ms_mine": round(t_mine, 1), "time_ms_opencv": round(t_ref, 2), "passed": bool(ok)}


def _naive_loops(src: np.ndarray, H: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The same maths one pixel at a time, with two Python loops (only to measure the speed-up)."""
    inverse = np.linalg.inv(H)
    width, height = size
    h, w = src.shape[:2]
    out = np.zeros((height, width), np.uint8)
    for y in range(height):
        for x in range(width):
            d = inverse[2, 0] * x + inverse[2, 1] * y + inverse[2, 2]
            u = (inverse[0, 0] * x + inverse[0, 1] * y + inverse[0, 2]) / d
            v = (inverse[1, 0] * x + inverse[1, 1] * y + inverse[1, 2]) / d
            x0, y0 = int(np.floor(u)), int(np.floor(v))
            fx, fy = u - x0, v - y0

            def px(i, j):
                return float(src[j, i]) if 0 <= i < w and 0 <= j < h else 0.0
            value = (px(x0, y0) * (1 - fx) + px(x0 + 1, y0) * fx) * (1 - fy) \
                + (px(x0, y0 + 1) * (1 - fx) + px(x0 + 1, y0 + 1) * fx) * fy
            out[y, x] = min(255, max(0, round(value)))
    return out


def run_warping_check() -> dict:
    gray, source = _picture()
    color, _ = _picture(color=True)
    to_grid = cv2.getPerspectiveTransform(GRID_CORNERS, np.float32([[0, 0], [600, 0], [600, 600], [0, 600]])).astype(np.float64)
    rotation = np.vstack([cv2.getRotationMatrix2D((300, 300), 17, 0.8), [0, 0, 1]])
    strong = cv2.getPerspectiveTransform(np.float32([[0, 0], [600, 0], [600, 400], [0, 400]]),
                                         np.float32([[80, 60], [520, 20], [600, 380], [10, 330]])).astype(np.float64)
    cases = [
        _case("project_grid_gray", f"{source}: the real grid homography (frame -> 600 x 600 rectified grid), gray",
              gray, to_grid, (600, 600)),
        _case("project_grid_color", f"{source}: the same warp on a 3-channel picture", color, to_grid, (600, 600)),
        _case("rotation_with_outside_pixels", "rotate 17 degrees and shrink: part of the output comes from outside the source (border = 0)",
              color, rotation, (900, 700)),
        _case("strong_perspective", "strong perspective (the output corners are far from a parallelogram)", gray, strong, (640, 480)),
    ]

    identity = warp_perspective_bilinear(gray, np.eye(3), gray.shape[1::-1])
    identity_diff = int(np.abs(identity.astype(int) - gray.astype(int)).max())
    cases.append({"name": "identity", "description": "H = identity must give the same picture",
                  "max_gray_difference": identity_diff, "passed": identity_diff <= TOL["identity_max_difference"]})

    centre = float(bilinear_sample(np.array([[0, 100], [200, 40]], np.uint8), np.array([0.5]), np.array([0.5]))[0])
    cases.append({"name": "four_pixels_centre", "description": "[[0,100],[200,40]] sampled at (0.5, 0.5): all weights 0.25 -> 85",
                  "value": centre, "passed": abs(centre - 85.0) < 1e-9})

    # speed: two Python loops against the vectorized version (same maths), 200 x 200 output
    size = (200, 200)
    t0 = time.perf_counter()
    loops = _naive_loops(gray, to_grid, size)
    t_loops = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    vector = warp_perspective_bilinear(gray, to_grid, size)
    t_vector = (time.perf_counter() - t0) * 1000
    cases.append({"name": "vectorization_speed", "description": "200 x 200 output: two Python loops over the pixels vs NumPy arrays",
                  "time_ms_python_loops": round(t_loops, 1), "time_ms_vectorized": round(t_vector, 2),
                  "speedup": round(t_loops / max(t_vector, 1e-9), 1),
                  "same_result_max_difference": int(np.abs(loops.astype(int) - vector.astype(int)).max()),
                  "passed": bool(np.abs(loops.astype(int) - vector.astype(int)).max() <= 1)})
    return {"module": "scratch/warping.py", "task": "T6-A", "compared_with": f"OpenCV {cv2.__version__}",
            "tolerances": TOL, "cases": cases, "all_passed": all(c["passed"] for c in cases)}


def run_all(out_dir: Path | str | None = None) -> dict:
    out_dir = Path(out_dir) if out_dir else ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = run_warping_check()
    (out_dir / "warping_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return {"warping": result}


if __name__ == "__main__":
    out = run_all()["warping"]
    failed = [c["name"] for c in out["cases"] if not c["passed"]]
    print(f"[warping] {'ALL PASSED' if out['all_passed'] else 'FAILED: ' + ', '.join(failed)} "
          f"({len(out['cases'])} cases) -> results/warping_check.json")
    sys.exit(0 if out["all_passed"] else 1)
