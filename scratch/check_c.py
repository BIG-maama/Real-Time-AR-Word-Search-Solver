"""T6 (C) - compare scratch/homography.py and scratch/morphology.py with OpenCV on project data.

Run from the project folder:      python -m scratch.check_c

Writes:  results/homography_check.json   (task C12)
         results/morphology_check.json   (task C13)

This file is the CHECKER, so it is allowed to use OpenCV. The two modules that are
checked (homography.py, morphology.py) do not use it.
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

from scratch import homography as hom          # noqa: E402
from scratch import morphology as mor          # noqa: E402

EXAMPLES = ROOT / "data" / "examples"
CELL = 64                                       # CELL_SIZE of the project (warped grid cell, pixels)

# ---- accepted differences (written into the JSON files) ----------------
TOL_H = {
    "four_points_matrix_max_abs": 1e-6,         # exact solution: must be (almost) identical
    "four_points_pixels": 1e-4,
    "least_squares_vs_opencv_pixels": 0.25,     # OpenCV also refines with Levenberg-Marquardt
    "ransac_error_vs_truth_pixels": 1.0,
    "ransac_inliers_vs_opencv_ratio": 0.05,
    "orb_error_vs_truth_pixels": 1.5,
}
TOL_M = {"different_pixels": 0}                 # integer arithmetic: the result must be IDENTICAL


# ======================================================================
# Homography
# ======================================================================
def _project_homography() -> np.ndarray:
    """The real frame -> warped-grid homography of project example 2 (corners of its grid)."""
    src = np.float32([[449, 139], [889, 206], [838, 676], [361, 600]])
    dst = np.float32([[0, 0], [12 * CELL, 0], [12 * CELL, 12 * CELL], [0, 12 * CELL]])
    return cv2.getPerspectiveTransform(src, dst).astype(np.float64)


def _cell_centres() -> np.ndarray:
    """The 12 x 12 cell centres in the warped grid (the points the overlay lines pass through)."""
    r, c = np.mgrid[0:12, 0:12]
    return np.stack([(c.ravel() + 0.5) * CELL, (r.ravel() + 0.5) * CELL], axis=1)


def _max_px(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b), axis=1).max())


def _case_four_points() -> dict:
    src = np.float32([[449, 139], [889, 206], [838, 676], [361, 600]])
    dst = np.float32([[0, 0], [12 * CELL, 0], [12 * CELL, 12 * CELL], [0, 12 * CELL]])
    mine = hom.get_perspective_transform(src, dst)
    ref = cv2.getPerspectiveTransform(src, dst)
    ref = ref / ref[2, 2]
    inv_mine, inv_ref = np.linalg.inv(mine), np.linalg.inv(ref)
    centres = _cell_centres()
    px = _max_px(hom.apply_homography(inv_mine, centres), hom.apply_homography(inv_ref, centres))
    mat = float(np.abs(mine - ref).max())
    return {"name": "four_points_vs_getPerspectiveTransform",
            "description": "4 real grid corners of example_2: exact DLT vs cv2.getPerspectiveTransform",
            "matrix_max_abs_diff": mat, "cell_centres_max_diff_px": px,
            "passed": bool(mat <= TOL_H["four_points_matrix_max_abs"] and px <= TOL_H["four_points_pixels"])}


def _case_least_squares(seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    H_true = _project_homography()
    frame_pts = rng.uniform([300, 100], [950, 700], (144, 2))
    warped = hom.apply_homography(H_true, frame_pts) + rng.normal(0, 0.5, (144, 2))     # noise 0.5 px
    mine = hom.dlt(frame_pts, warped)
    ref, _ = cv2.findHomography(frame_pts, warped, 0)
    centres = hom.apply_homography(np.linalg.inv(H_true), _cell_centres())              # 144 points in the frame
    diff = _max_px(hom.apply_homography(mine, centres), hom.apply_homography(ref, centres))
    err_mine = float(hom.transfer_error(mine, centres, hom.apply_homography(H_true, centres)).mean())
    err_ref = float(hom.transfer_error(ref, centres, hom.apply_homography(H_true, centres)).mean())
    return {"name": "least_squares_vs_findHomography_method0",
            "description": "144 noisy pairs (sigma 0.5 px): DLT with normalization vs cv2.findHomography(method=0)",
            "max_diff_vs_opencv_px": diff, "mean_error_vs_truth_px_mine": err_mine,
            "mean_error_vs_truth_px_opencv": err_ref,
            "passed": bool(diff <= TOL_H["least_squares_vs_opencv_pixels"])}


def _case_ransac(outlier_fraction: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    H_true = _project_homography()
    n = 200
    frame_pts = rng.uniform([300, 100], [950, 700], (n, 2))
    warped = hom.apply_homography(H_true, frame_pts) + rng.normal(0, 0.5, (n, 2))
    outliers = rng.random(n) < outlier_fraction
    warped[outliers] = rng.uniform(0, 12 * CELL, (int(outliers.sum()), 2))              # wrong matches
    t0 = time.perf_counter()
    mine, mask = hom.ransac_homography(frame_pts, warped, threshold=3.0, seed=0)
    t_mine = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    ref, mask_ref = cv2.findHomography(frame_pts, warped, cv2.RANSAC, 3.0)
    t_ref = (time.perf_counter() - t0) * 1000
    probe = hom.apply_homography(np.linalg.inv(H_true), _cell_centres())
    truth = hom.apply_homography(H_true, probe)
    err_mine = float(hom.transfer_error(mine, probe, truth).max()) if mine is not None else float("inf")
    err_ref = float(hom.transfer_error(ref, probe, truth).max()) if ref is not None else float("inf")
    ratio = abs(int(mask.sum()) - int(mask_ref.sum())) / max(1, int(mask_ref.sum()))
    caught = float((~mask[outliers]).mean()) if outliers.any() else 1.0                 # outliers rejected
    return {"name": f"ransac_{int(outlier_fraction * 100)}pct_outliers",
            "description": f"{n} pairs, {int(outlier_fraction * 100)}% wrong matches: RANSAC vs cv2.findHomography(RANSAC)",
            "outliers_total": int(outliers.sum()), "outliers_rejected_fraction": caught,
            "inliers_mine": int(mask.sum()), "inliers_opencv": int(mask_ref.sum()),
            "inliers_difference_ratio": float(ratio),
            "max_error_vs_truth_px_mine": err_mine, "max_error_vs_truth_px_opencv": err_ref,
            "time_ms_mine": round(t_mine, 1), "time_ms_opencv": round(t_ref, 1),
            "passed": bool(err_mine <= TOL_H["ransac_error_vs_truth_pixels"]
                           and ratio <= TOL_H["ransac_inliers_vs_opencv_ratio"])}


def _case_orb(example: str = "example_2.jpg") -> dict:
    """Real matches: an example photo and a perspective-warped copy of it; the true H is known."""
    img = cv2.imread(str(EXAMPLES / example), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {"name": "real_orb_matches", "skipped": f"{example} not found", "passed": True}
    h, w = img.shape
    H_true = np.array([[0.92, 0.12, 25.0], [-0.08, 0.95, 18.0], [3e-5, -2e-5, 1.0]])
    warped = cv2.warpPerspective(img, H_true, (w, h))
    orb = cv2.ORB_create(2000)
    k1, d1 = orb.detectAndCompute(img, None)
    k2, d2 = orb.detectAndCompute(warped, None)
    if d1 is None or d2 is None:
        return {"name": "real_orb_matches", "skipped": "no ORB features", "passed": True}
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    if len(matches) < 12:
        return {"name": "real_orb_matches", "skipped": "too few matches", "passed": True}
    src = np.float64([k1[m.queryIdx].pt for m in matches])
    dst = np.float64([k2[m.trainIdx].pt for m in matches])
    mine, mask = hom.ransac_homography(src, dst, threshold=3.0, seed=0)
    ref, mask_ref = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    gx, gy = np.meshgrid(np.linspace(w * 0.1, w * 0.9, 8), np.linspace(h * 0.1, h * 0.9, 8))
    probe = np.stack([gx.ravel(), gy.ravel()], axis=1)
    truth = hom.apply_homography(H_true, probe)
    err_mine = float(hom.transfer_error(mine, probe, truth).mean()) if mine is not None else float("inf")
    err_ref = float(hom.transfer_error(ref, probe, truth).mean()) if ref is not None else float("inf")
    return {"name": "real_orb_matches",
            "description": f"ORB matches between {example} and a perspective-warped copy (true H known)",
            "matches": len(matches), "inliers_mine": int(mask.sum()), "inliers_opencv": int(mask_ref.sum()),
            "mean_error_vs_truth_px_mine": err_mine, "mean_error_vs_truth_px_opencv": err_ref,
            "passed": bool(err_mine <= TOL_H["orb_error_vs_truth_pixels"])}


def _case_normalization(seed: int = 3) -> dict:
    """Informational: the same DLT with and without coordinate normalization (large pixel coordinates)."""
    rng = np.random.default_rng(seed)
    H_true = np.array([[1.1, 0.25, 800.0], [-0.2, 0.9, 1200.0], [4e-4, -3e-4, 1.0]])
    pts = rng.uniform([2000, 2500], [3200, 3300], (40, 2))
    dst = hom.apply_homography(H_true, pts) + rng.normal(0, 0.3, (40, 2))
    truth = hom.apply_homography(H_true, pts)
    with_n = float(hom.transfer_error(hom.dlt(pts, dst, normalize=True), pts, truth).mean())
    without = float(hom.transfer_error(hom.dlt(pts, dst, normalize=False), pts, truth).mean())
    return {"name": "normalization_effect",
            "description": "informational: mean error vs truth with and without coordinate normalization",
            "mean_error_px_with_normalization": with_n, "mean_error_px_without_normalization": without,
            "passed": bool(with_n <= without + 1e-9)}


def run_homography_check() -> dict:
    cases = [_case_four_points(), _case_least_squares(), _case_ransac(0.1, 11), _case_ransac(0.3, 12),
             _case_ransac(0.5, 13), _case_orb("example_2.jpg"), _case_normalization()]
    return {"module": "scratch/homography.py", "task": "C12", "compared_with": f"OpenCV {cv2.__version__}",
            "tolerances": TOL_H, "cases": cases, "all_passed": all(c["passed"] for c in cases)}


# ======================================================================
# Morphology
# ======================================================================
def _ink_mask(name: str, width: int = 480) -> np.ndarray | None:
    """Binary mask (ink = 255) from a project example image: Otsu on the gray picture."""
    img = cv2.imread(str(EXAMPLES / name), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    scale = width / img.shape[1]
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, mask = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask


def _hand_like_mask(h: int = 240, w: int = 320) -> np.ndarray:
    """A synthetic 'hand over the grid' mask: palm, fingers, a small hole and specks of noise."""
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (160, 160), (70, 55), 0, 0, 360, 255, -1)
    for i, x in enumerate((100, 135, 170, 205)):
        cv2.rectangle(mask, (x, 40 + 8 * abs(i - 1)), (x + 22, 140), 255, -1)
    cv2.circle(mask, (160, 170), 6, 0, -1)
    rng = np.random.default_rng(5)
    mask[(rng.random((h, w)) < 0.01)] = 255
    mask[(rng.random((h, w)) < 0.01)] = 0
    return mask


def _gray_image() -> np.ndarray:
    img = cv2.imread(str(EXAMPLES / "example_2.jpg"), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return np.random.default_rng(0).integers(0, 256, (200, 260), dtype=np.uint8)
    return cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)


OPERATIONS = {
    "erosion": (mor.erosion, lambda a, k, it: cv2.erode(a, k, iterations=it)),
    "dilation": (mor.dilation, lambda a, k, it: cv2.dilate(a, k, iterations=it)),
    "opening": (mor.opening, lambda a, k, it: cv2.morphologyEx(a, cv2.MORPH_OPEN, k, iterations=it)),
    "closing": (mor.closing, lambda a, k, it: cv2.morphologyEx(a, cv2.MORPH_CLOSE, k, iterations=it)),
    "gradient": (mor.gradient, lambda a, k, it: cv2.morphologyEx(a, cv2.MORPH_GRADIENT, k, iterations=it)),
}
KERNELS = [("rect", 3), ("rect", 5), ("rect", 7), ("cross", 3), ("cross", 5), ("rect", 4)]
ITERATIONS = (1, 2)


def run_morphology_check() -> dict:
    images = {"example_1_ink_mask": _ink_mask("example_1.png"), "example_2_ink_mask": _ink_mask("example_2.jpg"),
              "hand_like_mask": _hand_like_mask(), "example_2_gray": _gray_image()}
    cases = []
    for image_name, img in images.items():
        if img is None:
            continue
        for op_name, (mine_fn, ref_fn) in OPERATIONS.items():
            different, worst, configs = 0, 0, 0
            t_mine = t_ref = 0.0
            for shape, size in KERNELS:
                kernel = mor.structuring_element(shape, size)
                for it in ITERATIONS:
                    t0 = time.perf_counter()
                    mine = mine_fn(img, kernel, it)
                    t_mine += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    ref = ref_fn(img, kernel, it)
                    t_ref += time.perf_counter() - t0
                    n_diff = int((mine != ref).sum())
                    different += n_diff
                    worst = max(worst, int(np.abs(mine.astype(int) - ref.astype(int)).max()))
                    configs += 1
            cases.append({"image": image_name, "image_shape": list(img.shape), "operation": op_name,
                          "kernel_configs_tested": configs, "different_pixels_total": different,
                          "max_gray_difference": worst,
                          "time_ms_mine_total": round(t_mine * 1000, 1), "time_ms_opencv_total": round(t_ref * 1000, 1),
                          "passed": bool(different <= TOL_M["different_pixels"])})
    return {"module": "scratch/morphology.py", "task": "C13", "compared_with": f"OpenCV {cv2.__version__}",
            "tolerances": TOL_M, "kernels": [f"{s} {k}x{k}" for s, k in KERNELS], "iterations": list(ITERATIONS),
            "cases": cases, "all_passed": all(c["passed"] for c in cases)}


# ======================================================================
def run_all(out_dir: Path | str | None = None) -> dict:
    out_dir = Path(out_dir) if out_dir else ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {"homography": run_homography_check(), "morphology": run_morphology_check()}
    (out_dir / "homography_check.json").write_text(json.dumps(results["homography"], indent=2), encoding="utf-8")
    (out_dir / "morphology_check.json").write_text(json.dumps(results["morphology"], indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    out = run_all()
    for name, data in out.items():
        failed = [c.get("name") or f"{c['image']}/{c['operation']}" for c in data["cases"] if not c["passed"]]
        print(f"[{name}] {'ALL PASSED' if data['all_passed'] else 'FAILED: ' + ', '.join(failed)} "
              f"({len(data['cases'])} cases) -> results/{name}_check.json")
    sys.exit(0 if all(d["all_passed"] for d in out.values()) else 1)
