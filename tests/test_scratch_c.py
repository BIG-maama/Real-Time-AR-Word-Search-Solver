"""T6 (C): homography (DLT + RANSAC) and morphology written with NumPy only, compared with OpenCV."""
import ast
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scratch import homography as hom
from scratch import morphology as mor
from scratch.check_c import run_all

ROOT = Path(__file__).resolve().parents[1]
CELL = 64


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    return names


def _true_h():
    src = np.float32([[449, 139], [889, 206], [838, 676], [361, 600]])
    dst = np.float32([[0, 0], [600, 0], [600, 600], [0, 600]])
    return cv2.getPerspectiveTransform(src, dst).astype(np.float64)


def _noisy_pairs(n=150, noise=0.5, outliers=0.0, seed=0):
    rng = np.random.default_rng(seed)
    H = _true_h()
    src = rng.uniform([300, 100], [950, 700], (n, 2))
    dst = hom.apply_homography(H, src) + rng.normal(0, noise, (n, 2))
    bad = rng.random(n) < outliers
    dst[bad] = rng.uniform(0, 600, (int(bad.sum()), 2))
    return src, dst, bad, H


def _mask_image():
    img = cv2.imread(str(ROOT / "data" / "examples" / "example_2.jpg"), cv2.IMREAD_GRAYSCALE)
    assert img is not None, "data/examples/example_2.jpg is missing"
    img = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
    _, mask = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask


# ----------------------------------------------------------------------
# homography
# ----------------------------------------------------------------------
def test_dlt_four_points_equals_opencv():
    src = np.float32([[449, 139], [889, 206], [838, 676], [361, 600]])
    dst = np.float32([[0, 0], [600, 0], [600, 600], [0, 600]])
    ref = cv2.getPerspectiveTransform(src, dst)
    assert np.abs(hom.get_perspective_transform(src, dst) - ref / ref[2, 2]).max() < 1e-6


def test_dlt_maps_the_given_points_exactly():
    src, dst, _, _ = _noisy_pairs(n=4, noise=0.0)
    H = hom.dlt(src, dst)
    assert hom.transfer_error(H, src, dst).max() < 1e-6


def test_dlt_least_squares_close_to_opencv():
    src, dst, _, H_true = _noisy_pairs()
    mine = hom.dlt(src, dst)
    ref, _ = cv2.findHomography(src, dst, 0)
    probe = np.random.default_rng(1).uniform([350, 150], [900, 650], (50, 2))
    diff = np.linalg.norm(hom.apply_homography(mine, probe) - hom.apply_homography(ref, probe), axis=1)
    assert diff.max() < 0.25
    assert hom.transfer_error(mine, probe, hom.apply_homography(H_true, probe)).mean() < 0.3


def test_normalization_makes_centre_zero_and_mean_distance_sqrt2():
    pts = np.random.default_rng(0).uniform(1000, 3000, (30, 2))
    T, normalized = hom.normalize_points(pts)
    assert np.allclose(normalized.mean(axis=0), 0, atol=1e-9)
    assert abs(np.linalg.norm(normalized, axis=1).mean() - np.sqrt(2)) < 1e-9
    assert np.allclose(hom.apply_homography(T, pts), normalized)


def test_normalization_is_not_worse_than_plain_dlt_on_large_coordinates():
    rng = np.random.default_rng(3)
    H = np.array([[1.1, 0.25, 800.0], [-0.2, 0.9, 1200.0], [4e-4, -3e-4, 1.0]])
    pts = rng.uniform([2000, 2500], [3200, 3300], (40, 2))
    dst = hom.apply_homography(H, pts) + rng.normal(0, 0.3, (40, 2))
    truth = hom.apply_homography(H, pts)
    with_n = hom.transfer_error(hom.dlt(pts, dst, normalize=True), pts, truth).mean()
    without = hom.transfer_error(hom.dlt(pts, dst, normalize=False), pts, truth).mean()
    assert with_n <= without + 1e-9


def test_plain_dlt_breaks_with_one_outlier_but_ransac_does_not():
    src, dst, _, H_true = _noisy_pairs(n=60, noise=0.2)
    dst = dst.copy()
    dst[0] += [300, -250]                                       # one wrong match
    probe = np.random.default_rng(2).uniform([350, 150], [900, 650], (40, 2))
    truth = hom.apply_homography(H_true, probe)
    plain_error = hom.transfer_error(hom.dlt(src, dst), probe, truth).mean()
    H, mask = hom.ransac_homography(src, dst, seed=0)
    assert not mask[0]
    assert hom.transfer_error(H, probe, truth).mean() < 0.5 < plain_error


@pytest.mark.parametrize("fraction", [0.1, 0.3, 0.5])
def test_ransac_rejects_outliers_and_matches_opencv(fraction):
    src, dst, bad, H_true = _noisy_pairs(n=200, outliers=fraction, seed=int(fraction * 100))
    H, mask = hom.ransac_homography(src, dst, threshold=3.0, seed=0)
    _, mask_cv = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    assert H is not None
    assert (~mask[bad]).mean() > 0.95                           # almost every wrong match is rejected
    assert abs(int(mask.sum()) - int(mask_cv.sum())) <= 0.05 * mask_cv.sum()
    probe = np.random.default_rng(4).uniform([350, 150], [900, 650], (50, 2))
    assert hom.transfer_error(H, probe, hom.apply_homography(H_true, probe)).max() < 1.0


def test_ransac_is_repeatable_with_the_same_seed():
    src, dst, _, _ = _noisy_pairs(outliers=0.3)
    h1, m1 = hom.ransac_homography(src, dst, seed=7)
    h2, m2 = hom.ransac_homography(src, dst, seed=7)
    assert np.array_equal(m1, m2) and np.allclose(h1, h2)


def test_ransac_returns_none_when_everything_is_random():
    rng = np.random.default_rng(0)
    H, mask = hom.ransac_homography(rng.uniform(0, 600, (40, 2)), rng.uniform(0, 600, (40, 2)),
                                    threshold=1.0, max_iters=300, seed=0)
    assert H is None or mask.sum() < 12                          # no real model: very few "inliers"


def test_homography_input_errors():
    pts = np.zeros((3, 2))
    with pytest.raises(ValueError):
        hom.dlt(pts, pts)                                       # fewer than 4 pairs
    with pytest.raises(ValueError):
        hom.dlt(np.zeros((5, 2)), np.zeros((4, 2)))             # different lengths
    with pytest.raises(ValueError):
        hom.ransac_homography(pts, pts)
    with pytest.raises(ValueError):
        hom.get_perspective_transform(np.zeros((5, 2)), np.zeros((5, 2)))


def test_apply_homography_identity_and_translation():
    pts = np.array([[1.0, 2.0], [30.0, 40.0]])
    assert np.allclose(hom.apply_homography(np.eye(3), pts), pts)
    T = np.array([[1, 0, 5], [0, 1, -3], [0, 0, 1.0]])
    assert np.allclose(hom.apply_homography(T, pts), pts + [5, -3])


def test_homography_module_uses_numpy_only():
    assert "cv2" not in _imports(ROOT / "scratch" / "homography.py")


# ----------------------------------------------------------------------
# morphology
# ----------------------------------------------------------------------
OPS = {
    "erosion": (mor.erosion, lambda a, k, it: cv2.erode(a, k, iterations=it)),
    "dilation": (mor.dilation, lambda a, k, it: cv2.dilate(a, k, iterations=it)),
    "opening": (mor.opening, lambda a, k, it: cv2.morphologyEx(a, cv2.MORPH_OPEN, k, iterations=it)),
    "closing": (mor.closing, lambda a, k, it: cv2.morphologyEx(a, cv2.MORPH_CLOSE, k, iterations=it)),
    "gradient": (mor.gradient, lambda a, k, it: cv2.morphologyEx(a, cv2.MORPH_GRADIENT, k, iterations=it)),
}


@pytest.mark.parametrize("op", list(OPS))
@pytest.mark.parametrize("shape,size", [("rect", 3), ("rect", 5), ("cross", 3), ("cross", 5), ("rect", 4)])
@pytest.mark.parametrize("iterations", [1, 2])
def test_morphology_identical_to_opencv_on_project_mask(op, shape, size, iterations):
    mask, kernel = _mask_image(), mor.structuring_element(shape, size)
    mine_fn, ref_fn = OPS[op]
    assert np.array_equal(mine_fn(mask, kernel, iterations), ref_fn(mask, kernel, iterations))


@pytest.mark.parametrize("op", list(OPS))
def test_morphology_identical_to_opencv_on_gray_image(op):
    gray = np.random.default_rng(0).integers(0, 256, (90, 110), dtype=np.uint8)
    kernel = mor.structuring_element("rect", 3)
    mine_fn, ref_fn = OPS[op]
    assert np.array_equal(mine_fn(gray, kernel, 1), ref_fn(gray, kernel, 1))


def test_default_kernel_is_3x3_rectangle():
    mask = _mask_image()
    assert np.array_equal(mor.erosion(mask), cv2.erode(mask, np.ones((3, 3), np.uint8)))
    assert np.array_equal(mor.dilation(mask), cv2.dilate(mask, np.ones((3, 3), np.uint8)))


def test_erosion_removes_a_speck_and_shrinks_a_square():
    img = np.zeros((20, 20), np.uint8)
    img[5:12, 5:12] = 255                                       # 7 x 7 square
    img[17, 17] = 255                                           # isolated speck
    out = mor.erosion(img, mor.structuring_element("rect", 3))
    assert out[17, 17] == 0
    assert (out == 255).sum() == 25                             # 5 x 5 left


def test_opening_removes_speck_but_keeps_big_shape():
    img = np.zeros((30, 30), np.uint8)
    img[5:20, 5:20] = 255
    img[25, 25] = 255
    out = mor.opening(img, mor.structuring_element("rect", 3))
    assert out[25, 25] == 0 and np.array_equal(out[5:20, 5:20], img[5:20, 5:20])


def test_closing_fills_a_small_hole():
    img = np.zeros((30, 30), np.uint8)
    img[5:25, 5:25] = 255
    img[14, 14] = 0                                             # hole of one pixel
    assert mor.closing(img, mor.structuring_element("rect", 3))[14, 14] == 255


def test_gradient_is_the_outline():
    img = np.zeros((20, 20), np.uint8)
    img[5:15, 5:15] = 255
    out = mor.gradient(img, mor.structuring_element("rect", 3))
    assert out[10, 10] == 0 and out[5, 8] == 255 and out[4, 8] == 255


def test_border_does_not_erode_a_shape_that_touches_the_image_edge():
    img = np.full((10, 10), 255, np.uint8)
    assert np.array_equal(mor.erosion(img, mor.structuring_element("rect", 3)), img)   # like OpenCV


def test_morphology_does_not_change_the_input_and_keeps_dtype():
    mask = _mask_image()
    before = mask.copy()
    for fn in (mor.erosion, mor.dilation, mor.opening, mor.closing, mor.gradient):
        out = fn(mask, mor.structuring_element("cross", 3))
        assert out.dtype == mask.dtype and out.shape == mask.shape
    assert np.array_equal(mask, before)


def test_zero_iterations_returns_a_copy():
    mask = _mask_image()
    out = mor.erosion(mask, iterations=0)
    assert np.array_equal(out, mask) and out is not mask


def test_morphology_input_errors():
    with pytest.raises(ValueError):
        mor.erosion(np.zeros((5, 5, 3), np.uint8))
    with pytest.raises(ValueError):
        mor.dilation(np.zeros((5, 5), np.uint8), np.zeros((3, 3), np.uint8))
    with pytest.raises(ValueError):
        mor.structuring_element("circle", 3)


def test_morphology_module_uses_numpy_only_and_no_pixel_loops():
    path = ROOT / "scratch" / "morphology.py"
    assert "cv2" not in _imports(path)
    # the only loops allowed are over the kernel cells / iterations, never `for y in range(height)`
    source = path.read_text(encoding="utf-8")
    assert "range(h)" not in source and "range(w)" not in source and "range(height)" not in source


# ----------------------------------------------------------------------
# the report files (C12 / C13)
# ----------------------------------------------------------------------
def test_check_script_writes_both_json_files_and_all_cases_pass(tmp_path):
    results = run_all(tmp_path)
    for name in ("homography", "morphology"):
        data = json.loads((tmp_path / f"{name}_check.json").read_text(encoding="utf-8"))
        assert data["all_passed"] and data["cases"] and "tolerances" in data
        assert results[name]["all_passed"]
