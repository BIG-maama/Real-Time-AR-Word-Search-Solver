"""T6 (A): bilinear inverse warping written with NumPy only, compared with OpenCV."""
import ast
import json
from pathlib import Path

import cv2
import numpy as np

from scratch.check_a import _picture, run_all
from scratch.warping import bilinear_sample, warp_perspective_bilinear

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scratch" / "warping.py"


def _image():
    return _picture(color=True)[0]          # the project example when it exists, else a synthetic sheet


def _homography():
    return cv2.getPerspectiveTransform(np.float32([[449, 139], [889, 206], [838, 676], [361, 600]]),
                                       np.float32([[0, 0], [600, 0], [600, 600], [0, 600]]))


def test_matches_opencv_on_gray():
    gray = cv2.cvtColor(_image(), cv2.COLOR_BGR2GRAY)
    mine = warp_perspective_bilinear(gray, _homography(), (600, 600)).astype(int)
    ref = cv2.warpPerspective(gray, _homography(), (600, 600), flags=cv2.INTER_LINEAR).astype(int)
    diff = np.abs(mine - ref)
    assert diff.mean() < 0.5 and diff.max() <= 2


def test_matches_opencv_on_color_with_outside_pixels():
    img = _image()
    H = cv2.getRotationMatrix2D((300, 300), 17, 0.8)
    H = np.vstack([H, [0, 0, 1]])                                  # part of the output comes from outside the image
    mine = warp_perspective_bilinear(img, H, (900, 700)).astype(int)
    ref = cv2.warpPerspective(img, H, (900, 700), flags=cv2.INTER_LINEAR).astype(int)
    assert mine.shape == ref.shape and np.abs(mine - ref).mean() < 0.7


def test_identity_returns_the_same_image():
    img = _image()
    assert np.array_equal(warp_perspective_bilinear(img, np.eye(3), img.shape[1::-1]), img)


def test_bilinear_sample_center_of_four_pixels():
    img = np.array([[0, 100], [200, 40]], np.uint8)
    value = bilinear_sample(img, np.array([0.5]), np.array([0.5]))[0]
    assert abs(value - 85.0) < 1e-9


def test_module_uses_numpy_only_and_no_pixel_loops():
    tree = ast.parse(SOURCE.read_text())
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert "cv2" not in imported
    assert not [n for n in ast.walk(tree) if isinstance(n, (ast.For, ast.While))], "use vectorization, not loops"


def test_check_script_writes_the_json_file_and_all_cases_pass(tmp_path):
    results = run_all(tmp_path)
    data = json.loads((tmp_path / "warping_check.json").read_text(encoding="utf-8"))
    assert data["all_passed"] and data["cases"] and "tolerances" in data
    assert results["warping"]["all_passed"]
