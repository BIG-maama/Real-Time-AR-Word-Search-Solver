"""T6 (B): template matching (NCC) and connected components written with NumPy only, compared with OpenCV."""
import ast
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scratch import components as comp
from scratch import ncc
from scratch.check_b import example_gray, run_all, same_components

ROOT = Path(__file__).resolve().parents[1]
CV = {"zncc": cv2.TM_CCOEFF_NORMED, "ncc": cv2.TM_CCORR_NORMED, "ssd": cv2.TM_SQDIFF}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    return names


def _picture():
    return example_gray()[0]


# ----------------------------------------------------------------------
# template matching
# ----------------------------------------------------------------------
@pytest.mark.parametrize("engine", ["fft", "direct"])
@pytest.mark.parametrize("method", ["zncc", "ncc", "ssd"])
def test_scores_equal_opencv(method, engine):
    image = _picture()
    template = image[40:72, 60:92].copy()
    ref = cv2.matchTemplate(image, template, CV[method]).astype(np.float64)
    mine = ncc.match_template(image, template, method, engine)
    scale = ref.max() if method == "ssd" else 1.0
    assert mine.shape == ref.shape
    assert np.abs(mine - ref).max() / scale < 1e-3


def test_both_engines_agree():
    rng = np.random.default_rng(0)
    image, template = rng.random((70, 90)) * 255, rng.random((13, 21)) * 255
    for method in ncc.METHODS:
        a, b = ncc.match_template(image, template, method, "fft"), ncc.match_template(image, template, method, "direct")
        assert np.allclose(a, b, rtol=1e-7, atol=1e-6 * max(1.0, np.abs(b).max()))


def test_exact_copy_scores_one_at_its_own_position():
    image = _picture()
    template = image[33:65, 21:53].copy()
    scores = ncc.zncc_map(image, template)
    (x, y), value = ncc.best_match(scores)
    assert (x, y) == (21, 33) and abs(value - 1.0) < 1e-9
    assert scores.max() <= 1.0 + 1e-9 and scores.min() >= -1.0 - 1e-9


def test_zncc_ignores_gain_and_bias_but_ssd_and_ncc_do_not():
    rng = np.random.default_rng(1)
    image = rng.random((60, 80)) * 200
    template = image[10:30, 20:45].copy()
    base = ncc.zncc_map(image, template)
    lit = ncc.zncc_map(0.4 * image + 55.0, template)                 # other light: a * I + b
    assert np.allclose(base, lit, atol=1e-9)
    assert abs(ncc.ncc_map(0.4 * image + 55.0, template)[10, 20] - 1.0) > 1e-3
    assert ncc.ssd_map(0.4 * image + 55.0, template)[10, 20] > 1000.0


def test_inverted_picture_gives_minus_one():
    rng = np.random.default_rng(2)
    image = rng.random((50, 60)) * 255
    template = image[5:25, 8:30].copy()
    assert abs(ncc.zncc_map(255.0 - image, template)[5, 8] + 1.0) < 1e-9


def test_flat_window_gives_zero_not_nan():
    image = np.full((40, 40), 90.0)
    image[:, 25:] = np.arange(15) * 10.0
    template = np.arange(64, dtype=float).reshape(8, 8)
    for engine in ncc.ENGINES:
        scores = ncc.zncc_map(image, template, engine)
        assert np.isfinite(scores).all() and scores[0, 0] == 0.0
        assert np.isfinite(ncc.ncc_map(image, template, engine)).all()


def test_ssd_best_match_is_the_minimum():
    rng = np.random.default_rng(3)
    image = rng.random((40, 50)) * 255
    template = image[7:19, 11:25].copy()
    scores = ncc.ssd_map(image, template)
    assert ncc.best_match(scores, "ssd") == ((11, 7), pytest.approx(0.0, abs=1e-6))


def test_window_sums_match_a_slow_computation():
    a = np.random.default_rng(4).random((15, 18))
    sums = ncc.window_sums(a, 4, 6)
    assert sums.shape == (12, 13)
    assert np.isclose(sums[3, 5], a[3:7, 5:11].sum())


def test_ncc_input_errors():
    with pytest.raises(ValueError):
        ncc.match_template(np.zeros((10, 10)), np.zeros((11, 3)))
    with pytest.raises(ValueError):
        ncc.match_template(np.zeros((10, 10, 3)), np.zeros((3, 3)))
    with pytest.raises(ValueError):
        ncc.match_template(np.zeros((10, 10)), np.zeros((3, 3)), method="nope")
    with pytest.raises(ValueError):
        ncc.match_template(np.zeros((10, 10)), np.zeros((3, 3)), engine="nope")


def test_ncc_module_uses_numpy_only_and_no_loops():
    path = ROOT / "scratch" / "ncc.py"
    assert "cv2" not in _imports(path)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assert not [n for n in ast.walk(tree) if isinstance(n, (ast.For, ast.While))], "use whole-array operations"


# ----------------------------------------------------------------------
# connected components
# ----------------------------------------------------------------------
@pytest.mark.parametrize("connectivity", [4, 8])
@pytest.mark.parametrize("density", [0.05, 0.3, 0.5, 0.7])
@pytest.mark.parametrize("shape", [(1, 1), (1, 17), (17, 1), (7, 13), (64, 80)])
def test_same_components_as_opencv_on_random_masks(connectivity, density, shape):
    rng = np.random.default_rng(int(density * 100) + shape[0] * 7 + shape[1])
    mask = (rng.random(shape) < density).astype(np.uint8) * 255
    ok, why = same_components(comp.connected_components(mask, connectivity),
                              cv2.connectedComponentsWithStats(mask, connectivity=connectivity))
    assert ok, why


def test_labels_identical_to_opencv_for_4_connectivity():
    rng = np.random.default_rng(9)
    mask = (rng.random((90, 120)) < 0.45).astype(np.uint8) * 255
    mine = comp.connected_components(mask, 4)
    ref = cv2.connectedComponentsWithStats(mask, connectivity=4)
    assert mine[0] == ref[0] and np.array_equal(mine[1], ref[1]) and np.array_equal(mine[2], ref[2])
    assert np.allclose(mine[3], ref[3])


def test_same_components_on_a_letter_sheet():
    from scratch.check_b import ink_mask, letter_sheet
    mask = ink_mask(letter_sheet())
    for connectivity in (4, 8):
        ok, why = same_components(comp.connected_components(mask, connectivity),
                                  cv2.connectedComponentsWithStats(mask, connectivity=connectivity))
        assert ok, why


def test_diagonal_pixels_are_joined_only_by_8_connectivity():
    mask = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], np.uint8)
    assert comp.connected_components(mask, 8)[0] == 2          # background + 1 component
    assert comp.connected_components(mask, 4)[0] == 4          # background + 3 components


def test_u_shape_is_one_component_even_though_its_runs_meet_late():
    mask = np.zeros((6, 7), np.uint8)
    mask[0:5, 1] = 255
    mask[0:5, 5] = 255
    mask[4, 1:6] = 255                                         # the two arms meet only at the bottom
    count, labels, stats, centroids = comp.connected_components(mask, 4)
    assert count == 2 and stats[1].tolist() == [1, 0, 5, 5, 13]
    assert set(np.unique(labels)) == {0, 1}


def test_ring_has_one_component_and_the_hole_is_background():
    mask = np.zeros((9, 9), np.uint8)
    mask[2:7, 2:7] = 255
    mask[3:6, 3:6] = 0
    count, labels, stats, _ = comp.connected_components(mask, 8)
    assert count == 2 and stats[1, comp.AREA] == 16 and (labels == 0).sum() == 81 - 16


def test_labels_follow_raster_order_of_the_first_pixel_and_stats_layout():
    mask = np.zeros((6, 8), np.uint8)
    mask[1, 5:7] = 255                                         # first in raster order (row 1)
    mask[3:5, 1:3] = 255                                       # second
    count, labels, stats, centroids = comp.connected_components(mask, 8)
    assert count == 3 and labels[1, 5] == 1 and labels[3, 1] == 2
    assert stats[1].tolist() == [5, 1, 2, 1, 2] and stats[2].tolist() == [1, 3, 2, 2, 4]
    assert np.allclose(centroids[1], [5.5, 1.0]) and np.allclose(centroids[2], [1.5, 3.5])


def test_empty_and_full_images():
    count, labels, stats, _ = comp.connected_components(np.zeros((5, 6), np.uint8))
    assert count == 1 and not labels.any() and stats[0].tolist() == [0, 0, 6, 5, 30]
    count, labels, stats, centroids = comp.connected_components(np.full((5, 6), 255, np.uint8))
    assert count == 2 and (labels == 1).all() and stats[1].tolist() == [0, 0, 6, 5, 30]
    assert stats[0].tolist() == [0, 0, 0, 0, 0] and np.allclose(centroids[1], [2.5, 2.0])


def test_accepts_bool_and_any_non_zero_value_and_keeps_the_input():
    mask = np.zeros((10, 10), np.uint8)
    mask[2:5, 2:5] = 7
    before = mask.copy()
    a = comp.connected_components(mask)
    b = comp.connected_components(mask != 0)
    assert a[0] == b[0] == 2 and np.array_equal(a[1], b[1]) and np.array_equal(mask, before)
    assert a[1].dtype == np.int32 and a[2].dtype == np.int32


def test_component_mask_cuts_one_letter_out():
    mask = np.zeros((8, 8), np.uint8)
    mask[1:3, 1:3] = 255
    mask[5:7, 5:7] = 255
    _, labels, _, _ = comp.connected_components(mask)
    cut = comp.component_mask(labels, 2)
    assert cut.dtype == np.uint8 and cut[5, 5] == 255 and cut[1, 1] == 0


def test_components_input_errors():
    with pytest.raises(ValueError):
        comp.connected_components(np.zeros((4, 4, 3), np.uint8))
    with pytest.raises(ValueError):
        comp.connected_components(np.zeros((4, 4), np.uint8), connectivity=6)


def test_components_module_uses_numpy_only_and_no_pixel_loops():
    path = ROOT / "scratch" / "components.py"
    assert "cv2" not in _imports(path)
    source = path.read_text(encoding="utf-8")
    for forbidden in ("range(h)", "range(w)", "range(height)", "range(width)"):
        assert forbidden not in source                          # the only loop is over touching pairs of runs


# ----------------------------------------------------------------------
# the report files
# ----------------------------------------------------------------------
def test_check_script_writes_both_json_files_and_all_cases_pass(tmp_path):
    results = run_all(tmp_path)
    for name in ("ncc", "components"):
        data = json.loads((tmp_path / f"{name}_check.json").read_text(encoding="utf-8"))
        assert data["all_passed"] and data["cases"] and "tolerances" in data
        assert results[name]["all_passed"]
