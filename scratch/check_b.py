"""T6 (B) - compare scratch/ncc.py and scratch/components.py with OpenCV.

Run from the project folder:      python -m scratch.check_b

Writes:  results/ncc_check.json          (template matching, NCC)
         results/components_check.json   (connected components labeling)

This file is the CHECKER, so it is allowed to use OpenCV. The two modules that are
checked (ncc.py, components.py) do not use it.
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

from scratch import components as comp          # noqa: E402
from scratch import ncc                         # noqa: E402

EXAMPLES = ROOT / "data" / "examples"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# ---- accepted differences (written into the JSON files) ----------------
TOL_N = {
    "zncc_ncc_vs_opencv_max_abs": 1e-3,         # OpenCV works in float32 (we measured ~5e-5)
    "ssd_vs_opencv_relative_to_max": 1e-4,
    "best_position": 0,                         # the best position must be the same pixel
}
TOL_C = {"different_components": 0}            # same pixels / area / box / centroid for every component

CV_METHODS = {"zncc": cv2.TM_CCOEFF_NORMED, "ncc": cv2.TM_CCORR_NORMED, "ssd": cv2.TM_SQDIFF}


# ======================================================================
# test pictures (project examples when they exist, otherwise a synthetic letter sheet)
# ======================================================================
def letter_sheet(rows: int = 12, cols: int = 12, cell: int = 40, seed: int = 0, font=cv2.FONT_HERSHEY_SIMPLEX) -> np.ndarray:
    """Gray picture of a letter grid on paper (dark letters, light background, a little noise)."""
    rng = np.random.default_rng(seed)
    img = np.full((rows * cell + 20, cols * cell + 20), 225, np.uint8)
    for r in range(rows):
        for c in range(cols):
            letter = LETTERS[rng.integers(26)]
            (tw, th), _ = cv2.getTextSize(letter, font, 1.0, 2)
            org = (10 + c * cell + (cell - tw) // 2, 10 + r * cell + (cell + th) // 2)
            cv2.putText(img, letter, org, font, 1.0, 30, 2, cv2.LINE_AA)
    noise = rng.normal(0, 4, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def example_gray(name: str = "example_2.jpg", width: int = 640) -> tuple[np.ndarray, str]:
    img = cv2.imread(str(EXAMPLES / name), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return letter_sheet(), "synthetic letter sheet"
    scale = width / img.shape[1]
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), name


def ink_mask(gray: np.ndarray) -> np.ndarray:
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask


# ======================================================================
# NCC
# ======================================================================
def _case_vs_opencv(name: str, image: np.ndarray, template: np.ndarray, source: str) -> dict:
    rows = []
    ok = True
    for method, cv_method in CV_METHODS.items():
        ref = cv2.matchTemplate(image, template, cv_method).astype(np.float64)
        for engine in ncc.ENGINES:
            t0 = time.perf_counter()
            mine = ncc.match_template(image, template, method, engine)
            t_mine = (time.perf_counter() - t0) * 1000
            if method == "ssd":
                diff = float(np.abs(mine - ref).max() / max(ref.max(), 1.0))
                limit = TOL_N["ssd_vs_opencv_relative_to_max"]
            else:
                diff = float(np.abs(mine - ref).max())
                limit = TOL_N["zncc_ncc_vs_opencv_max_abs"]
            pos_mine, _ = ncc.best_match(mine, method)
            pos_ref = tuple(int(v) for v in (cv2.minMaxLoc(ref)[2] if method == "ssd" else cv2.minMaxLoc(ref)[3]))
            same_pos = pos_mine == pos_ref
            passed = bool(diff <= limit and mine.shape == ref.shape and same_pos)
            ok &= passed
            rows.append({"method": method, "engine": engine, "max_diff": diff, "limit": limit,
                         "best_position_mine": list(pos_mine), "best_position_opencv": list(pos_ref),
                         "time_ms_mine": round(t_mine, 1), "passed": passed})
    t0 = time.perf_counter()
    cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    return {"name": name, "description": f"{source}: image {image.shape[::-1]} px, template {template.shape[::-1]} px",
            "comparisons": rows, "time_ms_opencv_zncc": round((time.perf_counter() - t0) * 1000, 1), "passed": ok}


def _glyph(letter: str, font, thickness: int, size: int = 32) -> np.ndarray:
    """White letter on black, cut to its box and centred in size x size (like the project's templates)."""
    canvas = np.zeros((160, 160), np.uint8)
    cv2.putText(canvas, letter, (30, 125), font, 4, 255, thickness, cv2.LINE_AA)
    ys, xs = np.nonzero(canvas > 127)
    crop = canvas[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    scale = (size - 4) / max(crop.shape)
    w, h = max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))
    out = np.zeros((size, size), np.uint8)
    out[(size - h) // 2:(size - h) // 2 + h, (size - w) // 2:(size - w) // 2 + w] = \
        cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)
    return out


def _case_light_change(image: np.ndarray, source: str) -> dict:
    """The same picture under another light (gain and bias): ZNCC finds the same place, SSD does not."""
    img = image.astype(np.float32)
    y, x, size = image.shape[0] // 3, image.shape[1] // 3, 32
    template = img[y:y + size, x:x + size].copy()
    result = {"name": "light_change", "description": f"{source}: template cut from the image, search in 0.5*I + 70",
              "true_position": [x, y]}
    ok = True
    for label, picture in (("same_light", img), ("gain_0.5_bias_70", 0.5 * img + 70.0)):
        entry = {}
        for method in ("zncc", "ncc", "ssd"):
            scores = ncc.match_template(picture, template, method)
            pos, value = ncc.best_match(scores, method)
            entry[method] = {"best_position": list(pos), "score_there": value,
                             "score_at_true_position": float(scores[y, x]),
                             "found_the_true_place": bool(pos == (x, y))}
        result[label] = entry
    ok = result["gain_0.5_bias_70"]["zncc"]["found_the_true_place"] and result["gain_0.5_bias_70"]["zncc"]["score_there"] > 0.999
    result["passed"] = bool(ok)
    return result


def _case_letters_under_light() -> dict:
    """26 letters (a different font from the templates) classified by ZNCC and by SSD, clean and with other light."""
    templates = {c: _glyph(c, cv2.FONT_HERSHEY_SIMPLEX, 8).astype(np.float64) for c in LETTERS}
    rng = np.random.default_rng(7)
    conditions = {"clean": (1.0, 0.0), "darker_gain_0.4": (0.4, 0.0), "brighter_bias_+90": (1.0, 90.0),
                  "gain_0.5_bias_+60": (0.5, 60.0)}
    result = {"name": "letters_zncc_vs_ssd",
              "description": "26 letters in FONT_HERSHEY_COMPLEX against templates in FONT_HERSHEY_SIMPLEX "
                             "(+-2 px shift allowed, noise sigma 6), under different light",
              "accuracy": {}}
    for label, (gain, bias) in conditions.items():
        correct = {"zncc": 0, "ssd": 0}
        for letter in LETTERS:
            cell = _glyph(letter, cv2.FONT_HERSHEY_COMPLEX, 6).astype(np.float64)
            cell = gain * cell + bias + rng.normal(0, 6, cell.shape)
            padded = np.pad(cell, 2, mode="edge")
            for method in ("zncc", "ssd"):
                score = {c: (ncc.best_match(m := ncc.match_template(padded, t, method), method)[1])
                         for c, t in templates.items()}
                pick = min(score, key=score.get) if method == "ssd" else max(score, key=score.get)
                correct[method] += pick == letter
        result["accuracy"][label] = {"zncc": f"{correct['zncc']}/26", "ssd": f"{correct['ssd']}/26"}
    zncc_all = [int(v["zncc"].split("/")[0]) for v in result["accuracy"].values()]
    result["passed"] = bool(max(zncc_all) - min(zncc_all) == 0)       # ZNCC: the same result under every light
    return result


def _case_speed() -> dict:
    image = letter_sheet(rows=16, cols=24, cell=40)
    big = cv2.resize(image, (1280, 720), interpolation=cv2.INTER_LINEAR)
    template = big[300:332, 400:432].copy()
    out = {"name": "speed_1280x720_template_32x32", "description": "ZNCC of a 32 x 32 template over a 1280 x 720 picture"}
    for engine in ncc.ENGINES:
        t0 = time.perf_counter()
        ncc.zncc_map(big, template, engine)
        out[f"time_ms_{engine}"] = round((time.perf_counter() - t0) * 1000, 1)
    t0 = time.perf_counter()
    cv2.matchTemplate(big, template, cv2.TM_CCOEFF_NORMED)
    out["time_ms_opencv"] = round((time.perf_counter() - t0) * 1000, 1)
    out["passed"] = True                                                # informational
    return out


def run_ncc_check() -> dict:
    gray, source = example_gray()
    cell = _glyph("R", cv2.FONT_HERSHEY_SIMPLEX, 8)
    template = gray[gray.shape[0] // 4:gray.shape[0] // 4 + 32, gray.shape[1] // 4:gray.shape[1] // 4 + 32].copy()
    cases = [_case_vs_opencv("project_picture_patch", gray, template, source),
             _case_vs_opencv("noise_picture", (np.random.default_rng(1).random((90, 120)) * 255).astype(np.uint8),
                             (np.random.default_rng(2).random((17, 23)) * 255).astype(np.uint8), "random noise, non-square template"),
             _case_vs_opencv("letter_in_padded_cell", np.pad(cell, 2), _glyph("R", cv2.FONT_HERSHEY_DUPLEX, 7), "36 x 36 cell, 32 x 32 template (the reader's case)"),
             _case_light_change(gray, source), _case_letters_under_light(), _case_speed()]
    return {"module": "scratch/ncc.py", "task": "T6-B", "compared_with": f"OpenCV {cv2.__version__}",
            "tolerances": TOL_N, "cases": cases, "all_passed": all(c["passed"] for c in cases)}


# ======================================================================
# Connected components
# ======================================================================
def same_components(mine, ref) -> tuple[bool, str]:
    """True when both labelings describe exactly the same components (the label NUMBERS may differ)."""
    (n1, l1, s1, c1), (n2, l2, s2, c2) = mine, ref
    if n1 != n2:
        return False, f"count {n1} vs {n2}"
    pairs = np.unique(np.stack([l1.ravel(), l2.ravel()], axis=1), axis=0)
    present = len(np.unique(l1))                                # labels that really occur (0 is missing without background)
    if len(pairs) != present or len(np.unique(pairs[:, 0])) != present or len(np.unique(pairs[:, 1])) != present:
        return False, "the pixels are grouped differently"
    to_ref = np.empty(n1, int)
    to_ref[pairs[:, 0]] = pairs[:, 1]
    first = 1 if not (l1 == 0).any() else 0                     # OpenCV gives nonsense for a missing background
    if not np.array_equal(s1[first:], s2[to_ref][first:]):
        return False, "stats differ"
    if not np.allclose(c1[first:], c2[to_ref][first:], atol=1e-9):
        return False, "centroids differ"
    return True, ""


def _hand_like_mask(h: int = 240, w: int = 320) -> np.ndarray:
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (160, 160), (70, 55), 0, 0, 360, 255, -1)
    for i, x in enumerate((100, 135, 170, 205)):
        cv2.rectangle(mask, (x, 40 + 8 * abs(i - 1)), (x + 22, 140), 255, -1)
    cv2.circle(mask, (160, 170), 6, 0, -1)
    rng = np.random.default_rng(5)
    mask[(rng.random((h, w)) < 0.01)] = 255
    return mask


def _spiral_mask(size: int = 121) -> np.ndarray:
    """Nested frames with gaps: long thin shapes made of many runs (a hard case for union-find)."""
    mask = np.zeros((size, size), np.uint8)
    for k in range(0, size // 2, 2):
        mask[k, k:size - k] = 255
        mask[k:size - k, size - k - 1] = 255
        mask[size - k - 1, k:size - k] = 255
        if k + 2 < size - k:
            mask[k + 2:size - k, k] = 255
    return mask


def _picture_masks() -> dict[str, np.ndarray]:
    masks = {}
    for name in ("example_1.png", "example_2.jpg"):
        if (EXAMPLES / name).exists():
            gray, _ = example_gray(name, 640)
            masks[f"{name}_ink"] = ink_mask(gray)
    sheet = letter_sheet()
    masks["synthetic_letter_sheet_ink"] = ink_mask(sheet)
    masks["hand_like"] = _hand_like_mask()
    masks["nested_frames"] = _spiral_mask()
    rng = np.random.default_rng(3)
    for density in (0.1, 0.4, 0.6):
        masks[f"random_density_{density}"] = (rng.random((200, 260)) < density).astype(np.uint8) * 255
    return masks


def run_components_check() -> dict:
    cases = []
    for name, mask in _picture_masks().items():
        for connectivity in (4, 8):
            t0 = time.perf_counter()
            mine = comp.connected_components(mask, connectivity)
            t_mine = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            ref = cv2.connectedComponentsWithStats(mask, connectivity=connectivity)
            t_ref = (time.perf_counter() - t0) * 1000
            ok, why = same_components(mine, ref)
            identical_numbers = bool(np.array_equal(mine[1], ref[1]))
            cases.append({"image": name, "image_shape": list(mask.shape), "connectivity": connectivity,
                          "components": int(mine[0]) - 1, "same_components_as_opencv": ok,
                          "label_numbers_identical": identical_numbers, "problem": why,
                          "time_ms_mine": round(t_mine, 1), "time_ms_opencv": round(t_ref, 2),
                          "passed": bool(ok and (identical_numbers or connectivity == 8))})
    return {"module": "scratch/components.py", "task": "T6-B", "compared_with": f"OpenCV {cv2.__version__}",
            "tolerances": TOL_C,
            "note": "for 8-connectivity OpenCV numbers the components in the order of a 2x2 block scan; "
                    "the components themselves (pixels, area, box, centroid) must be identical",
            "cases": cases, "all_passed": all(c["passed"] for c in cases)}


# ======================================================================
def run_all(out_dir: Path | str | None = None) -> dict:
    out_dir = Path(out_dir) if out_dir else ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {"ncc": run_ncc_check(), "components": run_components_check()}
    (out_dir / "ncc_check.json").write_text(json.dumps(results["ncc"], indent=2), encoding="utf-8")
    (out_dir / "components_check.json").write_text(json.dumps(results["components"], indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    out = run_all()
    for name, data in out.items():
        failed = [c.get("name") or f"{c['image']}/conn{c['connectivity']}" for c in data["cases"] if not c["passed"]]
        print(f"[{name}] {'ALL PASSED' if data['all_passed'] else 'FAILED: ' + ', '.join(failed)} "
              f"({len(data['cases'])} cases) -> results/{name}_check.json")
    sys.exit(0 if all(d["all_passed"] for d in out.values()) else 1)
