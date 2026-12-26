"""Reading accuracy and Confusion Matrix of person B's letter reader.

    python -m experiments.confusion

For every sheet photo with a known ground truth (data/examples/ and data/snapshots/):
detect the grid (A), read every cell (B), compare with the printed letters, with and
without the hole-count check. Writes results/confusion.csv (rows = true letter, columns =
read letter), results/confusion.png (the same matrix as a picture), results/confusion_errors.csv
(every wrong letter: image, row, column, true, read) and results/reading_accuracy.csv, and prints
the most confused pairs.
Do not measure on a sheet whose letters were cut into data/templates/ (that is cheating).
"""
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.detect import GridDetector
from ar_wordsearch.preprocess import Preprocessor
from ar_wordsearch.reader import detect_rotation, read_grid
from ar_wordsearch.search import load_words
from ar_wordsearch.templates import LETTERS

ROOT = Path(__file__).resolve().parents[1]
SHEETS = {  # letters as printed (not rotated); a snapshot .json with ground_truth overrides these
    "example_1": ["ELSBKQGBCN", "NGCHCERNBS", "DHDUUSRBSS", "MBHEBRMNEJ", "CAMERAROEN",
                  "PERDTESIJL", "IRVRTFDSSS", "XUILGLDIRW", "EXICSBTVGP", "LFVRRENROC"],
    "example_2": ["MQLEXVGIOCAH", "TOADICWPNOAQ", "UXNSCLYBGRZB", "SLIVFATGXNLS",
                  "YOLSJVMKSECP", "NFWPSEZEORVU", "FFZFRKGVRXQL", "GLEXIPSDIADE",
                  "CDNBSISREISN", "KDLJRJTYORGR", "IEDTZADWZPHE", "KREXMFILTERK"],
}


def find_truth(image: Path):
    meta = image.with_suffix(".json")
    if meta.exists():
        truth = json.loads(meta.read_text(encoding="utf-8")).get("ground_truth")
        if truth:
            return truth
    for name, rows in SHEETS.items():
        if name in image.name:
            return rows
    return None


def compare(reading, truth):
    """The grid may be turned against the print: try the 4 turns of the truth, keep the best."""
    read = np.array([[c.letter for c in row] for row in reading.cells])
    best = None
    for k in range(4):
        t = np.rot90(np.array([list(r) for r in truth]), k)
        if t.shape == read.shape:
            hits = int((t == read).sum())
            if best is None or hits > best[0]:
                best = (hits, t, read)
    return best


def save_matrix_image(matrix, path, cell=34, margin=70):
    """Confusion matrix as a picture: rows = true letter, columns = read letter.

    Colour = share of the true letter that was read as this column (dark blue = all of it, so the
    diagonal is dark and every off-diagonal coloured cell is a mistake). The number inside a cell is
    the count. Drawn with OpenCV only.
    """
    n = len(LETTERS)
    size = margin + n * cell
    img = np.full((size + 30, size + 10, 3), 255, np.uint8)
    totals = matrix.sum(axis=1, keepdims=True)
    share = np.divide(matrix, totals, out=np.zeros(matrix.shape, float), where=totals > 0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i in range(n):
        for j in range(n):
            x, y = margin + j * cell, margin + i * cell
            if matrix[i, j] > 0:
                value = int(255 * (1 - share[i, j]))              # 255 = white, 0 = full colour
                color = (255, value, value) if i == j else (value, value, 255)   # blue diagonal, red errors
                cv2.rectangle(img, (x, y), (x + cell, y + cell), color, -1)
                text = str(matrix[i, j])
                (tw, th), _ = cv2.getTextSize(text, font, 0.4, 1)
                ink = (255, 255, 255) if share[i, j] > 0.6 else (0, 0, 0)
                cv2.putText(img, text, (x + (cell - tw) // 2, y + (cell + th) // 2), font, 0.4, ink, 1, cv2.LINE_AA)
            cv2.rectangle(img, (x, y), (x + cell, y + cell), (210, 210, 210), 1)
    for i, letter in enumerate(LETTERS):
        c = margin + i * cell + cell // 2
        cv2.putText(img, letter, (c - 6, margin - 12), font, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, letter, (margin - 24, c + 6), font, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "read letter", (margin, 18), font, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "true", (4, 40), font, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "red = mistakes, blue = correct; cell number = count", (margin, size + 20),
                font, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


def main():
    words = load_words(str(ROOT / "words.txt"))
    images = sorted(p for folder in ("data/examples", "data/snapshots")
                    for p in (ROOT / folder).glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")
                    and "_overlay" not in p.name and "solution" not in p.name)
    matrix, rows_out, mistakes, errors = np.zeros((26, 26), int), [], Counter(), []
    for path in images:
        truth = find_truth(path)
        frame = cv2.imread(str(path))
        if truth is None or frame is None:
            continue
        if frame.shape[1] > 1280:
            frame = cv2.resize(frame, None, fx=1280 / frame.shape[1], fy=1280 / frame.shape[1],
                               interpolation=cv2.INTER_AREA)
        grid = GridDetector().detect(Preprocessor()(frame))
        if grid is None:
            print(f"  no grid: {path.name}")
            continue
        rotation = detect_rotation(grid, words)
        scores = {}
        for holes in (True, False):
            result = compare(read_grid(grid, rotation, use_holes=holes), truth)
            if result is None:
                print(f"  size mismatch (grid {grid.rows}x{grid.cols}): {path.name}")
                break
            scores[holes] = result
        else:
            hits, t, read = scores[True]
            for (r, c), true_letter in np.ndenumerate(t):
                read_letter = read[r, c]
                if read_letter in LETTERS:
                    matrix[LETTERS.index(true_letter), LETTERS.index(read_letter)] += 1
                if true_letter != read_letter:
                    mistakes[(str(true_letter), str(read_letter))] += 1
                    errors.append([path.name, r, c, str(true_letter), str(read_letter)])
            total = t.size
            rows_out.append([path.name, f"{grid.rows}x{grid.cols}", rotation, total,
                             hits, scores[False][0], f"{hits / total:.3f}"])
            print(f"  {path.name}: {hits}/{total} with hole check, {scores[False][0]}/{total} without")
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with open(out / "reading_accuracy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "grid", "rotation", "cells", "correct_with_holes", "correct_without_holes", "accuracy"])
        w.writerows(rows_out)
    with open(out / "confusion.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true\\read"] + list(LETTERS))
        for i, letter in enumerate(LETTERS):
            w.writerow([letter] + matrix[i].tolist())
    with open(out / "confusion_errors.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "row", "col", "true", "read"])
        w.writerows(errors)
    save_matrix_image(matrix, out / "confusion.png")
    print("most confused (true -> read):", mistakes.most_common(5) or "none")
    print(f"saved {out / 'reading_accuracy.csv'}, {out / 'confusion.csv'}, "
          f"{out / 'confusion_errors.csv'} and {out / 'confusion.png'}")


if __name__ == "__main__":
    main()
