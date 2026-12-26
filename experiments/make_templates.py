"""Cut real letters from a printed sheet and store them as extra templates.

    python -m experiments.make_templates data/snapshots/photo_x.png sheet_letters.txt

sheet_letters.txt = the letters of the sheet as printed, one row per line. Saves one image per
distinct letter into data/templates/ (read automatically by templates.py). Cut letters from
sheets with different fonts, and never measure the reading accuracy on the sheet you cut from.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.detect import GridDetector
from ar_wordsearch.preprocess import Preprocessor
from ar_wordsearch.reader import detect_rotation, extract_letter
from ar_wordsearch.search import load_words
from experiments.confusion import ROOT, compare
from ar_wordsearch.reader import read_grid


def main(image_path, letters_path):
    rows = [l.strip().upper() for l in Path(letters_path).read_text().splitlines() if l.strip()]
    frame = cv2.imread(image_path)
    grid = GridDetector().detect(Preprocessor()(frame))
    if grid is None:
        sys.exit("no grid found in the image")
    words = load_words(str(ROOT / "words.txt"))
    rotation = detect_rotation(grid, words)
    best = compare(read_grid(grid, rotation), rows)
    if best is None:
        sys.exit(f"the letters file does not fit a {grid.rows}x{grid.cols} grid")
    truth = best[1]
    out, tag, saved = ROOT / "data" / "templates", Path(image_path).stem, set()
    out.mkdir(parents=True, exist_ok=True)
    for r in range(grid.rows):
        for c in range(grid.cols):
            letter = str(truth[r, c])
            glyph = extract_letter(np.ascontiguousarray(np.rot90(grid.cell_image(r, c), rotation // 90)))
            if glyph is not None and letter not in saved:
                cv2.imwrite(str(out / f"{letter}_{tag}.png"), 255 - glyph)
                saved.add(letter)
    print(f"saved {len(saved)} letters into {out}; missing: {sorted(set('ABCDEFGHIJKLMNOPQRSTUVWXYZ') - saved)}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
