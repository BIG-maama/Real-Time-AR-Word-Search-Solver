"""Reading accuracy of Person B's reader on sheets printed in 9 computer fonts.

    pip install pillow
    python -m experiments.font_test

One 10 x 10 sheet is rendered for each font (900 letters in total), using the same
deterministic sheet of random letters for every font. Each cell is 64 x 64 like the
warped cells of a real sheet and is read with ar_wordsearch.reader.read_cells.
The top-1 letter is compared with the rendered truth, with and without the hole check.
Writes results/font_accuracy.csv and results/font_errors.csv.
"""
import csv
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from ar_wordsearch.contracts import CELL_SIZE
from ar_wordsearch.reader import read_cells
from ar_wordsearch.templates import LETTERS

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    sys.exit("Pillow is required for experiments.font_test: pip install pillow")

ROOT = Path(__file__).resolve().parents[1]
ROWS, COLS = 10, 10
FONT_SIZE = 42
SEED = 0

# Common Windows fonts, with replacements from other systems where possible.
FONT_DIRS = [
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
    Path.home() / "AppData/Local/Microsoft/Windows/Fonts",
    Path("/usr/share/fonts/truetype/liberation"),
    Path("/usr/share/fonts/truetype/dejavu"),
    Path("/usr/share/fonts/truetype/crosextra"),
    Path("/System/Library/Fonts/Supplemental"),
    Path("/Library/Fonts"),
]
FONTS = [
    ("Arial", ["arial.ttf", "LiberationSans-Regular.ttf", "DejaVuSans.ttf"]),
    ("Calibri", ["calibri.ttf", "Carlito-Regular.ttf", "DejaVuSans.ttf"]),
    ("Cambria", ["cambria.ttc", "Caladea-Regular.ttf", "DejaVuSerif.ttf"]),
    ("Consolas", ["consola.ttf", "DejaVuSansMono.ttf"]),
    ("Courier New", ["cour.ttf", "LiberationMono-Regular.ttf", "DejaVuSansMono.ttf"]),
    ("Georgia", ["georgia.ttf", "Gelasio-Regular.ttf", "DejaVuSerif.ttf"]),
    ("Segoe UI", ["segoeui.ttf", "DejaVuSans.ttf"]),
    ("Times New Roman", ["times.ttf", "LiberationSerif-Regular.ttf", "DejaVuSerif.ttf"]),
    ("Verdana", ["verdana.ttf", "DejaVuSans.ttf"]),
]


def find_fonts():
    """Return (display name, font file) for the 9 fonts, or exit with what is missing."""
    found, missing = [], []
    for name, filenames in FONTS:
        hit = next((directory / filename for filename in filenames
                    for directory in FONT_DIRS if (directory / filename).is_file()), None)
        if hit is None:
            missing.append(name)
        else:
            found.append((name, hit))
    if missing:
        sys.exit(f"missing fonts: {', '.join(missing)} (looked in {', '.join(map(str, FONT_DIRS))})")
    return found


def make_sheet():
    """Same 10 x 10 random letter sheet for every font."""
    rng = random.Random(SEED)
    return [[rng.choice(LETTERS) for _ in range(COLS)] for _ in range(ROWS)]


def render_cell(letter, font):
    """White 64 x 64 cell with one centred black printed letter."""
    image = Image.new("L", (CELL_SIZE, CELL_SIZE), 255)
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = draw.textbbox((0, 0), letter, font=font)
    x = (CELL_SIZE - (right - left)) // 2 - left
    y = (CELL_SIZE - (bottom - top)) // 2 - top
    draw.text((x, y), letter, font=font, fill=0)
    return np.asarray(image, dtype=np.uint8)


def main():
    fonts = find_fonts()
    sheet = make_sheet()
    truth = [letter for row in sheet for letter in row]
    rows_out, errors, mistakes = [], [], Counter()
    per_font = []
    for name, path in fonts:
        font = ImageFont.truetype(str(path), FONT_SIZE)
        images = [render_cell(letter, font) for letter in truth]
        with_holes = read_cells(images, use_holes=True)
        without_holes = read_cells(images, use_holes=False)
        hits = sum(reading.letter == letter for reading, letter in zip(with_holes, truth))
        hits_no_holes = sum(reading.letter == letter
                            for reading, letter in zip(without_holes, truth))
        per_font.append((name, hits, hits_no_holes))
        rows_out.append([name, path.name, len(truth), hits, f"{hits / len(truth):.3f}",
                         hits_no_holes, f"{hits_no_holes / len(truth):.3f}"])
        for index, (reading, letter) in enumerate(zip(with_holes, truth)):
            if reading.letter != letter:
                r, c = divmod(index, COLS)
                mistakes[(letter, reading.letter)] += 1
                candidates = " ".join(f"{cand}:{score:.3f}" for cand, score in reading.candidates)
                errors.append([name, r, c, letter, reading.letter,
                               f"{reading.confidence:.3f}", candidates])
        print(f"  {name:<16} {hits:>3}/{len(truth)} with holes "
              f"({100 * hits / len(truth):5.1f}%), "
              f"{hits_no_holes:>3}/{len(truth)} without ({100 * hits_no_holes / len(truth):5.1f}%)")

    total = sum(len(truth) for _ in fonts)
    total_hits = sum(hits for _, hits, _ in per_font)
    total_no_holes = sum(hits for _, _, hits in per_font)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with open(out / "font_accuracy.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["font", "file", "letters", "correct_with_holes", "accuracy",
                         "correct_without_holes", "accuracy_without_holes"])
        writer.writerows(rows_out)
    with open(out / "font_errors.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["font", "row", "col", "true", "read", "confidence", "candidates"])
        writer.writerows(errors)

    print(f"average: {total_hits}/{total} = {100 * total_hits / total:.1f}% with holes; "
          f"{total_no_holes}/{total} = {100 * total_no_holes / total:.1f}% without holes")
    print("most confused (true -> read):", mistakes.most_common(10) or "none")
    print(f"saved {out / 'font_accuracy.csv'} and {out / 'font_errors.csv'}")


if __name__ == "__main__":
    main()
