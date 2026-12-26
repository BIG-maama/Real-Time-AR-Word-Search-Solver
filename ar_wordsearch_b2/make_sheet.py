"""Make a test sheet for B2 whose words turn (every next letter is one of the 8 neighbours).

    python -m ar_wordsearch_b2.make_sheet      # writes ar_wordsearch_b2/sheet.png and words.txt
"""
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
WORDS = ["CAMERA", "PIXEL", "KERNEL", "CONTOUR", "FILTER", "VISION", "MATRIX"]
ABSENT = "ROBOT"                      # in the list, not on the sheet
SIZE, CELL, MARGIN = 12, 70, 110


def place(grid, word, rng):
    """Put the word on a random bent path of free cells (at least two changes of direction)."""
    for _ in range(2000):
        path = [(int(rng.integers(SIZE)), int(rng.integers(SIZE)))]
        if grid[path[0]] != "":
            continue
        while len(path) < len(word):
            r, c = path[-1]
            near = [(r + a, c + b) for a in (-1, 0, 1) for b in (-1, 0, 1)
                    if (a or b) and 0 <= r + a < SIZE and 0 <= c + b < SIZE
                    and grid[r + a, c + b] == "" and (r + a, c + b) not in path]
            if not near:
                break
            path.append(near[int(rng.integers(len(near)))])
        steps = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])]
        if len(path) == len(word) and sum(x != y for x, y in zip(steps, steps[1:])) >= 2:
            for cell, ch in zip(path, word):
                grid[cell] = ch
            return
    raise RuntimeError(f"no free path for {word}")


def main():
    rng = np.random.default_rng(7)
    grid = np.full((SIZE, SIZE), "", dtype="<U1")
    for word in WORDS:
        place(grid, word, rng)
    free = [ch for ch in "ABCDEFGHIKLMNOPQRSTUVWXYZ" if ch not in ABSENT]   # ROBOT cannot appear by chance
    for r in range(SIZE):
        for c in range(SIZE):
            if grid[r, c] == "":
                grid[r, c] = free[int(rng.integers(len(free)))]
    side = SIZE * CELL + 2 * MARGIN
    img = np.full((side, side, 3), 255, np.uint8)
    cv2.putText(img, "WORD SEARCH", (MARGIN, 70), cv2.FONT_HERSHEY_DUPLEX, 1.4, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.rectangle(img, (MARGIN - 8, MARGIN - 8), (side - MARGIN + 8, side - MARGIN + 8), (0, 0, 0), 6)
    for r in range(SIZE):
        for c in range(SIZE):
            (w, h), _ = cv2.getTextSize(grid[r, c], cv2.FONT_HERSHEY_DUPLEX, 1.3, 2)
            org = (MARGIN + c * CELL + (CELL - w) // 2, MARGIN + r * CELL + (CELL + h) // 2)
            cv2.putText(img, str(grid[r, c]), org, cv2.FONT_HERSHEY_DUPLEX, 1.3, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(str(HERE / "sheet.png"), img)
    (HERE / "words.txt").write_text("\n".join(WORDS + [ABSENT]) + "\n", encoding="utf-8")
    print(f"saved {HERE / 'sheet.png'} and words.txt ({len(WORDS)} bent words + 1 absent)")


if __name__ == "__main__":
    main()
