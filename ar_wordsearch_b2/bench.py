"""B2: search time on a 16x16 grid with 10 words.  python -m ar_wordsearch_b2.bench"""
import csv
import random
import statistics
import string
import time
from pathlib import Path

from ar_wordsearch.contracts import CellReading, ReadResult
from ar_wordsearch_b2.freepath import search_paths

WORDS = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION", "MATRIX", "EDGE", "ROBOT", "HOMOGRAPHY"]
OUT = Path(__file__).resolve().parent / "bench.csv"


def reading(rng, alphabet, ambiguous):
    def cell():
        a, b, c = rng.sample(alphabet, 3)
        second = 0.85 if ambiguous else 0.5
        return CellReading([(a, 0.9), (b, second), (c, 0.4)])
    return ReadResult([[cell() for _ in range(16)] for _ in range(16)], 0)


def main():
    rng = random.Random(0)
    cases = [("random letters", string.ascii_uppercase, False),
             ("every cell ambiguous", string.ascii_uppercase, True),
             ("hard: letters of the words only", "".join(sorted(set("".join(WORDS)))), True)]
    rows = []
    for name, alphabet, ambiguous in cases:
        times = []
        for _ in range(30):
            r = reading(rng, alphabet, ambiguous)
            start = time.perf_counter()
            search_paths(r, WORDS)
            times.append((time.perf_counter() - start) * 1000)
        rows.append([name, f"{statistics.median(times):.1f}", f"{max(times):.1f}"])
    with OUT.open("w", newline="") as f:
        csv.writer(f).writerows([["case", "median_ms", "max_ms"], *rows])
    for row in rows:
        print(*row, sep=" | ")


if __name__ == "__main__":
    main()
