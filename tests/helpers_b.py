from pathlib import Path

import cv2
import numpy as np
from ar_wordsearch.contracts import CellReading, GridResult, ReadResult

ROOT = Path(__file__).resolve().parents[1]
WORDS_FILE = str(ROOT / "words.txt")
EXAMPLE_1 = str(ROOT / "data" / "examples" / "example_1.png")

TRUTH = ["ELSBKQGBCN", "NGCHCERNBS", "DHDUUSRBSS", "MBHEBRMNEJ", "CAMERAROEN",
         "PERDTESIJL", "IRVRTFDSSS", "XUILGLDIRW", "EXICSBTVGP", "LFVRRENROC"]

def reading_from(rows):
    return ReadResult([[CellReading([(ch, 0.9), ("?", 0.1), ("?", 0.0)]) for ch in row] for row in rows], 0)

def fake_grid_example1():
    """Manual crop of the grid in data/example_1.png (10 x 10)."""
    gray = cv2.imread(EXAMPLE_1, cv2.IMREAD_GRAYSCALE)
    warped = cv2.resize(gray[250:1290, 100:1140], (640, 640), interpolation=cv2.INTER_AREA)
    identity = np.eye(3)
    corners = np.float32([(100, 250), (1140, 250), (1140, 1290), (100, 1290)])
    return GridResult(corners, identity, identity, 10, 10, warped)
