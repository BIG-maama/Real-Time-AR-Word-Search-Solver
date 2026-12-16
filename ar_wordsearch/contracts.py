from dataclasses import dataclass, field
from enum import Enum

import cv2
import numpy as np

CELL_SIZE = 64
WORD_COLORS = [
    (0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 165, 255), (255, 0, 255),
    (255, 255, 0), (0, 255, 255), (128, 0, 128), (0, 128, 128), (203, 192, 255),
]

Cell = tuple[int, int]        # (row, col) in the warped grid
Covered = set[Cell]           # cells hidden by a hand or pen


def word_color(index: int) -> tuple[int, int, int]:
    """Colour of word number `index` in words.txt (same order everywhere)."""
    return WORD_COLORS[index % len(WORD_COLORS)]


class State(Enum):
    SEARCH = "SEARCH"
    LOCK = "LOCK"
    READ = "READ"
    TRACK = "TRACK"
    LOST = "LOST"


@dataclass
class FramePacket:
    frame: np.ndarray
    gray: np.ndarray
    index: int
    timestamp: float
    is_blurry: bool


@dataclass
class GridResult:
    corners: np.ndarray    # float32 (4, 2), full-frame coords: TL, TR, BR, BL
    H: np.ndarray          # frame -> warped
    H_inv: np.ndarray      # warped -> frame
    rows: int
    cols: int
    warped: np.ndarray     # gray, (rows * CELL_SIZE, cols * CELL_SIZE)

    def cell_image(self, r: int, c: int) -> np.ndarray:
        return self.warped[r * CELL_SIZE:(r + 1) * CELL_SIZE,
                           c * CELL_SIZE:(c + 1) * CELL_SIZE]

    def cell_center_in_frame(self, r: int, c: int) -> tuple[float, float]:
        point = np.float32([[[(c + 0.5) * CELL_SIZE, (r + 0.5) * CELL_SIZE]]])
        x, y = cv2.perspectiveTransform(point, self.H_inv)[0, 0]
        return float(x), float(y)

    def neighbors(self, r: int, c: int) -> list[Cell]:
        return [(r + dr, c + dc)
                for dr in (-1, 0, 1)
                for dc in (-1, 0, 1)
                if (dr or dc)
                and 0 <= r + dr < self.rows
                and 0 <= c + dc < self.cols]


@dataclass
class CellReading:
    candidates: list[tuple[str, float]]   # best 3, highest score first

    @property
    def letter(self) -> str:
        return self.candidates[0][0]

    @property
    def confidence(self) -> float:
        return self.candidates[0][1]


@dataclass
class ReadResult:
    cells: list[list[CellReading]]   # [row][col] of the warped grid
    rotation: int                    # 0, 90, 180, 270


@dataclass
class WordMatch:
    word: str
    found: bool
    doubtful: bool
    cells: list[Cell]                     # first match; empty if not found
    direction: tuple[int, int] | None     # (dr, dc)
    alternatives: list[list[Cell]] = field(default_factory=list)  # other positions
