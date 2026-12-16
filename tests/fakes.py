import cv2
import numpy as np

from ar_wordsearch.contracts import CELL_SIZE, FramePacket, GridResult, WordMatch

LETTERS = [
    "CATXQBNM",
    "PLOKIJUH",
    "QAZWSXED",
    "RFVTGBYH",
    "MNBVCXZL",
    "KJHGFDSA",
    "POIUYTRE",
    "WQASDFGH",
]
CORNERS = np.float32([[384, 104], [896, 104], [896, 616], [384, 616]])


def fake_packet() -> FramePacket:
    frame = np.full((720, 1280, 3), 255, np.uint8)
    cv2.rectangle(frame, (384, 104), (896, 616), (0, 0, 0), 4)
    for r, row in enumerate(LETTERS):
        for c, letter in enumerate(row):
            origin = (384 + c * CELL_SIZE + 16, 104 + r * CELL_SIZE + 48)
            cv2.putText(frame, letter, origin, cv2.FONT_HERSHEY_SIMPLEX,
                        1.3, (0, 0, 0), 3, cv2.LINE_AA)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return FramePacket(frame, gray, 0, 0.0, False)


def fake_grid() -> GridResult:
    rows, cols = len(LETTERS), len(LETTERS[0])
    width, height = cols * CELL_SIZE, rows * CELL_SIZE
    target = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    H = cv2.getPerspectiveTransform(CORNERS, target)
    warped = cv2.warpPerspective(fake_packet().gray, H, (width, height))
    return GridResult(CORNERS.copy(), H, np.linalg.inv(H), rows, cols, warped)


def fake_matches() -> list[WordMatch]:
    return [
        WordMatch("CAT", True, False, [(0, 0), (0, 1), (0, 2)], (0, 1)),
        WordMatch("ZEBRA", False, False, [], None),
    ]


# ---- additions agreed by the team ------------------------------------
def _packet_from_frame(frame: np.ndarray) -> FramePacket:
    return FramePacket(frame, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 0, 0.0, False)


def fake_packet_with_paper() -> FramePacket:
    """The 8x8 grid on a sheet with a title and a word list, lying on a darker table."""
    frame = np.full((720, 1280, 3), (120, 140, 160), np.uint8)               # table
    cv2.rectangle(frame, (280, 4), (1000, 716), (250, 250, 250), -1)          # paper edge (bigger than the grid)
    sheet = fake_packet().frame
    frame[104:616 + 6, 384 - 4:896 + 6] = sheet[104:616 + 6, 384 - 4:896 + 6]
    cv2.putText(frame, "WORD SEARCH", (440, 70), cv2.FONT_HERSHEY_DUPLEX, 1.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, "FIND THESE WORDS", (390, 665), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2, cv2.LINE_AA)
    return _packet_from_frame(frame)


def fake_no_grid_packet() -> FramePacket:
    """A page of text: must be rejected ("no grid")."""
    frame = np.full((720, 1280, 3), 245, np.uint8)
    words = "the quick brown fox jumps over the lazy dog while computer vision reads text".split()
    for line in range(15):
        text = " ".join(words[(line + i) % len(words)] for i in range(8))
        cv2.putText(frame, text, (60, 60 + 42 * line), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)
    return _packet_from_frame(frame)


def fake_rotated(k: int) -> FramePacket:
    """fake_packet() turned by k * 90 degrees (k = 1, 2, 3)."""
    code = {1: cv2.ROTATE_90_CLOCKWISE, 2: cv2.ROTATE_180, 3: cv2.ROTATE_90_COUNTERCLOCKWISE}[k % 4]
    return _packet_from_frame(cv2.rotate(fake_packet().frame, code))
