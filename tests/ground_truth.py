"""Letters of example_1.png (10 x 10), read from the picture and checked with its solution image.

Positions are 0-based (row, col) and (dr, dc), found by brute force over the 8 directions.
"""
EXAMPLE_1_LETTERS = ["ELSBKQGBCN", "NGCHCERNBS", "DHDUUSRBSS", "MBHEBRMNEJ", "CAMERAROEN",
                     "PERDTESIJL", "IRVRTFDSSS", "XUILGLDIRW", "EXICSBTVGP", "LFVRRENROC"]
EXAMPLE_1_WORDS = {   # word: (start row, start col, dr, dc);  ROBOT is not in the grid
    "CAMERA": (4, 0, 0, 1), "PIXEL": (5, 0, 1, 0), "KERNEL": (0, 4, 1, 1), "FILTER": (9, 1, -1, 1),
    "CORNER": (9, 9, 0, -1), "VISION": (8, 7, -1, 0), "MATRIX": (3, 6, 1, -1), "EDGE": (3, 3, -1, -1),
}
EXAMPLE_1_ABSENT = ["ROBOT"]
