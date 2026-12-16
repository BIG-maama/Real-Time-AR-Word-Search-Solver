"""Fill the `ground_truth` field of the snapshot .json files for the printed sheet of example_1.

    python fill_ground_truth.py                  (all files in data/snapshots)
    python fill_ground_truth.py path/to/folder

`ground_truth` = the 10 rows of letters AS PRINTED on the paper (not rotated), whatever the
rotation of the paper in the photo. Person B's accuracy measurement must turn the read grid
by the detected rotation before comparing. Only files whose detected grid is 10x10 (or not
detected) are filled; a different sheet needs its own letters.
"""
import json
import sys
from pathlib import Path

from tests.ground_truth import EXAMPLE_1_LETTERS

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "data" / "snapshots"
filled = skipped = 0
for path in sorted(folder.glob("*.json")):
    meta = json.loads(path.read_text(encoding="utf-8"))
    size = (meta.get("grid_rows"), meta.get("grid_cols"))
    if meta.get("ground_truth") is not None or size not in ((None, None), (10, 10)):
        skipped += 1
        continue
    meta["ground_truth"] = EXAMPLE_1_LETTERS
    meta["ground_truth_note"] = "letters of example_1 as printed (unrotated)"
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    filled += 1
print(f"{filled} files filled, {skipped} skipped, folder: {folder}")
