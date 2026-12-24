"""Benchmark the letter reader on YOUR machine, then compare result files from several machines.

Step 1 - each person runs this on her own computer, from the project root (the folder that holds
words.txt and data/), with her own version of ar_wordsearch/ in place:

    python experiments/bench_reader.py run --name qamar
    python experiments/bench_reader.py run --name friend

It saves results/bench_<name>.json (speed, letters read, machine info, a small calibration test).
Useful options:   --images data/examples data/snapshots   --runs 7   --package-dir <folder>
(--package-dir lets you also measure another copy of the package, e.g. the original one:
 python experiments/bench_reader.py run --name baseline --package-dir versions/baseline)

Step 2 - send the .json files to each other (they are small), put them in one folder and run:

    python experiments/bench_reader.py compare results/bench_qamar.json results/bench_friend.json

Computers have different speeds, so the comparison shows three things:
  * the raw time (only comparable between runs made on the SAME computer),
  * "cost" = raw time / calibration time of that computer (a fair number across computers, approximate),
  * the letters on the images both files share (by file content, not by name): they must agree.
If one person can run both versions on her own computer, that is the most reliable comparison:
use `run` once per version there (different --name) and compare those files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import socket
import statistics
import sys
import time
from pathlib import Path

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def collect_images(paths: list[str]) -> list[Path]:
    found: list[Path] = []
    for p in map(Path, paths):
        if p.is_file() and p.suffix.lower() in IMAGE_EXT:
            found.append(p)
        elif p.is_dir():
            found += [f for f in sorted(p.rglob("*"))
                      if f.suffix.lower() in IMAGE_EXT and "solution" not in f.name and "overlay" not in f.name]
    return found


def file_hash(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()[:12]


def ground_truth(image: Path):
    meta = image.with_suffix(".json")
    if not meta.exists():
        return None
    try:
        truth = json.loads(meta.read_text(encoding="utf-8")).get("ground_truth")
    except (OSError, ValueError):
        return None
    return [str(row).replace(" ", "").upper() for row in truth] if truth else None


def accuracy(letters, truth):
    if truth is None or len(truth) != len(letters) or any(len(a) != len(b) for a, b in zip(letters, truth)):
        return None
    total = sum(len(r) for r in truth)
    return 100.0 * sum(a == b for ra, rb in zip(letters, truth) for a, b in zip(ra, rb)) / total


def calibration_ms() -> float:
    """Fixed workload (matrix product + image filter): how fast this computer is for this kind of work."""
    import cv2
    import numpy as np
    rng = np.random.default_rng(0)
    a = rng.standard_normal((600, 1024), dtype=np.float32)
    b = rng.standard_normal((1024, 300), dtype=np.float32)
    img = rng.integers(0, 255, (720, 1280), dtype=np.uint8)
    times = []
    for _ in range(7):
        t0 = time.perf_counter()
        for _ in range(5):
            (a @ b).max(axis=0)
            cv2.GaussianBlur(img, (7, 7), 0)
            cv2.connectedComponentsWithStats((img > 128).astype(np.uint8))
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times[1:])


def cpu_name() -> str:
    try:
        if platform.system() == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if platform.system() == "Windows":
            import subprocess
            out = subprocess.run(["wmic", "cpu", "get", "name"], capture_output=True, text=True).stdout.split("\n")
            names = [x.strip() for x in out if x.strip() and x.strip().lower() != "name"]
            if names:
                return names[0]
    except Exception:
        pass
    return platform.processor() or platform.machine()


# ----------------------------------------------------------------------
# step 1: run
# ----------------------------------------------------------------------
def cmd_run(args) -> int:
    package_dir = str(Path(args.package_dir).resolve())
    sys.path[:] = [p for p in sys.path if p not in ("", ".")]
    sys.path.insert(0, package_dir)
    import cv2
    import numpy as np
    from ar_wordsearch import reader
    from ar_wordsearch.detect import GridDetector
    from ar_wordsearch.preprocess import Preprocessor
    from ar_wordsearch.words_io import read_words_file
    from experiments.accuracy import letter_accuracy
    images = collect_images(args.images)
    if not images:
        raise SystemExit("no images found: use --images")
    words = read_words_file(args.words)
    print(f"package : {Path(reader.__file__).resolve()}")
    print(f"images  : {len(images)}   runs: {args.runs}")
    calib = calibration_ms()
    print(f"calibration: {calib:.1f} ms (speed of this computer on a fixed test)\n")

    results = []
    for path in images:
        img = cv2.imread(str(path))
        if img is None:
            continue
        if img.shape[1] > 1280:
            img = cv2.resize(img, (1280, round(img.shape[0] * 1280 / img.shape[1])), interpolation=cv2.INTER_AREA)
        grid = GridDetector().detect(Preprocessor("background", blur_ratio=0.3)(img, 0, 0.0), None)
        if grid is None:
            print(f"  {path.name:<34} no grid found - skipped")
            continue
        reader.read_grid(grid, 0)                                   # warm-up (templates are built once)
        times = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            read = reader.read_grid(grid, 0)
            times.append((time.perf_counter() - t0) * 1000)
        rot_ms = None
        if not args.skip_rotation:
            t0 = time.perf_counter()
            reader.detect_rotation(grid, words)
            rot_ms = (time.perf_counter() - t0) * 1000
        letters = ["".join(c.letter for c in row) for row in read.cells]
        truth = ground_truth(path)
        acc = None if truth is None else 100.0 * letter_accuracy(grid, truth, reader.read_grid)
        results.append({"image": path.name, "hash": file_hash(path), "grid": [grid.rows, grid.cols],
                        "median_ms": statistics.median(times), "min_ms": min(times), "rotation_ms": rot_ms,
                        "letters": letters, "accuracy": acc,
                        "mean_confidence": float(np.mean([c.confidence for row in read.cells for c in row]))})
        acc_text = "" if acc is None else f"  accuracy {acc:.1f}%"
        rot_text = "" if rot_ms is None else f"  rotation {rot_ms:7.0f} ms"
        print(f"  {path.name:<34} {grid.rows}x{grid.cols}  read {statistics.median(times):7.1f} ms{rot_text}{acc_text}")
    if not results:
        raise SystemExit("no image gave a grid")

    payload = {"name": args.name, "host": socket.gethostname(), "cpu": cpu_name(), "os": platform.platform(),
               "python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__,
               "package": str(Path(reader.__file__).resolve()), "calibration_ms": calib, "runs": args.runs,
               "results": results}
    out = Path(args.out or f"results/bench_{args.name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"\nmedian read time: {statistics.median(r['median_ms'] for r in results):.1f} ms over {len(results)} image(s)")
    print(f"saved {out}   <- send this file to the other person")
    return 0


# ----------------------------------------------------------------------
# step 2: compare
# ----------------------------------------------------------------------
def cmd_compare(args) -> int:
    files = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.files]
    names = [f["name"] for f in files]
    if len(set(names)) != len(names):
        raise SystemExit(f"the files must have different names (--name): {names}")
    by_hash = [{r["hash"]: r for r in f["results"]} for f in files]
    common = set(by_hash[0]).intersection(*by_hash[1:])
    if not common:
        raise SystemExit("no image is shared by all files: run on the same images (data/examples is in the repository)")
    ref = files[0]
    print(f"{len(common)} image(s) shared by all files; reference = {ref['name']}\n")

    print(f"{'name':<12}{'computer':<22}{'read ms':>9}{'rotation ms':>13}{'calib ms':>10}{'cost':>8}{'cost vs ref':>13}{'letters != ref':>16}{'accuracy %':>12}")
    ref_cost = None
    rows = []
    for f, table in zip(files, by_hash):
        shared = [table[h] for h in sorted(common)]
        read_ms = statistics.median(r["median_ms"] for r in shared)
        rots = [r["rotation_ms"] for r in shared if r.get("rotation_ms") is not None]
        rot_ms = statistics.median(rots) if rots else float("nan")
        cost = read_ms / f["calibration_ms"] * 100.0
        ref_cost = ref_cost or cost
        diff = 0
        if f is not ref:
            for h in common:
                a, b = by_hash[0][h]["letters"], table[h]["letters"]
                if len(a) == len(b) and all(len(x) == len(y) for x, y in zip(a, b)):
                    diff += sum(p != q for ra, rb in zip(a, b) for p, q in zip(ra, rb))
                else:
                    diff += sum(len(r) for r in a)           # another grid size: everything differs
        accs = [r["accuracy"] for r in shared if r.get("accuracy") is not None]
        acc_text = f"{statistics.mean(accs):.1f}" if accs else "-"
        host = (f["host"][:20])
        print(f"{f['name']:<12}{host:<22}{read_ms:>9.1f}{rot_ms:>13.1f}{f['calibration_ms']:>10.1f}{cost:>8.1f}{ref_cost / cost:>12.1f}x{diff:>16}{acc_text:>12}")
        rows.append((f, cost, diff, accs))

    same_host = {}
    for f in files:
        same_host.setdefault(f["host"], []).append(f["name"])
    if any(len(v) > 1 for v in same_host.values()):
        print("\nSame computer detected for:", "; ".join(", ".join(v) for v in same_host.values() if len(v) > 1),
              "- the raw 'read ms' of those is directly comparable.")
    else:
        print("\nThe files come from different computers: compare the 'cost' column, not 'read ms'.")
    print("'cost' = read time / calibration time x 100 (lower = faster, independent of the computer; approximate).")

    ok = [(f, cost) for f, cost, diff, accs in rows if diff == 0 or f is ref]
    if len(ok) > 1:
        best = min(ok, key=lambda x: x[1])[0]
        print(f"\nFastest version with the same letters as the reference: {best['name']}")
    else:
        print("\nOnly the reference has the reference letters: check the 'letters != ref' / accuracy columns before choosing.")
    print("Choose the fastest only if the letters agree (or the accuracy is not lower).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="measure the version in this project on this computer")
    run.add_argument("--name", required=True, help="short name of this version/person, e.g. qamar")
    run.add_argument("--images", nargs="+", default=["data/examples", "data/snapshots"])
    run.add_argument("--runs", type=int, default=5, help="timed repetitions per image (the median is used)")
    run.add_argument("--words", default="words.txt")
    run.add_argument("--package-dir", default=".", help="folder that contains ar_wordsearch/ (default: current folder)")
    run.add_argument("--skip-rotation", action="store_true", help="do not time detect_rotation (faster)")
    run.add_argument("--out", default=None)
    cmp_ = sub.add_parser("compare", help="compare result files (first = reference)")
    cmp_.add_argument("files", nargs="+")
    args = ap.parse_args()
    if args.cmd == "compare" and len(args.files) < 2:
        raise SystemExit("give at least two .json files")
    return cmd_run(args) if args.cmd == "run" else cmd_compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
