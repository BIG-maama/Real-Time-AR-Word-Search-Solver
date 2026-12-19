"""T4 experiments (person C): what are the limits of the system?

    python -m experiments.limits                 # everything (about 2-3 minutes)
    python -m experiments.limits --quick         # fewer sizes / seeds (about 40 s)
    python -m experiments.limits --only cell     # cell | tilt | track | speed

Four measurements on SYNTHETIC video (tests/synth_motion.py), because there the
true corners and letters are known exactly:

  cell    smallest cell size (pixels in the camera picture) that is still read correctly
  tilt    largest tilt angle of the sheet that is still read correctly
  track   one video: still -> movement -> hand over the grid -> still. Corner error of
          the tracker, share of frames that needed a full detection, FPS, hand detection
  speed   fastest movement (pixels per frame) that the tracker still follows

"Read correctly" means: the grid is found with the right size AND the letter matrix is right.
If person B's reader exists it is used (letter accuracy >= 98 %); until then the proxy of
experiments/common.py is used (every cell holds exactly one letter-like blob).

Results: results/limits_*.csv and results/limits_summary.json (for the report).
Live-camera numbers still have to be measured on paper; these are the numbers of the simulation.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np

from experiments.common import ROOT, readability                          # also puts ROOT on sys.path
from ar_wordsearch.contracts import State                                   # noqa: E402
from ar_wordsearch.detect import GridDetector                               # noqa: E402
from ar_wordsearch.occlusion import cells_under_polygon                     # noqa: E402
from ar_wordsearch.overlay import projection_error                          # noqa: E402
from ar_wordsearch.preprocess import Preprocessor                           # noqa: E402
from ar_wordsearch.state import Backend, StateMachine                       # noqa: E402
from ar_wordsearch.tracking import corner_errors, mean_cell_pixels, project  # noqa: E402
from tests.synth_motion import MovingSheet, best_cyclic_error, hand_polygon, smooth_path  # noqa: E402

RESULTS = ROOT / "results"
WORDS = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "EDGE"]
PASS_RATE = 0.9
BASE = dict(angle=10, dx=0, dy=0, scale=1.0, tilt_deg=0)
MAX_WARM = 160                  # still frames the machine may use to reach TRACK before the test starts


def new_sheet(rows: int, cols: int, seed: int, **kwargs) -> MovingSheet:
    """A synthetic sheet that really CONTAINS the words of the list (planted in the 8 directions).

    Before, the letters were random, so the search never found a word and the state machine went
    READ -> SEARCH again and again: it never reached TRACK and the track/speed tests measured nothing."""
    return MovingSheet(rows, cols, seed=seed, plant=WORDS, **kwargs)


def warm_up(machine: StateMachine, pre: Preprocessor, frame_of, max_frames: int = MAX_WARM) -> int:
    """Show the still sheet until the machine reaches TRACK. Returns the number of frames used.
    frame_of(i) gives the camera frame number i."""
    i = 0
    while machine.state is not State.TRACK and i < max_frames:
        machine.step(pre(frame_of(i), i, i / 30))
        i += 1
    return i


# ----------------------------------------------------------------------
# reading check
# ----------------------------------------------------------------------
def letter_accuracy(grid, truth_letters: list[list[str]], backend: Backend) -> float:
    """Share of correctly read letters; the grid may be turned by 90 degrees, so 4 turns are tried."""
    rotation = int(backend.detect_rotation(grid, WORDS)) if backend.detect_rotation else 0
    reading = backend.read_grid(grid, rotation)
    read = np.array([[cell.letter for cell in row] for row in reading.cells])
    truth = np.array(truth_letters)
    best = 0.0
    for k in range(4):
        turned = np.rot90(truth, k)
        if turned.shape == read.shape:
            best = max(best, float((turned == read).mean()))
    return best


def check_frame(sheet: MovingSheet, pose, backend: Backend, detector: GridDetector, seed: int, **render) -> dict:
    """Render one frame and measure detection and reading."""
    frame = sheet.render(pose, noise=2, seed=seed, **render)
    packet = Preprocessor()(frame, 0, 0.0)
    grid = detector.detect(packet)
    out = dict(detected=grid is not None, size_ok=False, corner_err=float("nan"), cell_px=float("nan"),
               accuracy=float("nan"), passed=False)
    if grid is None:
        return out
    out["size_ok"] = sorted((grid.rows, grid.cols)) == sorted((sheet.rows, sheet.cols))
    out["corner_err"] = best_cyclic_error(grid.corners, sheet.corners(pose))[0]
    out["cell_px"] = mean_cell_pixels(grid.corners, grid.rows, grid.cols)
    if backend.has_reader and out["size_ok"]:
        out["accuracy"] = letter_accuracy(grid, sheet.letters, backend)
        out["passed"] = out["accuracy"] >= 0.98
    else:                                                  # proxy until person B's reader exists
        proxy = readability(frame, sheet.rows, sheet.cols)
        out["accuracy"] = proxy["cells_with_letter"]
        out["passed"] = bool(proxy["size_ok"] and proxy["cells_with_letter"] >= 0.95)
    return out


def sweep(values, make_pose, label: str, seeds: int, backend: Backend, rows=10, cols=10, grid_width=450.0):
    detector = GridDetector()
    table = []
    for value in values:
        results = []
        for seed in range(seeds):
            sheet = new_sheet(rows, cols, seed, grid_width=grid_width if label != "grid_width" else value)
            rng = np.random.default_rng(100 + seed)
            pose = sheet.pose(**make_pose(value, float(rng.uniform(-30, 30))))
            if not sheet.inside(pose):
                continue
            results.append(check_frame(sheet, pose, backend, detector, seed))
        if not results:
            continue
        good = [r for r in results if r["detected"]]
        table.append({
            label: value,
            "frames": len(results),
            "detected_%": round(100 * len(good) / len(results)),
            "size_ok_%": round(100 * sum(r["size_ok"] for r in results) / len(results)),
            "cell_px": round(float(np.nanmean([r["cell_px"] for r in good])), 1) if good else float("nan"),
            "corner_err_px": round(float(np.nanmean([r["corner_err"] for r in good])), 2) if good else float("nan"),
            "accuracy": round(float(np.nanmean([r["accuracy"] for r in good])), 3) if good else float("nan"),
            "pass_%": round(100 * sum(r["passed"] for r in results) / len(results)),
        })
    return table


def save_csv(name: str, table: list[dict]) -> None:
    if not table:
        return
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def show(title: str, table: list[dict]) -> None:
    print(f"\n{title}")
    if not table:
        print("  (no data)")
        return
    keys = list(table[0])
    print("  " + "  ".join(f"{k:>13}" for k in keys))
    for row in table:
        print("  " + "  ".join(f"{row[k]:>13}" for k in keys))


def last_passing(table: list[dict], key: str, ascending: bool) -> float | None:
    """Limit value: walk from the easy end towards the hard end while the pass rate stays high."""
    ordered = sorted(table, key=lambda r: r[key], reverse=not ascending)
    limit = None
    for row in ordered:
        if row["pass_%"] >= 100 * PASS_RATE:
            limit = row[key]
        else:
            break
    return limit


# ----------------------------------------------------------------------
# 1 and 2: cell size, tilt
# ----------------------------------------------------------------------
def run_cell(seeds: int, backend: Backend, quick: bool) -> dict:
    widths = [500, 300, 200, 150, 120] if quick else [600, 500, 400, 300, 240, 200, 170, 140, 120, 100]
    table = sweep(widths, lambda w, angle: dict(angle=angle), "grid_width", seeds, backend)
    for row in table:
        row["cell_px_nominal"] = round(row["grid_width"] / 10, 1)
    show("SMALLEST CELL  (10 x 10 grid, random rotation, noise 2)", table)
    save_csv("limits_cell.csv", table)
    smallest = last_passing(table, "grid_width", ascending=False)
    return {"smallest_grid_width_px": smallest,
            "smallest_cell_px": None if smallest is None else round(smallest / 10, 1)}


def run_tilt(seeds: int, backend: Backend, quick: bool) -> dict:
    angles = [0, 30, 50, 65] if quick else [0, 15, 30, 40, 50, 55, 60, 65, 70, 75]
    out = {}
    for axis in ("x", "y"):
        table = sweep(angles, lambda t, angle, axis=axis: dict(angle=angle, tilt_deg=t, tilt_axis=axis),
                      "tilt_deg", seeds, backend)
        show(f"LARGEST TILT  (sheet turned around its {'horizontal' if axis == 'x' else 'vertical'} axis)", table)
        save_csv(f"limits_tilt_{axis}.csv", table)
        out[f"max_tilt_deg_{axis}"] = last_passing(table, "tilt_deg", ascending=True)
    return out


# ----------------------------------------------------------------------
# 3: one full video through the state machine
# ----------------------------------------------------------------------
def build_video(sheet: MovingSheet, quick: bool):
    """Phases after the warm-up: movement (rotate, zoom, tilt), hand over the grid, still.
    The first still phase is not here any more: run_track shows the still sheet until the machine
    reaches TRACK (warm_up). Returns poses + phase names."""
    n = (30, 20, 12) if quick else (60, 40, 20)
    end = dict(angle=40, dx=70, dy=25, scale=1.15, tilt_deg=20)
    path = smooth_path(n[0], BASE, end) + [end] * n[1] + [end] * n[2]
    phase = ["move"] * n[0] + ["hand"] * n[1] + ["still2"] * n[2]
    return path, phase


def run_track(backend: Backend, quick: bool) -> dict:
    sheet = new_sheet(10, 10, 3)
    path, phase = build_video(sheet, quick)
    poses = [sheet.pose(**p) for p in path]
    pre = Preprocessor()
    machine = StateMachine(WORDS, backend)
    rows, step_ms, errors = [], [], []
    anchor = None
    hand_f1 = []
    centre_errors, corner_errors_px = [], []
    base_pose = sheet.pose(**BASE)

    def schedule():
        """First the still sheet until the machine reaches TRACK, then movement, hand, still."""
        warm = 0
        while machine.state is not State.TRACK and warm < MAX_WARM:       # checked after every step
            yield base_pose, "still"
            warm += 1
        if machine.state is not State.TRACK:
            print(f"  WARNING: TRACK was not reached in {MAX_WARM} still frames (reader found no word?)")
        else:
            print(f"  TRACK reached after {warm} still frames")
        yield from zip(poses, phase)

    for i, (pose, name) in enumerate(schedule()):
        hand = hand_polygon(sheet.corners(pose), 0.25) if name == "hand" else None
        packet = pre(sheet.render(pose, hand=hand, noise=2, seed=i), i, i / 30)
        t = time.perf_counter()
        state, matches, grid, covered = machine.step(packet)
        step_ms.append((time.perf_counter() - t) * 1000)
        err = float("nan")
        if state is State.TRACK and grid is not None:
            if anchor is None:
                anchor = (grid.corners.copy(), pose)
            expected = project(pose @ np.linalg.inv(anchor[1]), anchor[0])
            err = corner_errors(grid.corners, expected)[0]
            errors.append(err)
            shown = projection_error(grid, expected)          # error of what the overlay would draw
            corner_errors_px.append(shown["corner_mean"])
            centre_errors.append(shown["centre_mean"])
            if name == "hand":
                truth = cells_under_polygon(grid, hand, 0.5)
                tp = len(covered & truth)
                precision, recall = tp / max(1, len(covered)), tp / max(1, len(truth))
                hand_f1.append(0.0 if tp == 0 else 2 * precision * recall / (precision + recall))
        rows.append({"frame": i, "phase": name, "state": state.value, "step_ms": round(step_ms[-1], 1),
                     "corner_err_px": None if np.isnan(err) else round(err, 2), "covered_cells": len(covered)})
    save_csv("limits_track.csv", rows)
    in_track = sum(r["state"] == "TRACK" for r in rows)
    steady = [m for m, r in zip(step_ms, rows) if r["state"] == "TRACK"]
    summary = {
        "frames": len(rows),
        "track_frames_%": round(100 * in_track / len(rows)),
        "tracking_error_mean_px": round(float(np.mean(errors)), 2) if errors else None,
        "tracking_error_max_px": round(float(np.max(errors)), 2) if errors else None,
        "projection_error_corners_mean_px": round(float(np.mean(corner_errors_px)), 2) if corner_errors_px else None,
        "projection_error_cell_centres_mean_px": round(float(np.mean(centre_errors)), 2) if centre_errors else None,
        "full_detections_in_track_%": round(100 * machine.full_detection_ratio, 1),
        "median_step_ms_track": round(statistics.median(steady), 1) if steady else None,
        "fps_of_the_machine_in_track": round(1000 / statistics.median(steady), 1) if steady else None,
        "hand_cells_f1": round(float(np.mean(hand_f1)), 2) if hand_f1 else None,
        "transitions": [list(t) for t in machine.transitions][:12],
    }
    print("\nTRACKING VIDEO (still -> movement -> hand -> still)")
    for key, value in summary.items():
        if key != "transitions":
            print(f"  {key:<30} {value}")
    print("  first transitions:", ", ".join(f"{a}->{b}@{f}" for f, a, b, _ in machine.transitions[:6]))
    return summary


# ----------------------------------------------------------------------
# 4: speed
# ----------------------------------------------------------------------
def run_speed(backend: Backend, quick: bool) -> dict:
    speeds = [2, 8, 20, 40] if quick else [2, 5, 10, 20, 30, 45, 60, 90]
    sheet = new_sheet(10, 10, 4)
    table = []
    for speed in speeds:
        pre = Preprocessor()
        machine = StateMachine(WORDS, backend)
        base = sheet.pose(**BASE)
        warm = warm_up(machine, pre, lambda k: sheet.render(base, noise=2, seed=k))     # reach TRACK first
        poses = []
        for i in range(30):                                     # the paper slides left and right at `speed` px / frame
            dx = speed * i if speed * i < 120 else 120 - (speed * i - 120) % 240
            poses.append(sheet.pose(angle=10 + 0.3 * i, dx=float(np.clip(dx, -120, 120)), dy=0, scale=1.0))
        reached = machine.state is State.TRACK
        kept = 0
        lost = 0
        accurate = 0                                            # TRACK and the drawn grid really sits on the paper
        for i, pose in enumerate(poses, start=warm):
            if not sheet.inside(pose):
                continue
            blur = int(speed * 0.5)                                    # a fast paper is also motion-blurred
            state, _, grid, _ = machine.step(pre(sheet.render(pose, noise=2, seed=i, motion_blur=blur), i, 0))
            kept += state is State.TRACK
            lost += state in (State.LOST, State.SEARCH)
            if state is State.TRACK and grid is not None:
                error = best_cyclic_error(grid.corners, sheet.corners(pose))[0]
                accurate += error < 0.25 * mean_cell_pixels(sheet.corners(pose), sheet.rows, sheet.cols)   # < quarter of a cell
        moving = max(1, sum(sheet.inside(p) for p in poses))
        table.append({"px_per_frame": speed, "warm_up_frames": warm, "reached_TRACK": reached,
                      "in_TRACK_%": round(100 * kept / moving), "grid_on_paper_%": round(100 * accurate / moving),
                      "lost_or_search_frames": lost})
    show("FASTEST MOVEMENT  (the paper slides sideways, motion blur = speed / 2 px)", table)
    save_csv("limits_speed.csv", table)
    ok = [r["px_per_frame"] for r in table if r["in_TRACK_%"] >= 90 and r["grid_on_paper_%"] >= 90]
    return {"max_speed_px_per_frame": max(ok) if ok else None}


# ----------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="T4 limits (smallest cell, largest tilt, speed, hand)")
    parser.add_argument("--only", choices=["cell", "tilt", "track", "speed"], action="append")
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)
    wanted = set(args.only or ["cell", "tilt", "track", "speed"])
    seeds = 2 if args.quick else args.seeds

    backend = Backend.default()
    print(f"reader of person B available: {backend.has_reader} "
          f"({'letter accuracy' if backend.has_reader else 'proxy: one letter-like blob per cell'})")
    summary: dict = {"reader": "person B" if backend.has_reader else "proxy"}
    if "cell" in wanted:
        summary["cell"] = run_cell(seeds, backend, args.quick)
    if "tilt" in wanted:
        summary["tilt"] = run_tilt(seeds, backend, args.quick)
    if "track" in wanted:
        summary["track"] = run_track(backend, args.quick)
    if "speed" in wanted:
        summary["speed"] = run_speed(backend, args.quick)
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS / "limits_summary.json"
    if summary_path.exists():                       # with --only, keep the parts that were not run now
        try:
            summary = {**json.loads(summary_path.read_text(encoding="utf-8")), **summary}
        except ValueError:
            pass
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nsummary: {json.dumps({k: v for k, v in summary.items() if k != 'track'}, indent=None)}")
    print(f"saved in {RESULTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
