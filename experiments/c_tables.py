"""Person C result tables (T4 + T5) that the split document asks for.

    python -m experiments.c_tables                  # everything (about 4-6 minutes)
    python -m experiments.c_tables --only track     # tracking_stats.csv + reprojection.csv
    python -m experiments.c_tables --only occlusion # occlusion.csv
    python -m experiments.c_tables --only lighting  # lighting.csv
    python -m experiments.c_tables --quick          # shorter / fewer cases

Files written to results/:
    tracking_stats.csv   C3   share of frames that needed a full detection, per phase of the video
    reprojection.csv     C11  reprojection error (px) of the overlay at the grid corners / cell centres, per frame
    occlusion.csv        C6   hand covering 0..40 % of the grid: is tracking kept, how good is `covered`
    lighting.csv         C7   gain / gradient (uneven light) x illumination method: detection + reading
"""
from __future__ import annotations

import argparse
import csv
import statistics
import time

import numpy as np

from experiments.common import ROOT                                           # puts ROOT on sys.path
from experiments.limits import BASE, WORDS, letter_accuracy     # noqa: E402
from ar_wordsearch.contracts import State                                     # noqa: E402
from ar_wordsearch.detect import GridDetector                                 # noqa: E402
from ar_wordsearch.occlusion import cells_under_polygon                       # noqa: E402
from ar_wordsearch.overlay import projection_error                            # noqa: E402
from ar_wordsearch.preprocess import Preprocessor                             # noqa: E402
from ar_wordsearch.state import Backend, StateMachine                         # noqa: E402
from ar_wordsearch.tracking import corner_errors, project                     # noqa: E402
from tests.synth_motion import MovingSheet, hand_polygon, smooth_path         # noqa: E402

RESULTS = ROOT / "results"


def save_csv(name: str, rows: list[dict]) -> None:
    if not rows:
        return
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  saved results/{name}  ({len(rows)} rows)")


def r2(x, n=2):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


# ----------------------------------------------------------------------
# C3 + C11: one video through the state machine
# ----------------------------------------------------------------------
def run_track(backend: Backend, quick: bool) -> None:
    sheet = MovingSheet(10, 10, seed=3)
    # same phases as experiments/limits.py, but the first "still" phase lasts until the machine reaches
    # TRACK (the reader works in a background thread, so the number of frames it needs is not fixed)
    n_move, n_hand, n_still2 = (30, 20, 12) if quick else (60, 40, 20)
    end = dict(angle=40, dx=70, dy=25, scale=1.15, tilt_deg=20)
    tail_path = smooth_path(n_move, BASE, end) + [end] * (n_hand + n_still2)
    tail_phase = ["move"] * n_move + ["hand"] * n_hand + ["still2"] * n_still2
    pre = Preprocessor()
    machine = StateMachine(WORDS, backend)
    anchor = None
    frames = []
    max_warm = 80 if quick else 160

    def step_frame(i, pose, name):
        nonlocal anchor
        hand = hand_polygon(sheet.corners(pose), 0.25) if name == "hand" else None
        packet = pre(sheet.render(pose, hand=hand, noise=2, seed=i), i, i / 30)
        before_total = machine.stats.total_detections
        before_track = machine.stats.track_detections
        t = time.perf_counter()
        state, matches, grid, covered = machine.step(packet)
        ms = (time.perf_counter() - t) * 1000
        row = dict(frame=i, phase=name, state=state.value,
                   full_detection=int(machine.stats.total_detections > before_total),
                   full_detection_in_track=int(machine.stats.track_detections > before_track),
                   step_ms=round(ms, 1), corner_err_px="", proj_corner_mean_px="", proj_corner_max_px="",
                   proj_centre_mean_px="", proj_centre_max_px="")
        if state is State.TRACK and grid is not None:
            if anchor is None:
                anchor = (grid.corners.copy(), pose)
            expected = project(pose @ np.linalg.inv(anchor[1]), anchor[0])
            row["corner_err_px"] = r2(corner_errors(grid.corners, expected)[0], 3)
            shown = projection_error(grid, expected)
            row["proj_corner_mean_px"] = r2(shown["corner_mean"], 3)
            row["proj_corner_max_px"] = r2(shown["corner_max"], 3)
            row["proj_centre_mean_px"] = r2(shown["centre_mean"], 3)
            row["proj_centre_max_px"] = r2(shown["centre_max"], 3)
        frames.append(row)
        return state

    base_pose = sheet.pose(**BASE)
    i = 0
    while i < max_warm:
        state = step_frame(i, base_pose, "still")
        i += 1
        if state is State.TRACK and i >= 20:
            break
    print(f"  TRACK reached after {i} still frames" if machine.state is State.TRACK
          else f"  WARNING: TRACK not reached in {i} frames")
    for pose_params, name in zip(tail_path, tail_phase):
        step_frame(i, sheet.pose(**pose_params), name)
        i += 1

    # --- reprojection.csv : per frame in TRACK + a summary row per phase
    rep = [r for r in frames if r["state"] == "TRACK" and r["proj_corner_mean_px"] != ""]
    out = [{"frame": r["frame"], "phase": r["phase"], "corner_mean_px": r["proj_corner_mean_px"],
            "corner_max_px": r["proj_corner_max_px"], "cell_centre_mean_px": r["proj_centre_mean_px"],
            "cell_centre_max_px": r["proj_centre_max_px"]} for r in rep]
    for name in ["move", "hand", "still2", "ALL"]:
        sel = [r for r in rep if name == "ALL" or r["phase"] == name]
        if sel:
            out.append({"frame": f"mean_{name}", "phase": name,
                        "corner_mean_px": r2(np.mean([r["proj_corner_mean_px"] for r in sel]), 3),
                        "corner_max_px": r2(max(r["proj_corner_max_px"] for r in sel), 3),
                        "cell_centre_mean_px": r2(np.mean([r["proj_centre_mean_px"] for r in sel]), 3),
                        "cell_centre_max_px": r2(max(r["proj_centre_max_px"] for r in sel), 3)})
    save_csv("reprojection.csv", out)

    # --- tracking_stats.csv : per phase + total
    stats = []
    for name in ["still", "move", "hand", "still2", "ALL"]:
        sel = [r for r in frames if name == "ALL" or r["phase"] == name]
        in_track = [r for r in sel if r["state"] == "TRACK"]
        steady = [r["step_ms"] for r in in_track]
        errs = [r["corner_err_px"] for r in in_track if r["corner_err_px"] != ""]
        stats.append({
            "phase": name, "frames": len(sel),
            "frames_in_TRACK": len(in_track),
            "TRACK_%": round(100 * len(in_track) / len(sel)) if sel else 0,
            "full_detections_total": sum(r["full_detection"] for r in sel),
            "full_detections_in_TRACK": sum(r["full_detection_in_track"] for r in sel),
            "full_detection_ratio_in_TRACK_%": round(100 * sum(r["full_detection_in_track"] for r in sel)
                                                     / len(in_track), 1) if in_track else "",
            "tracking_error_mean_px": r2(np.mean(errs), 3) if errs else "",
            "tracking_error_max_px": r2(max(errs), 3) if errs else "",
            "median_step_ms_in_TRACK": r2(statistics.median(steady), 1) if steady else "",
            "fps_in_TRACK": r2(1000 / statistics.median(steady), 1) if steady else "",
        })
    save_csv("tracking_stats.csv", stats)
    save_csv("tracking_per_frame.csv", frames)                # extra: raw data behind both tables
    print("  detection reasons:", machine.stats.reasons)
    print("  official ratio (full detections / TRACK frames): "
          f"{100 * machine.full_detection_ratio:.1f} %   (limit in the PDF: 20 %)")


# ----------------------------------------------------------------------
# C6: hand over the grid
# ----------------------------------------------------------------------
def run_occlusion(backend: Backend, quick: bool) -> None:
    fractions = [0.0, 0.15, 0.25, 0.35] if quick else [0.0, 0.10, 0.15, 0.25, 0.30, 0.40]
    still, hand_n = (150, 20) if quick else (150, 30)
    rows = []
    for fraction in fractions:
        sheet = MovingSheet(10, 10, seed=3)
        pose = sheet.pose(**BASE)
        pre = Preprocessor()
        machine = StateMachine(WORDS, backend)
        for i in range(still):                                    # reach TRACK with no hand
            machine.step(pre(sheet.render(pose, noise=2, seed=i), i, i / 30))
        reached = machine.state is State.TRACK
        poly = hand_polygon(sheet.corners(pose), fraction) if fraction > 0 else None
        truth_cells = None
        kept, f1s, cov_counts = 0, [], []
        before = machine.stats.total_detections
        for j in range(hand_n):
            i = still + j
            packet = pre(sheet.render(pose, hand=poly, noise=2, seed=i), i, i / 30)
            state, matches, grid, covered = machine.step(packet)
            kept += state is State.TRACK
            if poly is not None and grid is not None:
                truth_cells = cells_under_polygon(grid, poly, 0.5)
                tp = len(covered & truth_cells)
                p, r = tp / max(1, len(covered)), tp / max(1, len(truth_cells))
                f1s.append(0.0 if tp == 0 else 2 * p * r / (p + r))
            cov_counts.append(len(covered))
        rows.append({
            "hand_fraction_%": round(100 * fraction), "reached_TRACK_before_hand": int(reached),
            "frames_with_hand": hand_n, "frames_in_TRACK": kept,
            "TRACK_%": round(100 * kept / hand_n),
            "full_detections_during_hand": machine.stats.total_detections - before,
            "covered_cells_mean": r2(np.mean(cov_counts), 1),
            "true_cells_under_hand": len(truth_cells) if truth_cells is not None else 0,
            "covered_f1": r2(np.mean(f1s), 2) if f1s else "",
        })
        print(f"  hand {rows[-1]['hand_fraction_%']:>3} %   TRACK {rows[-1]['TRACK_%']:>3} %   "
              f"F1 {rows[-1]['covered_f1']}")
    save_csv("occlusion.csv", rows)


# ----------------------------------------------------------------------
# C7: uneven light / shadow
# ----------------------------------------------------------------------
def run_lighting(backend: Backend, quick: bool) -> None:
    cases = [("normal", dict()),
             ("dark gain 0.6", dict(gain=0.6)), ("very dark gain 0.4", dict(gain=0.4)),
             ("bright gain 1.3", dict(gain=1.3)),
             ("gradient 0.3", dict(gradient=0.3)), ("gradient 0.5", dict(gradient=0.5)),
             ("gradient 0.7", dict(gradient=0.7)),
             ("dark + gradient 0.5", dict(gain=0.6, gradient=0.5))]
    if quick:
        cases = [cases[0], cases[2], cases[5], cases[7]]
    methods = ["none", "clahe", "background"]
    seeds = 2 if quick else 4
    rows = []
    for label, render in cases:
        for method in methods:
            ok_det = ok_size = ok_pass = 0
            accs = []
            for seed in range(seeds):
                sheet = MovingSheet(10, 10, seed=seed)
                pose = sheet.pose(angle=10 + 12 * seed, dx=0, dy=0, scale=1.0)
                frame = sheet.render(pose, noise=2, seed=seed, **render)
                grid = GridDetector().detect(Preprocessor(method)(frame, 0, 0.0))
                if grid is None:
                    continue
                ok_det += 1
                if sorted((grid.rows, grid.cols)) != sorted((sheet.rows, sheet.cols)):
                    continue
                ok_size += 1
                acc = letter_accuracy(grid, sheet.letters, backend) if backend.has_reader else float("nan")
                accs.append(acc)
                ok_pass += acc >= 0.98
            rows.append({"condition": label, "illumination": method, "frames": seeds,
                         "detected_%": round(100 * ok_det / seeds), "size_ok_%": round(100 * ok_size / seeds),
                         "letter_accuracy": r2(np.mean(accs), 3) if accs else "",
                         "pass_%": round(100 * ok_pass / seeds)})
        print(f"  {label:<22}" + "   ".join(f"{r['illumination']}: {r['letter_accuracy']}"
                                            for r in rows[-3:]))
    save_csv("lighting.csv", rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="C result tables: tracking_stats, reprojection, occlusion, lighting")
    parser.add_argument("--only", choices=["track", "occlusion", "lighting"], action="append")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)
    wanted = set(args.only or ["track", "occlusion", "lighting"])
    backend = Backend.default()
    print(f"reader of person B available: {backend.has_reader}")
    if "track" in wanted:
        print("\nTRACKING VIDEO -> tracking_stats.csv + reprojection.csv")
        run_track(backend, args.quick)
    if "occlusion" in wanted:
        print("\nHAND COVERING THE GRID -> occlusion.csv")
        run_occlusion(backend, args.quick)
    if "lighting" in wanted:
        print("\nUNEVEN LIGHT -> lighting.csv")
        run_lighting(backend, args.quick)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
