"""The application loop: video in, pipeline, drawing, keys, measurements.

Keys:  q / ESC quit   SPACE pause   s snapshot   d debug panel
       r reset        m mirror on/off

The pipeline pieces of the other team members are optional while they are being
written: if `state.py` (StateMachine, person C) is missing, a small stand-in
runs SEARCH only (detect the grid every frame) so that the video, the grid
detection and the status bar can be tested alone.
"""
from __future__ import annotations

import csv
import json
import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .contracts import GridResult, State, WordMatch
from .detect import GridDetector
from .display import check_window_support, open_window
from .preprocess import Preprocessor
from .source import VideoSource
from .statusbar import draw_status
from .words_io import read_words_file


# ----------------------------------------------------------------------
# optional parts written by the other members
# ----------------------------------------------------------------------
def load_words(path: str) -> list[str]:
    """Words from the .txt file (uses person B's loader once it exists)."""
    try:
        from .search import load_words as b_load_words   # person B
    except ImportError:
        return read_words_file(path)
    return b_load_words(path)


class _StandInEngine:
    """Used until person C's StateMachine exists: SEARCH only, no words."""

    def __init__(self, words: list[str], detector: GridDetector):
        self.words = words
        self.detector = detector
        self.timings: dict[str, float] = {}
        self._grid: GridResult | None = None
        self.state = State.SEARCH
        self.is_stand_in = True

    def step(self, packet):
        grid = self.detector.detect(packet, None if self._grid is None else self._grid.corners)
        self._grid = grid
        self.state = State.LOCK if grid is not None else State.SEARCH
        self.timings = {"detect": self.detector.last_ms}
        matches = [WordMatch(w, False, False, [], None) for w in self.words]
        return self.state, matches, grid, set()

    def reset(self) -> None:
        self._grid = None
        self.state = State.SEARCH


def make_engine(words: list[str], detector: GridDetector):
    try:
        from .state import StateMachine                    # person C
    except ImportError:
        return _StandInEngine(words, detector)
    engine = StateMachine(words)
    engine.is_stand_in = False
    return engine


def _draw_overlay(frame, grid, matches, covered):
    try:
        from .overlay import draw_overlay                   # person C
    except ImportError:
        return frame
    return draw_overlay(frame, grid, matches, covered) or frame


# ----------------------------------------------------------------------
# measurements
# ----------------------------------------------------------------------
class StageTimer:
    """Milliseconds of each stage of the last frame (smoothed for display)."""

    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha
        self.values: dict[str, float] = {}

    def record(self, name: str, ms: float) -> None:
        old = self.values.get(name)
        self.values[name] = ms if old is None else (1 - self.alpha) * old + self.alpha * ms


@dataclass
class FpsLog:
    frame_ms: list[float] = field(default_factory=list)

    def add(self, ms: float) -> None:
        self.frame_ms.append(ms)

    def median_fps(self) -> float:
        usable = self.frame_ms[5:] or self.frame_ms     # ignore warm-up
        return 1000.0 / statistics.median(usable) if usable else 0.0

    def save_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["frame", "frame_ms", "fps"])
            for i, ms in enumerate(self.frame_ms):
                writer.writerow([i, f"{ms:.2f}", f"{1000.0 / ms:.2f}" if ms > 0 else ""])


# ----------------------------------------------------------------------
# drawing helpers
# ----------------------------------------------------------------------
def _toast(frame, text: str) -> None:
    """Short green message in the middle-top of the picture (feedback for the s key)."""
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    x = max(10, (frame.shape[1] - tw) // 2)
    cv2.rectangle(frame, (x - 12, 12), (x + tw + 12, 24 + th + 10), (0, 0, 0), -1)
    cv2.putText(frame, text, (x, 24 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)


def _put(frame, text, org, scale=0.55, color=(255, 255, 255)):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_debug(frame, grid: GridResult | None, timer: StageTimer, engine, source: VideoSource,
               fps: float, packet) -> None:
    """Debug panel: stage times, grid info, corner labels and a mini view of the warped grid."""
    lines = [f"source: {source.label}", f"mirror: {'on' if source.mirror else 'off'}   FPS {fps:.1f}",
             f"blurry: {packet.is_blurry}"]
    for name, ms in timer.values.items():
        lines.append(f"{name:<11}{ms:6.1f} ms")
    for name, ms in getattr(engine, "timings", {}).items():
        lines.append(f"  {name:<9}{ms:6.1f} ms")
    if grid is not None:
        cell_px = float(np.linalg.norm(grid.corners[1] - grid.corners[0])) / grid.cols
        lines.append(f"grid {grid.rows}x{grid.cols}  cell ~{cell_px:.0f}px")
    box_h = 12 + 20 * len(lines)
    cv2.rectangle(frame, (6, 6), (330, 6 + box_h), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        _put(frame, text, (14, 26 + 20 * i), 0.5, (0, 255, 255) if i == 0 else (255, 255, 255))
    if grid is None:
        return
    pts = grid.corners.astype(np.int32)
    cv2.polylines(frame, [pts], True, (0, 255, 0), 2, cv2.LINE_AA)
    for label, p in zip(("TL", "TR", "BR", "BL"), pts):
        cv2.circle(frame, tuple(int(v) for v in p), 6, (0, 0, 255), -1, cv2.LINE_AA)
        _put(frame, label, (int(p[0]) + 8, int(p[1]) - 8), 0.5, (0, 255, 255))
    for r in range(grid.rows + 1):
        for a, b in (((0, r), (grid.cols, r)),):
            pa = _project(grid, a)
            pb = _project(grid, b)
            cv2.line(frame, pa, pb, (0, 200, 0), 1, cv2.LINE_AA)
    for c in range(grid.cols + 1):
        cv2.line(frame, _project(grid, (c, 0)), _project(grid, (c, grid.rows)), (0, 200, 0), 1, cv2.LINE_AA)
    mini_w = 220
    mini_h = int(mini_w * grid.rows / grid.cols)
    mini = cv2.cvtColor(cv2.resize(grid.warped, (mini_w, mini_h), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_GRAY2BGR)
    h, w = frame.shape[:2]
    if mini_h + 90 < h and mini_w + 12 < w:
        x0, y0 = w - mini_w - 8, 8
        frame[y0:y0 + mini_h, x0:x0 + mini_w] = mini
        cv2.rectangle(frame, (x0, y0), (x0 + mini_w, y0 + mini_h), (0, 255, 255), 1)


def _project(grid: GridResult, cell_xy) -> tuple[int, int]:
    from .contracts import CELL_SIZE
    point = np.float32([[[cell_xy[0] * CELL_SIZE, cell_xy[1] * CELL_SIZE]]])
    x, y = cv2.perspectiveTransform(point, grid.H_inv)[0, 0]
    return int(round(x)), int(round(y))


# ----------------------------------------------------------------------
# main loop
# ----------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]      # the folder that holds words.txt, data/, results/


@dataclass
class AppConfig:
    source: str = "0"
    words_path: str = "words.txt"
    mirror: bool = False
    phone_url: str | None = None
    phone_index: int = 1
    camera_index: int = 0
    width: int = 1280
    height: int = 720
    display: bool = True
    debug: bool = False
    max_frames: int = 0
    loop: bool = False
    results_dir: str = str(PROJECT_ROOT / "results")              # not relative to the terminal folder
    snapshots_dir: str = str(PROJECT_ROOT / "data" / "snapshots")
    save_video: str | None = None
    illumination: str = "background"


def run(cfg: AppConfig) -> int:
    words = load_words(cfg.words_path)
    print(f"[words] {len(words)} words from {cfg.words_path}: {', '.join(words)}")
    if cfg.display:
        check_window_support()          # before touching the camera
    source = VideoSource(cfg.source, cfg.mirror, phone_url=cfg.phone_url, phone_index=cfg.phone_index,
                         camera_index=cfg.camera_index, width=cfg.width, height=cfg.height, loop=cfg.loop)
    print(f"[source] {source.label}  mirror={'on' if cfg.mirror else 'off'}")
    pre = Preprocessor(cfg.illumination, blur_ratio=0.3)
    detector = GridDetector()
    engine = make_engine(words, detector)
    if getattr(engine, "is_stand_in", False):
        print("[info] state.py (StateMachine) not found yet: running the grid-detection stand-in")

    timer, fps_log = StageTimer(), FpsLog()
    debug, paused = cfg.debug, False
    fps_smooth, last_state, last_packet, last_view = 0.0, State.SEARCH, None, None
    recent: deque[float] = deque(maxlen=30)
    writer = None
    toast_text, toast_until = "", 0.0
    window = "AR Word Search  (q quit, space pause, s snapshot, d debug, r reset, m mirror)"
    if cfg.display:
        try:
            open_window(window)
        except Exception:
            source.release()          # do not keep the camera locked
            raise
    index, t_start = 0, time.perf_counter()
    exit_code = 0
    try:
        while True:
            loop_start = time.perf_counter()
            if not paused:
                t0 = time.perf_counter()
                frame = source.read()
                if frame is None:
                    print("[source] no more frames" if not source.is_live else "[source] camera/stream stopped")
                    exit_code = 0 if not source.is_live else 1
                    break
                t1 = time.perf_counter()
                packet = pre(frame, index, t1 - t_start)
                t2 = time.perf_counter()
                state, matches, grid, covered = engine.step(packet)
                t3 = time.perf_counter()
                raw = packet.frame.copy()
                view = packet.frame
                view = _draw_overlay(view, grid, matches, covered)
                t4 = time.perf_counter()
                draw_status(view, words, matches, state, fps_smooth)
                if debug:
                    draw_debug(view, grid, timer, engine, source, fps_smooth, packet)
                t5 = time.perf_counter()
                for name, a, b in (("capture", t0, t1), ("preprocess", t1, t2), ("engine", t2, t3),
                                   ("draw", t3, t4), ("status+dbg", t4, t5)):
                    timer.record(name, (b - a) * 1000)
                last_state, last_packet, last_view, last_raw, last_grid = state, packet, view, raw, grid
                index += 1
                if cfg.save_video:
                    if writer is None:
                        h, w = view.shape[:2]
                        writer = cv2.VideoWriter(cfg.save_video, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h))
                    writer.write(view)
            if cfg.display and last_view is not None:
                shown = last_view
                if time.time() < toast_until:
                    shown = last_view.copy()
                    _toast(shown, toast_text)
                cv2.imshow(window, shown)
            key = cv2.waitKey(1 if cfg.display else 1) & 0xFF if cfg.display else 255
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                paused = not paused
            elif key == ord("d"):
                debug = not debug
            elif key == ord("m"):
                source.mirror = not source.mirror
                print(f"[mirror] {'on' if source.mirror else 'off'}")
            elif key == ord("r"):
                engine.reset()
                pre.reset()
                print("[reset]")
            elif key == ord("s") and last_packet is not None:
                saved = _save_snapshot(cfg, last_raw, last_view, last_packet, last_state, last_grid, fps_smooth)
                toast_text, toast_until = f"SNAPSHOT SAVED: {saved.name}.png", time.time() + 2.5

            if not paused:
                frame_ms = (time.perf_counter() - loop_start) * 1000
                fps_log.add(frame_ms)
                recent.append(frame_ms)
                fps_smooth = 1000.0 * len(recent) / sum(recent)
            if cfg.max_frames and index >= cfg.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        source.release()
        if writer is not None:
            writer.release()
        if cfg.display:
            cv2.destroyAllWindows()

    if fps_log.frame_ms:
        csv_path = Path(cfg.results_dir) / "fps.csv"
        fps_log.save_csv(csv_path)
        median = fps_log.median_fps()
        verdict = "OK" if median >= 15 else "BELOW the required 15 FPS"
        print(f"[fps] median {median:.1f} FPS over {len(fps_log.frame_ms)} frames ({verdict}); saved {csv_path}")
    return exit_code


def _save_snapshot(cfg, raw, view, packet, state, grid, fps) -> Path:
    folder = Path(cfg.snapshots_dir).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = folder / f"snap_{stamp}_{packet.index:05d}"
    cv2.imwrite(f"{stem}.png", raw)
    cv2.imwrite(f"{stem}_overlay.png", view)
    meta = {
        "frame_index": packet.index, "state": state.value if isinstance(state, State) else str(state),
        "fps": round(fps, 1), "blurry": bool(packet.is_blurry),
        "grid_rows": None if grid is None else grid.rows, "grid_cols": None if grid is None else grid.cols,
        "corners": None if grid is None else np.round(grid.corners, 1).tolist(),
        "ground_truth": None,    # fill in: list of strings, one per grid row, as the paper reads
        "notes": "",
    }
    Path(f"{stem}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[snapshot] saved in folder: {folder}")
    print(f"[snapshot] {stem.name}.png (camera frame), {stem.name}_overlay.png (with drawing), {stem.name}.json")
    return stem
