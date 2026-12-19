"""T4 - the state machine of the application (person C).

Modified version:
- tuned for 12-15 FPS phone camera / large motion
- proximity/rotation guard in _recover_after_suspect
- _looks_like_grid() gate in _acquire (rejects title/margin quads)
- hold last good grid/matches briefly during LOST instead of flashing 0/9

Dynamic version (fast moving sheet, any grid size):
- the tracker predicts the motion (tracking.py), and while it fails the state machine
  "coasts": the overlay follows the predicted pose instead of staying where the paper was
- ALIGNMENT CHECK every frame: the rectified grid is compared with a reference taken when the
  paper was locked (masked NCC). If the pose is off by a fraction of a cell (Lucas-Kanade can
  snap to the next letter of a repetitive grid) the grid is detected again and the pose is
  corrected at once - without reading the letters again
- RELOCALIZATION keeps the orientation of the sheet (tries the 4 corner labellings against the
  reference), so the found words stay valid after a fast move, a rotation or a short loss
- a different sheet (other letters or another grid size) is recognised and starts a new reading
Nothing is hard-coded to a grid size: rows and columns always come from the detection.
"""
from __future__ import annotations

import importlib
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from .contracts import CELL_SIZE, Covered, FramePacket, GridResult, ReadResult, State, WordMatch
from .occlusion import OcclusionDetector
from .tracking import (VEL_DECAY, CornerSmoother, PaperTracker, TrackerStats, grid_diagonal,
                       mean_cell_pixels, project)


# ----------------------------------------------------------------------
# the functions of the other members
# ----------------------------------------------------------------------
def _find_function(name: str, modules=("reader", "search", "voting", "templates")):
    """First function called `name` in the modules of person B (None while they do not exist)."""
    for module_name in modules:
        full = f"{__package__}.{module_name}"
        try:
            module = importlib.import_module(full)
        except ModuleNotFoundError as exc:
            if exc.name == full:            # the file does not exist yet: fine
                continue
            raise                           # a real missing library inside B's file: show it
        if hasattr(module, name):
            return getattr(module, name)
    return None


@dataclass
class Backend:
    """Everything the state machine calls from outside its own files."""
    detect: Callable[[FramePacket, np.ndarray | None], GridResult | None]      # person A
    warp: Callable[[FramePacket, np.ndarray, int, int], GridResult]            # person A
    detect_rotation: Callable[[GridResult, list[str]], int] | None = None      # person B
    read_grid: Callable[[GridResult, int], ReadResult] | None = None           # person B
    search_words: Callable[[ReadResult, list[str]], list[WordMatch]] | None = None   # person B
    make_voter: Callable[[], object] | None = None                             # person B: Voter()

    @property
    def has_reader(self) -> bool:
        return all(f is not None for f in (self.read_grid, self.search_words, self.make_voter))

    @classmethod
    def default(cls, detector=None) -> "Backend":
        from .detect import GridDetector
        from .grid import warp_grid
        detector = detector or GridDetector()
        voter_class = _find_function("Voter")
        return cls(
            detect=detector.detect,
            warp=warp_grid,
            detect_rotation=_find_function("detect_rotation"),
            read_grid=_find_function("read_grid"),
            search_words=_find_function("search_words"),
            make_voter=voter_class,
        )


@dataclass
class StateConfig:
    # [FIX] tuned for 12-15 FPS camera and hand movement
    lock_frames: int = 2                 # sharp and steady frames needed to leave LOCK (was 3)
    lock_motion_fraction: float = 0.012  # more tolerant of a hand-held phone (was 0.006)
    grace: int = 8                       # frames the last pose is kept when tracking fails (was 14)
    recover_tries: int = 6               # then this many frames of detection before LOST (was 12)
    lost_hold: int = 15                  # frames in LOST before SEARCH (was 30)
    read_min_frames: int = 1             # first answer after ONE reading; later readings improve it
    read_max_frames: int = 150           # give up waiting for a good frame after this many frames (was 900 = 30 s)
    blur_patience: int = 6               # frames to wait for a sharp frame in LOCK / READ; then work with a blurred one
    covered_patience: int = 15           # frames to wait for the 'covered cells' ratio to fall; then read anyway
    async_reading: bool = True
    read_max_covered: float = 0.45
    read_retries: int = 2
    refine_interval: int = 60            # was 90: correct drift a bit more often
    refine_max_covered: float = 0.25     # was 0.1: allow refine with partial hand
    refine_max_shift_cells: float = 1.5  # was 0.5: allow correcting larger drift
    reverify_interval: int = 150
    reverify_max_covered: float = 0.20
    suspect_frames: int = 18             # was 8: motion/tilt is not immediately "misalignment"
    search_every: int = 1
    # --- dynamic tracking (fast moving sheet) ---
    relocalize_after: int = 1            # failing frames before the grid is detected again
    relocalize_every: int = 2            # ... and then every N-th failing frame (detection costs time)
    relocalize_min_score: float = 0.5    # orientation score a found quad needs to count as "our sheet"
    new_sheet_votes: int = 3             # consecutive quads that do not look like our sheet -> new sheet
    align_min_score: float = 0.6         # alignment score below this = the pose is off by a fraction of a cell
    align_bad_frames: int = 2            # ... for this many frames in a row before correcting
    coast_overlay_frames: int = 3        # draw the predicted pose for at most this many failing frames (a guess drifts)
    lost_overlay_frames: int = 4         # keep drawing the (coasting) overlay this long after LOST
    show_min_alignment: float = 0.7      # draw the words only while the grid is verified to sit on the letters
    ecc_accept_score: float = 0.5        # an ECC result must reach this alignment score to be believed
    anchor_margin_cells: float = 2.0     # how far (in cells) the grid is searched around the predicted pose
    anchor_min_score: float = 0.25       # correlation a re-anchored pose must reach (blurred letters correlate weakly)
    anchor_margin_peak: float = 0.07     # ... and it must beat the second best position by this much
    anchor_accept_score: float = 0.3     # alignment score of the re-warped grid needed to adopt it
    ecc_below: float = 0.9               # alignment below this: refine the pose by direct image alignment (ECC)
    content_changed_fraction: float = 0.15   # share of cells with different letters that forces a new reading
    research_when_empty: bool = True     # no word found after the retries: detect the grid again (once)
    lock_size_checks: int = 2            # extra detections in LOCK to confirm the grid size; then it reads anyway
    size_votes: int = 2                  # full detections in a row that must agree on ANOTHER grid size before it is adopted
    read_only_when_steady: bool = False  # False: letters are read even while the paper moves (blurred frames are still skipped)
    read_max_motion_fraction: float = 0.01   # only used when read_only_when_steady=True
    second_read_after: int = 20          # TRACK: first extra reading this many frames after the first answer (more votes)


def letters_signature(result) -> str:
    if result is None or not getattr(result, "cells", None):
        return ""
    return "".join(cell.letter for row in result.cells for cell in row)


# ----------------------------------------------------------------------
# comparing the rectified grid with a reference (alignment + orientation)
# ----------------------------------------------------------------------
SMALL_PX = 8          # pixels per cell of the small picture used for the alignment check
ORIENT_PX = 16        # pixels per cell used to choose the orientation of a found quad


def _small(gray: np.ndarray, rows: int, cols: int) -> np.ndarray:
    small = cv2.resize(gray, (cols * SMALL_PX, rows * SMALL_PX), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small.astype(np.float32), (3, 3), 0)


def _masked_ncc(a: np.ndarray, b: np.ndarray, covered, rows: int, cols: int) -> float:
    """Normalised cross-correlation of two rectified grids; covered cells (hand) are ignored."""
    weight = np.ones(a.shape, np.float32)
    for r, c in covered:
        if 0 <= r < rows and 0 <= c < cols:
            weight[r * SMALL_PX:(r + 1) * SMALL_PX, c * SMALL_PX:(c + 1) * SMALL_PX] = 0.0
    total = float(weight.sum())
    if total < 0.3 * weight.size:
        return 1.0                                   # too little is visible to judge
    da = a - float((a * weight).sum()) / total
    db = b - float((b * weight).sum()) / total
    den = float(np.sqrt((weight * da * da).sum() * (weight * db * db).sum()))
    return float((weight * da * db).sum()) / den if den > 1e-6 else 1.0


def _median_cell_ncc(a: np.ndarray, b: np.ndarray, rows: int, cols: int) -> float:
    """Median over the cells of the NCC between two (rows*P, cols*P) pictures."""
    P = ORIENT_PX

    def cells(x):
        x = x.reshape(rows, P, cols, P).transpose(0, 2, 1, 3).reshape(rows, cols, -1)
        return x - x.mean(axis=2, keepdims=True)
    A, B = cells(a), cells(b)
    den = np.linalg.norm(A, axis=2) * np.linalg.norm(B, axis=2)
    return float(np.median((A * B).sum(axis=2) / np.maximum(den, 1e-6)))


class ReadJob:
    def __init__(self, work, epoch: int, covered: Covered, purpose: str, background: bool):
        self.epoch, self.covered, self.purpose = epoch, frozenset(covered), purpose
        self.value = None
        self.error: BaseException | None = None
        self._done = threading.Event()
        self._work = work
        if background:
            threading.Thread(target=self._run, daemon=True).start()
        else:
            self._run()

    def _run(self) -> None:
        try:
            self.value = self._work()
        except BaseException as exc:
            self.error = exc
        finally:
            self._done.set()

    @property
    def done(self) -> bool:
        return self._done.is_set()

    def result(self):
        if self.error is not None:
            raise self.error
        return self.value


class StateMachine:
    def __init__(self, words: list[str], backend: Backend | None = None, config: StateConfig | None = None):
        self.words = list(words)
        self.cfg = config or StateConfig()
        self.backend = backend or Backend.default()
        self.tracker = PaperTracker()
        self.smoother = CornerSmoother()
        self.occlusion = OcclusionDetector()
        self.timings: dict[str, float] = {}
        self.transitions: list[tuple[int, str, str, str]] = []
        self.reset()

    # -- public ---------------------------------------------------------
    def reset(self) -> None:
        self.state = State.SEARCH
        self.grid: GridResult | None = None
        self.rows = self.cols = 0
        self.covered: Covered = set()
        self.matches = self._empty_matches()
        self.voter = self.backend.make_voter() if self.backend.has_reader else None
        self.rotation: int | None = None
        self.signature = ""
        self.stats = TrackerStats()
        self.job: ReadJob | None = None
        self.epoch = getattr(self, "epoch", 0) + 1
        self.frame_no = 0
        self.fail = 0
        self.last_motion = 0.0           # corner movement (px) of the last good tracked frame
        self.alt_size = None             # another grid size seen by a full detection (and how often in a row)
        self.alt_count = 0
        self.lock_checks = 0             # extra size checks already done in LOCK
        self.research_used = False       # the grid was already searched again after 'no word found'
        self._researching = False
        self.lock_count = 0
        self.read_frames = 0
        self.read_attempts = 0
        self.in_state = 0
        self.lost_frames = 0
        self.since_refine = 0
        self.since_reverify = 0
        self.suspect = 0
        self.last_good = None            # [FIX] (grid, matches, covered) of the last valid tracking
        self.sheet_ref16: np.ndarray | None = None     # reference of the locked sheet (orientation)
        self.sheet_small: np.ndarray | None = None     # reference of the locked sheet (alignment)
        self.sheet_dims: tuple[int, int] | None = None
        self.align_bad = 0
        self.align_score = 1.0
        self.new_votes = 0
        self.relocalizations = 0
        self.ecc_corrections = 0
        self.verify_pending = False
        self.anchor_corrections = 0
        self.coast_corners: np.ndarray | None = None
        self.coast_vel = np.zeros((4, 2), np.float32)
        self.tracker.reset()
        self.smoother.reset()
        self.occlusion.reset()

    def step(self, packet: FramePacket):
        self.timings = {}
        self.frame_no += 1
        self.in_state += 1
        self.stats.frames += 1
        if self.state is State.TRACK:
            self.stats.track_frames += 1
        {State.SEARCH: self._search, State.LOCK: self._lock, State.READ: self._read,
         State.TRACK: self._track, State.LOST: self._lost}[self.state](packet)

        visible = self.state in (State.LOCK, State.READ, State.TRACK)
        if visible and self.grid is not None:
            # never draw a guess: the lines are shown only while the rectified grid is verified to
            # match the reference (alignment score) - a short gap is better than a line on a wrong letter
            if self.fail > self.cfg.coast_overlay_frames or self.align_score < self.cfg.show_min_alignment:
                return self.state, self.matches, None, set(self.covered)
            return self.state, self.matches, self.grid, set(self.covered)

        # [FIX] during a short LOST keep the (coasting) overlay instead of flashing 0/9
        if self.state in (State.LOST, State.SEARCH) and self.last_good is not None \
                and self.lost_frames <= self.cfg.lost_overlay_frames:
            g, m, cov = self.last_good
            return self.state, m, g, cov

        return self.state, self.matches, None, set(self.covered)

    @property
    def full_detection_ratio(self) -> float:
        return self.stats.track_detection_ratio

    # -- helpers --------------------------------------------------------
    def _empty_matches(self) -> list[WordMatch]:
        return [WordMatch(w, False, False, [], None) for w in self.words]

    @contextmanager
    def _timed(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.timings[name] = self.timings.get(name, 0.0) + (time.perf_counter() - start) * 1000.0

    def _go(self, new: State, why: str) -> None:
        if new is not self.state:
            self.transitions.append((self.frame_no, self.state.value, new.value, why))
            del self.transitions[:-200]
        self.state = new
        self.in_state = 0

    def _detect(self, packet: FramePacket, ref_corners, reason: str) -> GridResult | None:
        with self._timed("detect"):
            grid = self.backend.detect(packet, ref_corners)
        self.stats.count_detection(reason, in_track=self.state is State.TRACK)
        return grid

    def _search_matches(self, result) -> list[WordMatch]:
        with self._timed("search"):
            found = self.backend.search_words(result, self.words)
        by_word = {m.word: m for m in found}
        out = []
        for word in self.words:
            out.append(by_word.get(word) or by_word.get(word.upper()) or WordMatch(word, False, False, [], None))
        return out

    def _looks_like_grid(self, grid: GridResult) -> bool:
        """[FIX] reject quads that are mostly title/margin instead of the letter grid."""
        if grid is None or grid.warped is None or grid.rows <= 0 or grid.cols <= 0:
            return False
        warped = grid.warped
        if warped.ndim == 3:
            warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        from .occlusion import cell_tiles, cell_contrast
        contrast = cell_contrast(cell_tiles(warped, grid.rows, grid.cols))
        # a real letter grid has visible ink contrast in the majority of cells
        return bool((contrast > 15.0).mean() >= 0.55)

    # -- following the paper --------------------------------------------
    def _may_read(self) -> bool:
        return (not self.cfg.read_only_when_steady) or self._steady()

    def _steady(self) -> bool:
        """True while the paper moves slowly enough to read its letters (reading while it moves wastes CPU)."""
        if self.grid is None:
            return False
        return self.last_motion <= self.cfg.read_max_motion_fraction * grid_diagonal(self.grid.corners)

    def _follow(self, packet: FramePacket):
        with self._timed("track"):
            result = self.tracker.update(packet)
        if result.ok:
            recovered = self.fail > 0
            self.fail = 0
            self.last_motion = result.motion
            corners = self.smoother(result.corners)
            with self._timed("warp"):
                self.grid = self.backend.warp(packet, corners, self.rows, self.cols)
            if self.tracker.needs_points:
                self.tracker.replenish(packet, self.covered)
            jump = result.motion > 1.5 * mean_cell_pixels(result.corners, self.rows, self.cols)
            if recovered or jump:
                self.verify_pending = True           # check the labelling on the next SHARP frame
            if self.verify_pending and not packet.is_blurry:
                self.verify_pending = False
                self._verify_orientation(packet)
        else:
            self.fail += 1
            self._coast(packet)
        return result

    def _coast(self, packet: FramePacket) -> None:
        """The tracker failed on this frame: let the grid follow the PREDICTED pose, so the lines
        keep moving with the paper instead of staying behind."""
        pred = self.tracker.predicted_corners(max(1, self.tracker.miss))
        if pred is None or not self.rows or self.grid is None:
            return
        quad = pred.reshape(-1, 1, 2)
        h, w = packet.gray.shape[:2]
        if not cv2.isContourConvex(quad) or cv2.contourArea(quad) < 400 or not np.isfinite(pred).all() \
                or (np.abs(pred) > 4 * max(h, w)).any():
            return
        with self._timed("warp"):
            self.grid = self.backend.warp(packet, pred, self.rows, self.cols)
        self.smoother.value = pred.copy()
        # re-anchor the prediction on the picture itself (direct alignment, works on blurred frames):
        # the pose is then measured instead of guessed, so it cannot run away while the points are lost
        if self.sheet_small is not None and (self.grid.rows, self.grid.cols) == self.sheet_dims:
            self.align_score = self._alignment()
            if self.align_score >= self.cfg.ecc_accept_score and self._ecc_refine(packet, tracking_ok=False):
                return
            found = self._reanchor(packet, pred)
            if found is not None:
                self._apply_anchor(packet, found, tracking_ok=False)

    def _tracking_failed(self, packet: FramePacket, result) -> None:
        hard = result.reason in ("high_error", "bad_pose")
        due = self.fail >= self.cfg.relocalize_after and \
            (self.fail - self.cfg.relocalize_after) % max(1, self.cfg.relocalize_every) == 0
        if due or (hard and not packet.is_blurry):
            if self._relocalize(packet, self.tracker.predicted_corners(max(1, self.tracker.miss))):
                return
        if self.fail > self.cfg.grace + self.cfg.recover_tries:
            self._to_lost("no grid after tracking failed")

    # -- the same sheet again (after a fast move) -------------------------
    def _set_reference(self, grid: GridResult) -> None:
        """Remember how the locked sheet looks (rectified): used to check alignment and orientation."""
        self.sheet_dims = (grid.rows, grid.cols)
        self.sheet_ref16 = cv2.resize(grid.warped, (grid.cols * ORIENT_PX, grid.rows * ORIENT_PX),
                                      interpolation=cv2.INTER_AREA).astype(np.float32)
        self.sheet_small = _small(grid.warped, grid.rows, grid.cols)

    def _forget_sheet(self) -> None:
        """A different sheet: nothing of the old one may stay on the screen."""
        self.matches = self._empty_matches()
        self.signature = ""
        self.rotation = None
        self.last_good = None
        self.sheet_ref16 = self.sheet_small = self.sheet_dims = None
        if self.voter is not None:
            self.voter.reset()

    def _orientation_scores(self, packet: FramePacket, corners: np.ndarray):
        """[(score, grid)] for the 4 cyclic labellings of `corners` (index k = shifted by k corners).

        The score is the median per-cell correlation with the reference of the locked sheet, so a
        wrong labelling (the sheet seen turned by 90 or 180 degrees) scores clearly lower."""
        out = []
        for k in range(4):
            grid = self.backend.warp(packet, np.roll(corners, -k, axis=0), self.rows, self.cols)
            current = cv2.resize(grid.warped, (self.cols * ORIENT_PX, self.rows * ORIENT_PX),
                                 interpolation=cv2.INTER_AREA).astype(np.float32)
            out.append((_median_cell_ncc(self.sheet_ref16, current, self.rows, self.cols), grid))
        return out

    def _best_orientation(self, packet: FramePacket, corners: np.ndarray):
        """(score, grid) of the quad read with the labelling that matches the locked sheet best.
        The orientation of the sheet therefore never changes, whatever the rotation of the paper
        between the last good frame and now (the found words keep their cells)."""
        if self.sheet_ref16 is None:
            return None
        return max(self._orientation_scores(packet, corners), key=lambda t: t[0])

    def _verify_orientation(self, packet: FramePacket) -> None:
        """After the tracker found the paper again (or jumped) its labelling may be turned by 90/180
        degrees (Lucas-Kanade does not know which side is up). Check the 4 labellings against the
        letters of the locked sheet and relabel if another one fits clearly better."""
        if packet.is_blurry or self.sheet_ref16 is None or self.grid is None \
                or (self.grid.rows, self.grid.cols) != self.sheet_dims:
            return
        scores = self._orientation_scores(packet, self.grid.corners)
        k = max(range(4), key=lambda i: scores[i][0])
        if k != 0 and scores[k][0] >= self.cfg.relocalize_min_score and scores[k][0] > scores[0][0] + 0.08:
            if self._adopt(packet, scores[k][1]):
                self.relocalizations += 1

    def _relocalize(self, packet: FramePacket, hint) -> bool:
        """Find the grid again. The same sheet -> carry on tracking it (orientation kept, words kept).
        Several quads in a row that are not our sheet -> it is a new sheet. True if something changed."""
        found = self._detect(packet, hint, "relocalize")
        if found is None:
            return False
        if self.sheet_ref16 is None:
            self._acquire(packet, found, "grid found")
            return self.state is State.LOCK
        best = None
        if (found.rows, found.cols) in ((self.rows, self.cols), (self.cols, self.rows)):
            best = self._best_orientation(packet, found.corners)
        if packet.is_blurry and (best is None or best[0] < self.cfg.relocalize_min_score):
            return False                  # blurred letters never match: that says nothing about the sheet
        if best is not None and best[0] >= self.cfg.relocalize_min_score:
            self.new_votes = 0
            if not self._adopt(packet, best[1]):
                return False
            self.relocalizations += 1
            if self.state is State.LOST:
                self._go(State.TRACK if self.signature else State.LOCK, "same paper is back")
                self.since_refine = 0
            return True
        self.new_votes += 1
        if self.new_votes >= self.cfg.new_sheet_votes:
            self.new_votes = 0
            self._acquire(packet, found, "a different sheet")
            return self.state is State.LOCK
        return False

    def _adopt(self, packet: FramePacket, grid: GridResult) -> bool:
        """Continue with `grid` as the new pose of the same sheet."""
        if not self._restart_tracker(packet, grid):
            return False
        self.smoother.reset()
        self.smoother(grid.corners)
        self.fail = 0
        self.align_bad = 0
        self.suspect = 0
        self.lock_count = 0
        self.since_reverify = self.cfg.reverify_interval      # read again soon: is it still the same sheet?
        return True

    def _alignment(self) -> float:
        """1.0 = the rectified grid looks exactly like the reference; < 0.6 = shifted by a fraction of a cell."""
        g = self.grid
        if self.sheet_small is None or g is None or (g.rows, g.cols) != self.sheet_dims:
            return 1.0
        return _masked_ncc(self.sheet_small, _small(g.warped, g.rows, g.cols), self.covered, g.rows, g.cols)

    def _reanchor(self, packet: FramePacket, base: np.ndarray):
        """Search the sheet around the pose `base` by template matching in RECTIFIED space.

        The frame is rectified with the predicted pose on a canvas that is `anchor_margin_cells` bigger
        on every side, and the locked sheet (reference) is slid over it (normalised cross-correlation).
        The peak is the true position, even when the prediction is wrong by one or two letters, and
        the letters themselves make the peak unique. Works on blurred frames, needs no corners.
        Returns the corners in the frame, or None."""
        if self.sheet_small is None or self.sheet_dims is None:
            return None
        rows, cols = self.sheet_dims
        m = int(round(self.cfg.anchor_margin_cells))
        P = 4 * SMALL_PX                                   # work at 32 px per cell, then shrink
        rect = np.float32([[0, 0], [cols * P, 0], [cols * P, rows * P], [0, rows * P]])
        try:
            H_pred = cv2.getPerspectiveTransform(np.asarray(base, np.float32).reshape(4, 2), rect)
        except cv2.error:
            return None
        T = np.array([[1, 0, m * P], [0, 1, m * P], [0, 0, 1]], np.float64)
        H_ext = T @ H_pred
        size = ((cols + 2 * m) * P, (rows + 2 * m) * P)
        canvas = cv2.warpPerspective(packet.gray, H_ext, size, flags=cv2.INTER_LINEAR)
        canvas = cv2.resize(canvas, (size[0] // 4, size[1] // 4), interpolation=cv2.INTER_AREA)
        canvas = cv2.GaussianBlur(canvas.astype(np.float32), (3, 3), 0)
        result = cv2.matchTemplate(canvas, self.sheet_small, cv2.TM_CCOEFF_NORMED)
        _, best, _, loc = cv2.minMaxLoc(result)
        if best < self.cfg.anchor_min_score:
            return None
        if best < 0.5:                                    # a weak peak must be clearly unique
            hole = result.copy()
            r = int(1.5 * SMALL_PX)
            hole[max(0, loc[1] - r):loc[1] + r + 1, max(0, loc[0] - r):loc[0] + r + 1] = -1.0
            if best - float(hole.max()) < self.cfg.anchor_margin_peak:
                return None
        small_rect = np.float32([[0, 0], [cols * SMALL_PX, 0], [cols * SMALL_PX, rows * SMALL_PX],
                                 [0, rows * SMALL_PX]]) + np.float32(loc)
        corners = project(np.linalg.inv(H_ext), small_rect * 4.0)
        return corners.astype(np.float32) if np.isfinite(corners).all() else None

    def _apply_anchor(self, packet: FramePacket, corners: np.ndarray, tracking_ok: bool) -> bool:
        rows, cols = self.sheet_dims
        grid = self.backend.warp(packet, corners, rows, cols)
        score = _masked_ncc(self.sheet_small, _small(grid.warped, rows, cols), self.covered, rows, cols)
        if score < self.cfg.anchor_accept_score:
            return False
        if tracking_ok:
            if not self.tracker.correct_pose(corners):
                return False
        else:
            self.tracker.adopt_pose(corners, packet.gray)
            self.fail = 0
        self.smoother.value = np.asarray(corners, np.float32).copy()
        self.grid = grid
        self.align_score = score
        self.align_bad = 0
        self.anchor_corrections += 1
        return True

    def _ecc_refine(self, packet: FramePacket, tracking_ok: bool = True) -> bool:
        """Direct image alignment (ECC, a classical method) of the rectified grid with the reference.

        It uses every pixel of the grid, so it still works on a motion-blurred frame where corner
        tracking and grid detection fail. The small residual shift it finds corrects the pose."""
        g = self.grid
        rows, cols = g.rows, g.cols
        current = _small(g.warped, rows, cols)
        mask = None
        if self.covered:
            mask = np.full(current.shape, 255, np.uint8)
            for r, c in self.covered:
                if 0 <= r < rows and 0 <= c < cols:
                    mask[r * SMALL_PX:(r + 1) * SMALL_PX, c * SMALL_PX:(c + 1) * SMALL_PX] = 0
        warp = np.eye(3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-5)
        try:
            _, warp = cv2.findTransformECC(self.sheet_small, current, warp, cv2.MOTION_HOMOGRAPHY,
                                           criteria, mask, 5)
        except cv2.error:
            return False
        rect = np.float32([[0, 0], [cols * SMALL_PX, 0], [cols * SMALL_PX, rows * SMALL_PX], [0, rows * SMALL_PX]])
        small_corners = project(warp, rect)
        if not np.isfinite(small_corners).all():
            return False
        if float(np.linalg.norm(small_corners - rect, axis=1).max()) / SMALL_PX > 0.7:   # > 0.7 cell: not a small residual
            return False
        corners = project(g.H_inv, small_corners * (CELL_SIZE / SMALL_PX))
        better = self.backend.warp(packet, corners, rows, cols)
        before = self.align_score
        after = _masked_ncc(self.sheet_small, _small(better.warped, rows, cols), self.covered, rows, cols)
        if after < before + 0.02 or after < self.cfg.ecc_accept_score:
            return False
        if tracking_ok:
            if not self.tracker.correct_pose(corners):
                return False                   # no points to follow: change nothing
        else:                                  # the tracker lost its points: restart it from this pose
            self.tracker.adopt_pose(corners, packet.gray)
            self.fail = 0
        self.smoother.value = np.asarray(corners, np.float32).copy()
        self.grid = better
        self.align_score = after
        self.ecc_corrections += 1
        return True

    def _check_alignment(self, packet: FramePacket) -> None:
        """Lucas-Kanade can lock on the NEXT letter of a repetitive grid after a fast move: the tracker
        is happy but the lines are one cell off. Compare with the reference and correct at once."""
        with self._timed("align"):
            self.align_score = self._alignment()
            if self.align_score < self.cfg.ecc_below and self.sheet_small is not None and self.grid is not None \
                    and (self.grid.rows, self.grid.cols) == self.sheet_dims:
                self._ecc_refine(packet)
            if self.align_score < self.cfg.align_min_score and self.sheet_small is not None \
                    and self.grid is not None and (self.grid.rows, self.grid.cols) == self.sheet_dims:
                found = self._reanchor(packet, self.grid.corners)
                if found is not None:
                    self._apply_anchor(packet, found, tracking_ok=True)
        if self.align_score >= self.cfg.align_min_score:
            self.align_bad = 0
            return
        self.align_bad += 1
        if self.align_bad < self.cfg.align_bad_frames or \
                (self.align_bad - self.cfg.align_bad_frames) % max(1, self.cfg.relocalize_every):
            return
        found = self._detect(packet, self.grid.corners, "realign")
        if found is None or (found.rows, found.cols) not in ((self.rows, self.cols), (self.cols, self.rows)):
            return
        best = self._best_orientation(packet, found.corners)
        if best is None or best[0] < self.cfg.relocalize_min_score:
            return
        shift = float(np.linalg.norm(best[1].corners - self.grid.corners, axis=1).mean())
        if shift < 0.1 * mean_cell_pixels(self.grid.corners, self.rows, self.cols):
            self.align_bad = 0                    # false alarm (a hand, a shadow): the pose was right
            return
        if self._adopt(packet, best[1]):
            self.relocalizations += 1

    def _restart_tracker(self, packet: FramePacket, grid: GridResult) -> bool:
        fresh = PaperTracker()
        if fresh.init(packet, grid) < fresh.min_points:
            return False                          # keep the old tracker: it may still recover
        fresh.velocity = (self.tracker.velocity * 0.5).astype(np.float32)
        self.tracker = fresh
        self.grid = grid
        self.fail = 0
        return True

    def _acquire(self, packet: FramePacket, grid: GridResult, why: str) -> None:
        # [FIX] reject bad quads (title/margin/blank) before locking on them
        if not self._looks_like_grid(grid):
            self.tracker.reset()
            return
        if self.tracker.init(packet, grid) < self.tracker.min_points:
            self.tracker.reset()
            return
        self._forget_sheet()                     # a (new) sheet: no word of an earlier one may stay
        self.alt_size, self.alt_count = None, 0
        self.lock_checks = 0
        if self._researching:
            self._researching = False                     # this is the second look: do not repeat it forever
        else:
            self.research_used = False
        self.rows, self.cols = grid.rows, grid.cols
        self.grid = grid
        self.epoch += 1
        self.job = None
        self.smoother.reset()
        self.smoother(grid.corners)
        self.occlusion.reset()
        self.covered = set()
        self.fail = 0
        self.lock_count = 0
        self.align_bad = 0
        self.new_votes = 0
        self._set_reference(grid)
        self._go(State.LOCK, why)

    def _to_lost(self, why: str) -> None:
        pred = self.tracker.predicted_corners(max(1, self.tracker.miss)) if self.tracker.active else None
        self.coast_corners = pred
        self.coast_vel = (self.tracker.velocity * VEL_DECAY).astype(np.float32)
        self.tracker.reset()
        self.grid = None
        self.covered = set()
        self.lost_frames = 0
        self._go(State.LOST, why)

    # -- SEARCH ---------------------------------------------------------
    def _search(self, packet: FramePacket) -> None:
        self.grid = None
        if self.cfg.search_every > 1 and self.frame_no % self.cfg.search_every:
            return
        found = self._detect(packet, None, "search")
        if found is not None:
            self._acquire(packet, found, "grid found")

    # -- LOCK -----------------------------------------------------------
    def _lock(self, packet: FramePacket) -> None:
        result = self._follow(packet)
        if not result.ok:
            self.lock_count = 0
            self._tracking_failed(packet, result)
            return
        self._check_alignment(packet)
        steady = result.motion < max(1.5, self.cfg.lock_motion_fraction * grid_diagonal(result.corners))
        sharp = (not packet.is_blurry) or self.in_state >= self.cfg.blur_patience     # a phone stream may look blurred all the time
        self.lock_count = self.lock_count + 1 if (steady and sharp and self.align_bad == 0) else 0
        if self.lock_count >= self.cfg.lock_frames:
            self._refine(packet)
            if self.lock_count == 0:                   # another grid size was adopted: lock on it first
                return
            if self.alt_size is not None and self.lock_checks < self.cfg.lock_size_checks:
                self.lock_checks += 1                  # the refinement saw another size: look again (a few times only)
                self.lock_count = self.cfg.lock_frames - 1
                return
            self.alt_size, self.alt_count, self.lock_checks = None, 0, 0
            self._start_read("paper is steady")

    def _size_disagrees(self, packet: FramePacket, found: GridResult) -> None:
        """A full detection found another grid size. Adopt it when it is seen `size_votes` times in a row."""
        size = (found.rows, found.cols)
        self.alt_count = self.alt_count + 1 if self.alt_size == size else 1
        self.alt_size = size
        needed = self.cfg.size_votes + (1 if self.state is State.TRACK else 0)
        if self.alt_count >= needed:
            self.alt_size, self.alt_count = None, 0
            self._acquire(packet, found, "grid size changed")

    def _refine(self, packet: FramePacket) -> bool:
        found = self._detect(packet, self.grid.corners, "refine")
        if found is None:
            return False
        if (found.rows, found.cols) != (self.rows, self.cols):
            self._size_disagrees(packet, found)
            return False
        self.alt_size, self.alt_count = None, 0
        shift = float(np.linalg.norm(found.corners - self.grid.corners, axis=1).mean())
        if shift > self.cfg.refine_max_shift_cells * mean_cell_pixels(self.grid.corners, self.rows, self.cols):
            return False
        if not self._restart_tracker(packet, found):
            return False
        self.smoother(found.corners)
        self.since_refine = 0
        return True

    # -- reading (background) ---------------------------------------------
    def _submit_read(self, purpose: str) -> None:
        grid, rotation, words, backend = self.grid, self.rotation, list(self.words), self.backend

        def work():
            used = rotation
            if used is None and backend.detect_rotation is not None:
                used = int(backend.detect_rotation(grid, words))
            used = used or 0
            return used, backend.read_grid(grid, used)

        self.job = ReadJob(work, self.epoch, self.covered, purpose, self.cfg.async_reading)

    def _collect_read(self):
        job = self.job
        if job is None or not job.done:
            return None
        self.job = None
        if job.epoch != self.epoch:
            return None
        rotation, reading = job.result()
        return job, rotation, reading

    def _voted(self):
        if getattr(self.voter, "shape", True) is None:
            return None
        return self.voter.result()

    # -- READ -----------------------------------------------------------
    def _start_read(self, why: str) -> None:
        if self.grid is not None:
            self._set_reference(self.grid)           # steady and sharp now: the best reference
        self.read_frames = 0
        self.read_attempts = 0
        self.rotation = None
        self.job = None
        self._go(State.READ, why)

    def _read(self, packet: FramePacket) -> None:
        result = self._follow(packet)
        if not result.ok:
            self._tracking_failed(packet, result)
            return
        with self._timed("occlusion"):
            self.covered = self.occlusion.update(self.grid, packet.is_blurry)
        self._check_alignment(packet)
        if self.state is not State.READ:
            return

        if not self.backend.has_reader:
            self._go(State.TRACK, "no reader yet")
            self.since_refine = self.since_reverify = 0
            return

        with self._timed("read"):
            done = self._collect_read()
        if done is not None:
            _, rotation, reading = done
            self.rotation = rotation
            if self.voter.is_new_sheet(reading):
                self.voter.reset()
                self.read_frames = 0
                self.matches = self._empty_matches()
                self.occlusion.reset()
                self.covered = set()
            self.voter.add(reading, done[0].covered)
            self.read_frames += 1
            if self.read_frames >= self.cfg.read_min_frames:
                self._finish_read("letters voted")
                return
        if self.in_state >= self.cfg.read_max_frames:
            self._finish_read("timeout")
            return
        sharp = (not packet.is_blurry) or self.in_state >= self.cfg.blur_patience
        free = self.occlusion.ratio <= self.cfg.read_max_covered or self.in_state >= self.cfg.covered_patience
        if self.job is None and sharp and free and self._may_read() and self.align_bad == 0:
            with self._timed("read"):
                self._submit_read("read")

    def _finish_read(self, why: str) -> None:
        voted = self._voted()
        if voted is not None:
            self.matches = self._search_matches(voted)
            self.signature = letters_signature(voted)
            if any(m.found for m in self.matches) and self.grid is not None:
                self.last_good = (self.grid, list(self.matches), set(self.covered))
            nothing_found = not any(m.found for m in self.matches)
            if nothing_found and self.read_attempts < self.cfg.read_retries and why != "timeout":
                self.read_attempts += 1
                self.read_frames = 0                    # read again and keep the votes (cheap: ~0.6 s)
                if self.read_attempts >= self.cfg.read_retries:
                    self.rotation = None                # last try: maybe the rotation was wrong (slow: ~3 s)
                    self.voter.reset()
                return
            if self.cfg.research_when_empty and nothing_found and not self.research_used and why != "timeout":
                self.research_used = True              # probably a wrong grid (size): detect it again, once
                self._researching = True
                self.tracker.reset()
                self.grid = None
                self.covered = set()
                self.voter.reset()
                self._go(State.SEARCH, "no word found: look for the grid again")
                return
        self.since_refine = 0
        self.since_reverify = max(0, self.cfg.reverify_interval - self.cfg.second_read_after)
        self.suspect = 0
        self._go(State.TRACK, why)

    # -- TRACK ----------------------------------------------------------
    def _track(self, packet: FramePacket) -> None:
        self.since_refine += 1
        self.since_reverify += 1
        result = self._follow(packet)
        if not result.ok:
            self._tracking_failed(packet, result)
            return
        with self._timed("occlusion"):
            self.covered = self.occlusion.update(self.grid, packet.is_blurry)
        self._check_alignment(packet)
        if self.state is not State.TRACK:
            return

        if any(m.found for m in self.matches) and self.grid is not None and self.fail == 0:
            self.last_good = (self.grid, list(self.matches), set(self.covered))

        self.suspect = self.suspect + 1 if self.occlusion.suspect_alignment else 0
        if self.suspect >= self.cfg.suspect_frames:
            self.suspect = 0
            self._recover_after_suspect(packet)
            return

        sharp = not packet.is_blurry
        if sharp and self.since_refine >= self.cfg.refine_interval \
                and self.occlusion.ratio <= self.cfg.refine_max_covered:
            self._refine(packet)
            self.since_refine = 0
        if self.backend.has_reader:
            with self._timed("read"):
                self._reverify(sharp and self._may_read())

    def _recover_after_suspect(self, packet: FramePacket) -> None:
        """Most cells changed for a long time: another sheet in the same place, or a wrong pose."""
        if self._relocalize(packet, self.grid.corners):
            self.occlusion.reset()
            return
        # the quad looks like our sheet but its letters changed: read again to be sure
        self.since_reverify = self.cfg.reverify_interval

    def _reverify(self, sharp: bool) -> None:
        done = self._collect_read()
        if done is not None:
            job, _, reading = done
            if self.voter.is_new_sheet(reading):
                self.voter.reset()
                self.matches = self._empty_matches()
                self.signature = ""
                self.occlusion.reset()              # the reference of the old sheet is useless now
                self.covered = set()
                self._start_read("new sheet")
                return
            self.voter.add(reading, job.covered)
            voted = self._voted()
            signature = letters_signature(voted)
            if voted is not None and signature != self.signature:
                self.matches = self._search_matches(voted)
                self.signature = signature
                if any(m.found for m in self.matches) and self.grid is not None:
                    self.last_good = (self.grid, list(self.matches), set(self.covered))
        letters_changed = self.occlusion.content_changed >= self.cfg.content_changed_fraction
        if letters_changed:                       # the letters under the grid look different: read at once
            self.since_reverify = max(self.since_reverify, self.cfg.reverify_interval)
        if (self.job is None and sharp and self.since_reverify >= self.cfg.reverify_interval
                and (self.occlusion.ratio <= self.cfg.reverify_max_covered or letters_changed)
                and self.align_bad == 0):
            self.since_reverify = 0
            self._submit_read("verify")

    # -- LOST -----------------------------------------------------------
    def _lost(self, packet: FramePacket) -> None:
        self.grid = None
        if self.sheet_ref16 is not None:
            hint = self.coast_corners
            if self._relocalize(packet, hint):         # the same sheet is back (or a new one)
                return
        else:
            found = self._detect(packet, None, "lost")
            if found is not None:
                self._acquire(packet, found, "paper is back")
                return
        self.lost_frames += 1
        # [dynamic] while the overlay is still shown, let it keep moving with the paper and slow down
        if self.last_good is not None and self.coast_corners is not None \
                and self.lost_frames <= self.cfg.lost_overlay_frames and self.rows:
            self.coast_corners = (self.coast_corners + self.coast_vel).astype(np.float32)
            self.coast_vel = (self.coast_vel * 0.8).astype(np.float32)
            quad = self.coast_corners.reshape(-1, 1, 2)
            if np.isfinite(self.coast_corners).all() and cv2.isContourConvex(quad) and cv2.contourArea(quad) > 400:
                g = self.backend.warp(packet, self.coast_corners, self.rows, self.cols)
                self.last_good = (g, self.last_good[1], self.last_good[2])
        if self.lost_frames >= self.cfg.lost_hold:
            self.matches = self._empty_matches()
            self.signature = ""
            self.last_good = None        # [FIX] clear held overlay when paper is truly gone
            self.sheet_ref16 = self.sheet_small = self.sheet_dims = None
            self._go(State.SEARCH, "paper not found")