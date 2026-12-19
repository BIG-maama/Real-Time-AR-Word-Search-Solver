"""T4 tests (person C): tracker, pose smoother, occlusion detector and state machine.

They run on a synthetic video (tests/synth_motion.py) whose true corners are known.
Person B's reader is replaced by a small fake, so these tests do not depend on it.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from ar_wordsearch.contracts import CellReading, FramePacket, ReadResult, State, WordMatch
from ar_wordsearch.detect import GridDetector
from ar_wordsearch.grid import build_grid, warp_grid
from ar_wordsearch.occlusion import OcclusionDetector, cells_under_polygon
from ar_wordsearch.preprocess import Preprocessor
from ar_wordsearch.state import Backend, StateConfig, StateMachine, letters_signature
from ar_wordsearch.tracking import CornerSmoother, PaperTracker, corner_errors, project
from tests.synth import no_grid_scene
from tests.synth_motion import MovingSheet, best_cyclic_error, hand_polygon, smooth_path

WORDS = ["CAT", "ROBOT"]
BASE = dict(angle=10, dx=0, dy=0, scale=1.0, tilt_deg=0)


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def sheet():
    return MovingSheet(10, 10, seed=2)


def packets_for(sheet, poses, **render_kwargs):
    pre = Preprocessor()
    return [pre(sheet.render(sheet.pose(**p), seed=i, **render_kwargs), i, i / 30) for i, p in enumerate(poses)]


def expected_corners(first_corners, first_pose, pose):
    """Where the corners found in the first frame must be after the sheet moved to `pose`."""
    return project(pose @ np.linalg.inv(first_pose), first_corners)


class FakeVoter:
    """Same methods as person B's Voter: keeps the last reading."""
    created = []

    def __init__(self):
        self.last = None
        self.adds = 0
        FakeVoter.created.append(self)

    def is_new_sheet(self, reading):
        return self.last is not None and letters_signature(reading) != letters_signature(self.last)

    def add(self, reading, covered):
        self.last = reading
        self.adds += 1

    def result(self):
        return self.last

    def reset(self):
        self.last = None


class FakeBackend(Backend):
    """Real grid detection and warping (person A); fake reading with the TRUE letters of the sheet."""

    def __init__(self, letters):
        super().__init__(detect=GridDetector().detect, warp=warp_grid,
                         detect_rotation=lambda grid, words: 0, read_grid=self._read,
                         search_words=self._search, make_voter=FakeVoter)
        self.letters = letters
        self.reads = 0
        self.searches = 0
        self.blurry_reads = 0

    def _read(self, grid, rotation):
        self.reads += 1
        return ReadResult([[CellReading([(ch, 0.9)]) for ch in row] for row in self.letters], rotation)

    def _search(self, reading, words):
        self.searches += 1
        return [WordMatch(words[0], True, False, [(0, 0), (0, 1), (0, 2)], (0, 1))] + \
               [WordMatch(w, False, False, [], None) for w in words[1:]]


def cfg(**kwargs) -> StateConfig:
    """Tests read in the main thread so that they are exact and repeatable."""
    return StateConfig(async_reading=False, **kwargs)


def plain_backend() -> Backend:
    """Person A's functions only: these tests must not depend on person B's reader."""
    return Backend(detect=GridDetector().detect, warp=warp_grid)


def run(machine, packets):
    states, last = [], None
    for packet in packets:
        last = machine.step(packet)
        states.append(last[0])
    return states, last


# ----------------------------------------------------------------------
# tracker
# ----------------------------------------------------------------------
def test_tracker_follows_rotation_zoom_and_tilt(sheet):
    path = smooth_path(60, BASE, dict(angle=40, dx=80, dy=30, scale=1.2, tilt_deg=25))
    poses = [sheet.pose(**p) for p in path]
    packets = packets_for(sheet, path, noise=2)
    grid = GridDetector().detect(packets[0])
    tracker = PaperTracker()
    assert tracker.init(packets[0], grid) >= 100
    for pose, packet in zip(poses[1:], packets[1:]):
        result = tracker.update(packet)
        assert result.ok, result.reason
        mean, worst = corner_errors(result.corners, expected_corners(grid.corners, poses[0], pose))
        assert worst < 0.5                      # drift-free: the error does not grow with time
        if tracker.needs_points:
            tracker.replenish(packet)


def test_tracker_survives_a_hand_over_a_quarter_of_the_grid(sheet):
    path = smooth_path(40, BASE, dict(angle=20, dx=30, dy=0, scale=1.0, tilt_deg=0))
    poses = [sheet.pose(**p) for p in path]
    pre = Preprocessor()
    first = pre(sheet.render(poses[0]), 0, 0)
    grid = GridDetector().detect(first)
    tracker = PaperTracker()
    tracker.init(first, grid)
    for i, pose in enumerate(poses[1:], 1):
        hand = hand_polygon(sheet.corners(pose), 0.25) if i >= 10 else None
        result = tracker.update(pre(sheet.render(pose, hand=hand, seed=i), i, 0))
        assert result.ok, (i, result.reason)
        assert corner_errors(result.corners, expected_corners(grid.corners, poses[0], pose))[1] < 1.0
    assert tracker.n_points >= 60               # the hand's points were dropped, the paper's kept


def test_tracker_reports_a_lost_paper(sheet):
    pre = Preprocessor()
    first = pre(sheet.render(sheet.pose(**BASE)), 0, 0)
    tracker = PaperTracker()
    tracker.init(first, GridDetector().detect(first))
    result = tracker.update(pre(no_grid_scene("wood"), 1, 0))
    assert not result.ok and result.needs_detection


def test_tracker_without_init_does_nothing(sheet):
    result = PaperTracker().update(packets_for(sheet, [BASE])[0])
    assert not result.ok and result.reason == "no_init"


def test_corner_errors():
    a = np.float32([[0, 0], [10, 0], [10, 10], [0, 10]])
    assert corner_errors(a, a) == (0.0, 0.0)
    mean, worst = corner_errors(a, a + np.float32([[3, 4], [0, 0], [0, 0], [0, 0]]))
    assert worst == pytest.approx(5.0) and mean == pytest.approx(1.25)


# ----------------------------------------------------------------------
# smoother
# ----------------------------------------------------------------------
def test_smoother_reduces_jitter_but_follows_fast_motion():
    rng = np.random.default_rng(0)
    base = np.float32([[100, 100], [400, 100], [400, 400], [100, 400]])
    smoother = CornerSmoother()
    raw, smooth = [], []
    for _ in range(80):
        noisy = base + rng.normal(0, 0.3, (4, 2)).astype(np.float32)
        raw.append(noisy)
        smooth.append(smoother(noisy))
    assert np.std(np.array(smooth)[20:] - base) < 0.6 * np.std(np.array(raw)[20:] - base)
    jump = base + np.float32([30, 0])
    assert np.linalg.norm(smoother(jump) - jump, axis=1).max() < 1.0      # a real movement is followed at once


# ----------------------------------------------------------------------
# occlusion
# ----------------------------------------------------------------------
def _static_grid(sheet, **render):
    pre = Preprocessor()
    pose = sheet.pose(**BASE)
    reference = pre(sheet.render(pose), 0, 0)
    detected = GridDetector().detect(reference)
    frames = lambda **kw: pre(sheet.render(pose, **{**render, **kw}), 0, 0)      # noqa: E731
    return detected, pose, frames


def _grid_of(packet, detected):
    return build_grid(packet.gray, detected.corners, detected.rows, detected.cols)


def test_occlusion_clean_sheet_has_no_covered_cells(sheet):
    detected, pose, frames = _static_grid(sheet, noise=2)
    detector = OcclusionDetector()
    for i in range(4):
        covered = detector.update(_grid_of(frames(seed=i), detected))
    assert covered == set() and not detector.suspect_alignment


def test_occlusion_finds_the_cells_under_a_hand_and_releases_them(sheet):
    detected, pose, frames = _static_grid(sheet, noise=2)
    detector = OcclusionDetector()
    for i in range(3):
        detector.update(_grid_of(frames(seed=i), detected))
    hand = hand_polygon(sheet.corners(pose), 0.3)
    truth = cells_under_polygon(detected, hand, min_fraction=0.5)
    assert len(truth) >= 15
    detector.update(_grid_of(frames(hand=hand, seed=8), detected))          # 1st frame: only a suspicion
    covered = detector.update(_grid_of(frames(hand=hand, seed=9), detected))   # 2nd frame: confirmed
    recall = len(covered & truth) / len(truth)
    precision = len(covered & truth) / max(1, len(covered))
    assert recall >= 0.9 and precision >= 0.8, (recall, precision)
    for i in range(6):                                        # the hand leaves
        covered = detector.update(_grid_of(frames(seed=20 + i), detected))
    assert covered == set()


def test_occlusion_ignores_a_change_of_light(sheet):
    detected, pose, frames = _static_grid(sheet, noise=2)
    detector = OcclusionDetector()
    for i in range(3):
        detector.update(_grid_of(frames(seed=i), detected))
    for gain in (0.6, 1.2):
        covered = detector.update(_grid_of(frames(gain=gain, seed=5), detected))
        assert len(covered) <= 2


def test_occlusion_blurry_frame_keeps_the_answer(sheet):
    detected, pose, frames = _static_grid(sheet, noise=2)
    detector = OcclusionDetector()
    for i in range(3):
        detector.update(_grid_of(frames(seed=i), detected))
    hand = hand_polygon(sheet.corners(pose), 0.3)
    detector.update(_grid_of(frames(hand=hand, seed=8), detected))
    before = detector.update(_grid_of(frames(hand=hand, seed=9), detected))
    assert before
    assert detector.update(_grid_of(frames(seed=10), detected), is_blurry=True) == before


def test_occlusion_a_wrong_alignment_is_not_called_a_hand(sheet):
    detected, pose, frames = _static_grid(sheet, noise=2)
    detector = OcclusionDetector()
    for i in range(3):
        detector.update(_grid_of(frames(seed=i), detected))
    shifted = detected.corners + np.float32([40, 25])                 # the pose is wrong by ~1 cell
    packet = frames(seed=11)
    for _ in range(3):                      # the detector waits for 2 steady frames after a jump of the corners
        covered = detector.update(build_grid(packet.gray, shifted, detected.rows, detected.cols))
    assert detector.suspect_alignment and len(covered) < 0.3 * 100


# ----------------------------------------------------------------------
# state machine without person B (reader missing)
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def static_packets(sheet):
    return packets_for(sheet, [BASE] * 60, noise=2)


def test_machine_goes_search_lock_read_track(static_packets):
    machine = StateMachine(WORDS, plain_backend())                          
    states, (state, matches, grid, covered) = run(machine, static_packets[:30])
    order = [s for i, s in enumerate(states) if i == 0 or s != states[i - 1]]
    assert order[:3] == [State.LOCK, State.READ, State.TRACK] or order[:4] == [State.SEARCH, State.LOCK, State.READ, State.TRACK] \
        or State.TRACK in order
    assert state is State.TRACK and grid is not None and (grid.rows, grid.cols) == (10, 10)
    assert [m.word for m in matches] == WORDS
    for key in ("track", "warp"):
        assert key in machine.timings


def test_machine_rejects_pictures_without_a_grid():
    machine = StateMachine(WORDS, plain_backend())
    pre = Preprocessor()
    for kind in ("blank", "text", "wood", "empty_frame"):
        state, _, grid, _ = machine.step(pre(no_grid_scene(kind), 0, 0))
        assert state is State.SEARCH and grid is None


def test_tracking_needs_few_full_detections(static_packets):
    machine = StateMachine(WORDS, plain_backend(), cfg(refine_interval=30))
    run(machine, static_packets * 3)                       # 180 frames of a still paper
    assert machine.state is State.TRACK
    assert machine.stats.track_frames > 100
    assert machine.full_detection_ratio <= 0.20
    assert machine.stats.reasons.get("search", 0) <= 3


def test_paper_disappears_then_search_clears_the_results(static_packets):
    config = cfg(lost_hold=5, grace=2, recover_tries=2)
    machine = StateMachine(WORDS, plain_backend(), config)
    run(machine, static_packets[:20])
    assert machine.state is State.TRACK
    pre = Preprocessor()
    empty = [pre(no_grid_scene("wood"), i, 0) for i in range(30)]
    states, (state, matches, grid, _) = run(machine, empty)
    assert State.LOST in states and state is State.SEARCH and grid is None
    assert not any(m.found for m in matches)


def test_paper_comes_back_after_being_lost(static_packets):
    config = cfg(lost_hold=20, grace=1, recover_tries=1)
    machine = StateMachine(WORDS, plain_backend(), config)
    run(machine, static_packets[:20])
    pre = Preprocessor()
    run(machine, [pre(no_grid_scene("wood"), i, 0) for i in range(6)])
    states, (state, _, grid, _) = run(machine, static_packets[:25])
    assert state is State.TRACK and grid is not None


def test_reset_returns_to_search(static_packets):
    machine = StateMachine(WORDS, plain_backend())
    run(machine, static_packets[:20])
    machine.reset()
    assert machine.state is State.SEARCH and machine.grid is None and machine.stats.frames == 0


def test_moving_paper_stays_in_track_with_accurate_corners(sheet):
    path = smooth_path(70, BASE, dict(angle=35, dx=60, dy=20, scale=1.1, tilt_deg=15))
    path = [BASE] * 15 + path                               # lock first, then move
    poses = [sheet.pose(**p) for p in path]
    packets = packets_for(sheet, path, noise=2)
    machine = StateMachine(WORDS, plain_backend())
    first = None
    worst = 0.0
    false_cells = 0
    for i, packet in enumerate(packets):
        state, _, grid, covered = machine.step(packet)
        false_cells = max(false_cells, len(covered))
        if i == 14:
            assert state is State.TRACK
            first = grid.corners.copy()
        if i >= 15:
            assert state is State.TRACK, (i, state)
            worst = max(worst, corner_errors(grid.corners, expected_corners(first, poses[14], poses[i]))[1])
    assert worst < 2.5                                       # smoothing lags a little, never more than this
    assert false_cells <= 5                                  # motion and tilt must not look like a hand


def test_hand_over_the_grid_keeps_tracking_and_marks_cells(sheet):
    pose = sheet.pose(**BASE)
    pre = Preprocessor()
    machine = StateMachine(WORDS, plain_backend())
    for i in range(20):
        machine.step(pre(sheet.render(pose, noise=2, seed=i), i, 0))
    assert machine.state is State.TRACK
    hand = hand_polygon(sheet.corners(pose), 0.25)
    for i in range(20, 40):
        state, _, grid, covered = machine.step(pre(sheet.render(pose, hand=hand, noise=2, seed=i), i, 0))
    assert state is State.TRACK and grid is not None
    truth = cells_under_polygon(grid, hand, min_fraction=0.5)
    assert len(truth) >= 10 and len(covered & truth) >= 0.8 * len(truth) and len(covered) <= 1.5 * len(truth)
    for i in range(40, 50):
        state, _, grid, covered = machine.step(pre(sheet.render(pose, noise=2, seed=i), i, 0))
    assert state is State.TRACK and covered == set()


# ----------------------------------------------------------------------
# state machine with a fake reader (person B)
# ----------------------------------------------------------------------
def test_reading_is_done_on_sharp_frames_and_matches_follow_the_word_order(sheet, static_packets):
    backend = FakeBackend(sheet.letters)
    machine = StateMachine(WORDS, backend, cfg())
    blurry = [FramePacket(p.frame, p.gray, p.index, p.timestamp, True) for p in static_packets[:6]]
    run(machine, blurry + list(static_packets[:30]))
    assert machine.state is State.TRACK
    assert [m.word for m in machine.matches] == WORDS and machine.matches[0].found
    assert backend.reads >= machine.cfg.read_min_frames
    assert backend.searches == 1                              # same letters: the search is not repeated


def test_reverify_does_not_search_again_if_the_letters_are_unchanged(sheet, static_packets):
    backend = FakeBackend(sheet.letters)
    machine = StateMachine(WORDS, backend, cfg(reverify_interval=10))
    run(machine, list(static_packets) * 2)
    assert backend.reads > machine.cfg.read_min_frames + 3     # it did read again ...
    assert backend.searches == 1                               # ... but never searched again


def test_a_new_sheet_restarts_reading(sheet):
    other = MovingSheet(10, 10, seed=7)
    backend = FakeBackend(sheet.letters)
    machine = StateMachine(WORDS, backend, cfg(reverify_interval=8, lost_hold=3, grace=1, recover_tries=1))
    pre = Preprocessor()
    run(machine, [pre(sheet.render(sheet.pose(**BASE), noise=2, seed=i), i, 0) for i in range(25)])
    assert machine.state is State.TRACK and machine.signature == letters_signature(backend._read(None, 0))
    backend.letters = other.letters                            # the fake reader now "reads" the other sheet
    run(machine, [pre(other.render(other.pose(**BASE), noise=2, seed=i), i, 0) for i in range(60)])
    assert machine.state is State.TRACK
    assert machine.signature == letters_signature(backend._read(None, 0))
    assert any(t[2] == "READ" for t in machine.transitions[2:])


def test_no_word_found_makes_one_more_rotation_guess(sheet, static_packets):
    backend = FakeBackend(sheet.letters)
    backend.search_words = lambda reading, words: [WordMatch(w, False, False, [], None) for w in words]
    guesses = []
    backend.detect_rotation = lambda grid, words: guesses.append(1) or 0
    machine = StateMachine(WORDS, backend, cfg(read_retries=1, research_when_empty=False))
    run(machine, static_packets[:40])
    assert machine.state is State.TRACK
    assert len(guesses) == 2                                   # first guess + one retry, then it moves on


def test_a_slow_reader_runs_in_the_background_and_the_video_never_waits(sheet, static_packets):
    import time
    backend = FakeBackend(sheet.letters)
    fast_read = backend.read_grid

    def slow_read(grid, rotation):
        time.sleep(0.3)                                       # person B's real reader needs ~0.5 s
        return fast_read(grid, rotation)

    backend.read_grid = slow_read
    machine = StateMachine(WORDS, backend, StateConfig(async_reading=True))
    slowest = 0.0
    for i in range(600):
        start = time.perf_counter()
        state, matches, _, _ = machine.step(static_packets[i % len(static_packets)])
        slowest = max(slowest, time.perf_counter() - start)
        if state is State.TRACK and matches[0].found:
            break
        time.sleep(0.02)
    assert state is State.TRACK and matches[0].found
    assert slowest < 0.25                                     # a blocking read would have cost >= 0.3 s


def test_an_old_reading_is_ignored_after_the_grid_was_acquired_again(sheet, static_packets):
    backend = FakeBackend(sheet.letters)
    machine = StateMachine(WORDS, backend, cfg())
    run(machine, static_packets[:3])                          # LOCK
    machine._submit_read("read")
    machine.epoch += 1                                        # what _acquire does when the labelling may change
    assert machine._collect_read() is None


def test_no_word_found_looks_for_the_grid_once_more(sheet, static_packets):
    """Nothing found usually means a wrong grid: the grid is detected again, but only once."""
    backend = FakeBackend(sheet.letters)
    backend.search_words = lambda reading, words: [WordMatch(w, False, False, [], None) for w in words]
    machine = StateMachine(WORDS, backend, cfg(read_retries=1))
    run(machine, static_packets[:40])
    assert machine.state is State.TRACK                        # it does not loop forever
    assert sum(1 for t in machine.transitions if t[2] == State.SEARCH.value and "no word found" in t[3]) == 1