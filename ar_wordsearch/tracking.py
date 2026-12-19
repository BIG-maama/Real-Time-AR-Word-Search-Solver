"""T4 - follow the paper between full detections (person C).

Modified version:
- larger LK window / pyramid for 12-15 FPS and faster motion
- more tolerant RANSAC/error thresholds
- ORB feature fallback against the reference grid when LK fails (T4 requirement)
- MOTION PREDICTION: the corner velocity is estimated and used as the starting guess of
  Lucas-Kanade (OPTFLOW_USE_INITIAL_FLOW), so a sheet that moves faster than one cell
  per frame is still followed instead of snapping to the neighbouring letters
- the tracker can "coast" (predicted corners) while it is failing, so the overlay keeps
  following the paper instead of staying where the paper was
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .contracts import CELL_SIZE, Covered, GridResult

LK_PARAMS = dict(
    # [FIX] larger window and pyramid for low-FPS / hand motion
    winSize=(31, 31),
    maxLevel=4,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
)
VEL_DECAY = 0.9          # a missing/failed frame keeps moving with 90 % of the last velocity
VEL_BLEND = 0.7          # new velocity = 70 % measured + 30 % old (reacts quickly to speed changes)
LK_REGISTER = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01),
    flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
)


# ----------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------
def paper_rectangle(rows: int, cols: int) -> np.ndarray:
    w, h = cols * CELL_SIZE, rows * CELL_SIZE
    return np.float32([[0, 0], [w, 0], [w, h], [0, h]])


def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, np.asarray(H, np.float64)).reshape(-1, 2)


def corner_errors(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    d = np.linalg.norm(np.asarray(a, np.float32).reshape(4, 2) - np.asarray(b, np.float32).reshape(4, 2), axis=1)
    return float(d.mean()), float(d.max())


def grid_diagonal(corners: np.ndarray) -> float:
    c = np.asarray(corners, np.float32).reshape(4, 2)
    return float(max(np.linalg.norm(c[2] - c[0]), np.linalg.norm(c[3] - c[1])))


def mean_cell_pixels(corners: np.ndarray, rows: int, cols: int) -> float:
    c = np.asarray(corners, np.float32).reshape(4, 2)
    width = (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])) / 2
    height = (np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])) / 2
    return float((width / cols + height / rows) / 2)


def _is_sane_quad(corners: np.ndarray, previous: np.ndarray | None, frame_shape) -> bool:
    c = np.asarray(corners, np.float32).reshape(4, 2)
    if not np.isfinite(c).all():
        return False
    if not cv2.isContourConvex(c.reshape(-1, 1, 2)):
        return False
    area = cv2.contourArea(c)
    h, w = frame_shape[:2]
    if area < 400 or area > 4.0 * w * h:
        return False
    if previous is not None:
        old_area = cv2.contourArea(np.asarray(previous, np.float32).reshape(4, 2))
        if old_area > 0 and not 0.5 < area / old_area < 2.0:
            return False
    return True


# ----------------------------------------------------------------------
# results and statistics
# ----------------------------------------------------------------------
@dataclass
class TrackResult:
    ok: bool
    corners: np.ndarray | None = None
    n_points: int = 0
    n_inliers: int = 0
    error: float = 0.0
    motion: float = 0.0
    reason: str = ""

    @property
    def needs_detection(self) -> bool:
        return not self.ok and self.reason in ("few_points", "high_error", "bad_pose")


@dataclass
class TrackerStats:
    frames: int = 0
    track_frames: int = 0
    track_detections: int = 0
    total_detections: int = 0
    reasons: dict[str, int] = field(default_factory=dict)

    def count_detection(self, reason: str, in_track: bool) -> None:
        self.total_detections += 1
        if in_track:
            self.track_detections += 1
        self.reasons[reason] = self.reasons.get(reason, 0) + 1

    @property
    def track_detection_ratio(self) -> float:
        return self.track_detections / self.track_frames if self.track_frames else 0.0

    @property
    def detection_ratio(self) -> float:
        return self.total_detections / self.frames if self.frames else 0.0

    def as_dict(self) -> dict:
        return dict(frames=self.frames, track_frames=self.track_frames, total_detections=self.total_detections,
                    track_detections=self.track_detections,
                    track_detection_ratio=round(self.track_detection_ratio, 4),
                    detection_ratio=round(self.detection_ratio, 4), reasons=dict(self.reasons))


# ----------------------------------------------------------------------
# the tracker
# ----------------------------------------------------------------------
class PaperTracker:
    """Lucas-Kanade tracking + RANSAC homography, with ORB fallback against the reference grid."""

    def __init__(self, max_points: int = 250, min_points: int = 14, replenish_below: int = 90,
                 ransac_px: float = 4.0, max_error: float = 5.0, fb_tolerance: float = 2.5,
                 min_distance: int = 8):
        self.max_points = max_points
        self.min_points = min_points
        self.replenish_below = replenish_below
        self.ransac_px = ransac_px
        self.max_error = max_error
        self.fb_tolerance = fb_tolerance
        self.min_distance = min_distance
        self.reset()

    # -- state ----------------------------------------------------------
    def reset(self) -> None:
        self.rows = self.cols = 0
        self.prev_gray: np.ndarray | None = None
        self.reference: np.ndarray | None = None
        self.paper_pts = np.zeros((0, 2), np.float32)
        self.cur_pts = np.zeros((0, 2), np.float32)
        self.H = np.eye(3)
        self.corners: np.ndarray | None = None
        self.last_error = 0.0
        self.last_inliers = 0
        self.velocity = np.zeros((4, 2), np.float32)    # corner motion per frame (pixels)
        self.miss = 0                                   # consecutive frames the tracker failed
        # [FIX] ORB fallback cache (computed lazily only if LK fails)
        self._orb = cv2.ORB_create(nfeatures=600)
        self._orb_ref_kp = None
        self._orb_ref_des = None
        self._orb_ref_pts = None

    @property
    def active(self) -> bool:
        return self.prev_gray is not None and self.corners is not None

    @property
    def n_points(self) -> int:
        return len(self.cur_pts)

    @property
    def needs_points(self) -> bool:
        return self.active and self.n_points < self.replenish_below

    # -- motion model ----------------------------------------------------
    def predicted_corners(self, steps: int = 1) -> np.ndarray | None:
        """Where the corners should be `steps` frames after the last good frame
        (constant velocity that fades out, so a stopped sheet is not overshot for long)."""
        if self.corners is None:
            return None
        gain = sum(VEL_DECAY ** i for i in range(1, max(1, steps) + 1))
        return (self.corners + self.velocity * gain).astype(np.float32)

    def _predicted_points(self, steps: int) -> np.ndarray:
        """Current positions of the tracked points if the paper kept moving as before."""
        pred = self.predicted_corners(steps)
        H_pred = cv2.getPerspectiveTransform(paper_rectangle(self.rows, self.cols), pred)
        return project(H_pred, self.paper_pts)

    def _lk(self, prev: np.ndarray, gray: np.ndarray, p0: np.ndarray, guess: np.ndarray | None):
        """Forward + backward Lucas-Kanade from a starting guess. Returns (p1, good mask)."""
        p0 = p0.reshape(-1, 1, 2).astype(np.float32)
        if guess is not None:
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev, gray, p0, guess.reshape(-1, 1, 2).astype(np.float32),
                                                  flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK_PARAMS)
        else:
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev, gray, p0, None, **LK_PARAMS)
        if p1 is None:
            return None, np.zeros(len(p0), bool)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, p1, p0.copy(),
                                                flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK_PARAMS)
        fb = np.linalg.norm((p0 - back).reshape(-1, 2), axis=1)
        h, w = gray.shape[:2]
        p1 = p1.reshape(-1, 2)
        good = ((st1.ravel() == 1) & (st2.ravel() == 1) & (fb < self.fb_tolerance)
                & (p1[:, 0] >= 0) & (p1[:, 0] < w) & (p1[:, 1] >= 0) & (p1[:, 1] < h))
        return p1, good

    # -- start ----------------------------------------------------------
    def init(self, packet, grid: GridResult) -> int:
        self.reset()
        self.rows, self.cols = grid.rows, grid.cols
        self.corners = np.asarray(grid.corners, np.float32).reshape(4, 2).copy()
        self.H = np.asarray(grid.H_inv, np.float64).copy()
        self.prev_gray = packet.gray
        self.reference = grid.warped.copy()
        pts = self._find_points(packet.gray, self.corners, self.max_points)
        self.cur_pts = pts
        self.paper_pts = project(np.linalg.inv(self.H), pts) if len(pts) else np.zeros((0, 2), np.float32)
        return len(pts)

    def _find_points(self, gray: np.ndarray, corners: np.ndarray, count: int,
                     avoid: np.ndarray | None = None) -> np.ndarray:
        if count <= 0:
            return np.zeros((0, 2), np.float32)
        mask = np.zeros(gray.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, np.round(corners).astype(np.int32), 255)
        mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
        if avoid is not None:
            for x, y in avoid:
                cv2.circle(mask, (int(round(x)), int(round(y))), self.min_distance, 0, -1)
        found = cv2.goodFeaturesToTrack(gray, maxCorners=count, qualityLevel=0.01,
                                        minDistance=self.min_distance, mask=mask, blockSize=5)
        if found is None:
            return np.zeros((0, 2), np.float32)
        return found.reshape(-1, 2).astype(np.float32)

    # -- ORB fallback (T4) ----------------------------------------------
    def _ensure_orb_reference(self) -> None:
        if self.reference is None or self._orb_ref_des is not None:
            return
        kp, des = self._orb.detectAndCompute(self.reference, None)
        if kp is None or des is None or len(kp) < self.min_points:
            self._orb_ref_des = None
            return
        self._orb_ref_kp = kp
        self._orb_ref_des = des
        self._orb_ref_pts = np.float32([k.pt for k in kp])

    def _orb_fallback(self, gray: np.ndarray) -> TrackResult | None:
        self._ensure_orb_reference()
        if self._orb_ref_des is None or self._orb_ref_pts is None:
            return None
        if self.corners is not None:
            # search around where the paper should be now (motion model), generously
            around = self.predicted_corners(self.miss + 1)
            mask = np.zeros(gray.shape[:2], np.uint8)
            cv2.fillConvexPoly(mask, np.round(around).astype(np.int32), 255)
            k = int(0.25 * grid_diagonal(self.corners)) | 1
            mask = cv2.dilate(mask, np.ones((k, k), np.uint8))
        else:
            mask = None
        kp2, des2 = self._orb.detectAndCompute(gray, mask)
        if kp2 is None or des2 is None or len(kp2) < self.min_points:
            return None
        # ratio test first (a letter grid repeats the same letters, so only distinctive matches count);
        # if that leaves too few, fall back to mutual best matches
        need = max(self.min_points, 12)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        knn = matcher.knnMatch(self._orb_ref_des, des2, k=2)
        matches = [pair[0] for pair in knn if len(pair) == 2 and pair[0].distance < 0.8 * pair[1].distance]
        if len(matches) < need:
            matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(self._orb_ref_des, des2)
        if len(matches) < need:
            return None
        matches = sorted(matches, key=lambda m: m.distance)[:200]
        paper_pts = self._orb_ref_pts[[m.queryIdx for m in matches]]
        cur_pts = np.float32([kp2[m.trainIdx].pt for m in matches])
        H, mask_in = cv2.findHomography(paper_pts, cur_pts, cv2.RANSAC, self.ransac_px * 1.5)
        if H is None or mask_in is None:
            return None
        inlier = mask_in.ravel() > 0
        if int(inlier.sum()) < self.min_points:
            return None
        paper = paper_pts[inlier]
        current = cur_pts[inlier]
        corners = project(H, paper_rectangle(self.rows, self.cols))
        if not _is_sane_quad(corners, self.corners, gray.shape):
            return None
        error = float(np.linalg.norm(project(H, paper) - current, axis=1).mean())
        if error > self.max_error * 1.5:
            return None
        self.paper_pts, self.cur_pts = paper.astype(np.float32), project(H, paper).astype(np.float32)
        self.prev_gray = gray
        self.H, self.corners = H, corners.astype(np.float32)
        self.last_error, self.last_inliers = error, int(inlier.sum())
        return TrackResult(True, self.corners.copy(), len(matches), int(inlier.sum()), error, 0.0)

    # -- one frame ------------------------------------------------------
    def update(self, packet) -> TrackResult:
        """Follow the paper into `packet`. Keeps the velocity and the miss counter up to date."""
        before = None if self.corners is None else self.corners.copy()
        steps = self.miss + 1                       # frames since the last good pose
        result = self._update(packet, steps)
        if result.ok and before is not None:
            measured = (result.corners - before) / float(steps)
            limit = 0.4 * grid_diagonal(before)
            self.velocity = np.clip(VEL_BLEND * measured + (1.0 - VEL_BLEND) * self.velocity,
                                    -limit, limit).astype(np.float32)
            self.miss = 0
        elif self.active:
            self.miss += 1
        return result

    def _update(self, packet, steps: int) -> TrackResult:
        if not self.active or len(self.cur_pts) < 4:
            return TrackResult(False, reason="no_init")
        gray = packet.gray
        prev_corners = self.corners.copy()

        # 1) start Lucas-Kanade where the motion model expects the points (handles motion of
        #    more than one letter per frame); 2) if that finds too few points, try the plain way.
        p1, good = self._lk(self.prev_gray, gray, self.cur_pts, self._predicted_points(steps))
        if int(good.sum()) < max(8, self.min_points) or p1 is None:
            q1, qgood = self._lk(self.prev_gray, gray, self.cur_pts, None)
            if q1 is not None and int(qgood.sum()) > int(good.sum()):
                p1, good = q1, qgood
        if p1 is None:
            orb = self._orb_fallback(gray)
            if orb is not None:
                orb.motion = float(np.linalg.norm(orb.corners - prev_corners, axis=1).mean())
                return orb
            return TrackResult(False, n_points=len(self.cur_pts), reason="few_points")
        n_followed = int(good.sum())
        if n_followed < max(8, self.min_points):
            orb = self._orb_fallback(gray)
            if orb is not None:
                orb.motion = float(np.linalg.norm(orb.corners - prev_corners, axis=1).mean())
                return orb
            return TrackResult(False, n_points=n_followed, reason="few_points")

        H, mask = cv2.findHomography(self.paper_pts[good], p1[good], cv2.RANSAC, self.ransac_px)
        if H is None or mask is None:
            orb = self._orb_fallback(gray)
            if orb is not None:
                orb.motion = float(np.linalg.norm(orb.corners - prev_corners, axis=1).mean())
                return orb
            return TrackResult(False, n_points=n_followed, reason="bad_pose")

        inlier = mask.ravel() > 0
        n_in = int(inlier.sum())
        if n_in < self.min_points:
            orb = self._orb_fallback(gray)
            if orb is not None:
                orb.motion = float(np.linalg.norm(orb.corners - prev_corners, axis=1).mean())
                return orb
            return TrackResult(False, n_points=n_followed, n_inliers=n_in, reason="few_points")

        paper = self.paper_pts[good][inlier]
        current = p1[good][inlier]
        registered = self._register(gray, H, paper)
        if registered is not None:
            H, paper, current = registered
            n_in = len(paper)
        error = float(np.linalg.norm(project(H, paper) - current, axis=1).mean())
        corners = project(H, paper_rectangle(self.rows, self.cols))
        if not _is_sane_quad(corners, self.corners, gray.shape):
            orb = self._orb_fallback(gray)
            if orb is not None:
                orb.motion = float(np.linalg.norm(orb.corners - prev_corners, axis=1).mean())
                return orb
            return TrackResult(False, n_points=n_followed, n_inliers=n_in, error=error, reason="bad_pose")
        if error > self.max_error:
            orb = self._orb_fallback(gray)
            if orb is not None:
                orb.motion = float(np.linalg.norm(orb.corners - prev_corners, axis=1).mean())
                return orb
            return TrackResult(False, corners=corners, n_points=n_followed, n_inliers=n_in,
                               error=error, reason="high_error")

        motion = float(np.linalg.norm(corners - self.corners, axis=1).mean())
        self.paper_pts, self.cur_pts = paper.astype(np.float32), project(H, paper).astype(np.float32)
        self.prev_gray = gray
        self.H, self.corners = H, corners.astype(np.float32)
        self.last_error, self.last_inliers = error, n_in
        return TrackResult(True, self.corners.copy(), n_followed, n_in, error, motion)

    def _register(self, gray: np.ndarray, H: np.ndarray, paper: np.ndarray):
        if self.reference is None or len(paper) < self.min_points:
            return None
        size = (self.cols * CELL_SIZE, self.rows * CELL_SIZE)
        current = cv2.warpPerspective(gray, np.linalg.inv(H), size, flags=cv2.INTER_LINEAR)
        start = paper.reshape(-1, 1, 2).astype(np.float32)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(self.reference, current, start, start.copy(), **LK_REGISTER)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(current, self.reference, p1, start.copy(), **LK_REGISTER)
        if p1 is None or back is None:
            return None
        consistent = np.linalg.norm((start - back).reshape(-1, 2), axis=1) < 0.7
        ok = (st1.ravel() == 1) & (st2.ravel() == 1) & consistent
        if ok.sum() < self.min_points:
            return None
        measured = project(H, p1.reshape(-1, 2)[ok])
        addresses = paper[ok]
        H2, mask = cv2.findHomography(addresses, measured, cv2.RANSAC, self.ransac_px * 0.8)
        if H2 is None or mask is None or int((mask.ravel() > 0).sum()) < self.min_points:
            return None
        keep = mask.ravel() > 0
        return H2, addresses[keep], measured[keep]

    def correct_pose(self, corners: np.ndarray) -> bool:
        """Move the tracked pose to `corners` (found by direct image alignment, state.py).
        The points being followed stay where they are in the image (they sit on real corners);
        only their ADDRESS on the paper is recomputed from the corrected pose."""
        corners = np.asarray(corners, np.float32).reshape(4, 2)
        if len(self.cur_pts) < 4:
            return False
        H = cv2.getPerspectiveTransform(paper_rectangle(self.rows, self.cols), corners).astype(np.float64)
        self.H, self.corners = H, corners.copy()
        self.paper_pts = project(np.linalg.inv(H), self.cur_pts).astype(np.float32)
        return True

    def adopt_pose(self, corners: np.ndarray, gray: np.ndarray) -> bool:
        """The tracker lost its points (blur) but the pose was found by direct image alignment:
        take it as the pose of THIS frame, learn the velocity from it, and start again with
        new feature points seen in this frame."""
        corners = np.asarray(corners, np.float32).reshape(4, 2)
        steps = self.miss + 1
        measured = (corners - self.corners) / float(steps)
        limit = 0.4 * grid_diagonal(corners)
        self.velocity = np.clip(VEL_BLEND * measured + (1.0 - VEL_BLEND) * self.velocity,
                                -limit, limit).astype(np.float32)
        H = cv2.getPerspectiveTransform(paper_rectangle(self.rows, self.cols), corners).astype(np.float64)
        self.H, self.corners, self.miss = H, corners.copy(), 0
        pts = self._find_points(gray, corners, self.max_points)
        self.cur_pts = pts
        self.paper_pts = project(np.linalg.inv(H), pts).astype(np.float32) if len(pts) else np.zeros((0, 2), np.float32)
        self.prev_gray = gray
        return True

    # -- new points -----------------------------------------------------
    def replenish(self, packet, covered: Covered | None = None) -> int:
        if not self.active:
            return 0
        want = self.max_points - self.n_points
        if want < 20:
            return 0
        new = self._find_points(packet.gray, self.corners, want, avoid=self.cur_pts)
        if len(new) == 0:
            return 0
        paper = project(np.linalg.inv(self.H), new)
        if covered:
            cell_r = np.clip((paper[:, 1] // CELL_SIZE).astype(int), 0, self.rows - 1)
            cell_c = np.clip((paper[:, 0] // CELL_SIZE).astype(int), 0, self.cols - 1)
            keep = np.array([(r, c) not in covered for r, c in zip(cell_r, cell_c)], bool)
            new, paper = new[keep], paper[keep]
        if len(new) == 0:
            return 0
        self.cur_pts = np.vstack([self.cur_pts, new]).astype(np.float32)
        self.paper_pts = np.vstack([self.paper_pts, paper]).astype(np.float32)
        return len(new)


# ----------------------------------------------------------------------
# smoothing of the pose
# ----------------------------------------------------------------------
class CornerSmoother:
    def __init__(self, alpha_min: float = 0.25, still_px: float = 0.4, fast_px: float = 4.0):
        self.alpha_min, self.still_px, self.fast_px = alpha_min, still_px, fast_px
        self.value: np.ndarray | None = None

    def reset(self) -> None:
        self.value = None

    def __call__(self, corners: np.ndarray) -> np.ndarray:
        corners = np.asarray(corners, np.float32).reshape(4, 2)
        if self.value is None:
            self.value = corners.copy()
            return self.value.copy()
        movement = float(np.linalg.norm(corners - self.value, axis=1).mean())
        t = np.clip((movement - self.still_px) / (self.fast_px - self.still_px), 0.0, 1.0)
        alpha = self.alpha_min + (1.0 - self.alpha_min) * float(t)
        self.value = (1.0 - alpha) * self.value + alpha * corners
        return self.value.astype(np.float32).copy()