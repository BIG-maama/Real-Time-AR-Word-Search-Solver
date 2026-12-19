"""A synthetic VIDEO of a word-search sheet (person C, for T4 tests and experiments).

tests/synth.py makes one still picture; here the sheet moves, so the tracker, the
state machine and the occlusion detector can be tested with a known truth:

    sheet = MovingSheet(rows=10, cols=10, seed=1)
    pose  = sheet.pose(angle=20, dx=30, scale=1.1, tilt_deg=15)
    frame = sheet.render(pose, hand=hand_polygon, noise=3)
    truth = sheet.corners(pose)          # the exact grid corners in `frame`

`tilt_deg` is a real 3-D rotation of the sheet around its horizontal axis seen by
a camera with a focal length of 900 px, so the foreshortening is physically right.
"""
from __future__ import annotations

import cv2
import numpy as np

from tests.synth import make_sheet, wood_background

FOCAL = 900.0


class MovingSheet:
    def __init__(self, rows: int = 10, cols: int = 10, seed: int = 0, size=(1280, 720),
                 grid_width: float = 450.0, plant: list[str] | None = None):
        self.rows, self.cols, self.size = rows, cols, size
        self.sheet, self.letters, self.grid_corners = make_sheet(rows, cols, seed, plant=plant)
        self.background = wood_background(size[0], size[1], seed)
        self.base_scale = grid_width / float(self.grid_corners[1, 0] - self.grid_corners[0, 0])
        self.centre = self.grid_corners.mean(axis=0)

    # -- poses ----------------------------------------------------------
    def pose(self, angle: float = 0.0, dx: float = 0.0, dy: float = 0.0, scale: float = 1.0,
             tilt_deg: float = 0.0, tilt_axis: str = "x") -> np.ndarray:
        """Homography sheet -> frame. The grid centre is at the middle of the frame plus (dx, dy)."""
        w, h = self.size
        s = self.base_scale * scale
        a = np.deg2rad(angle)
        # sheet plane (centred on the grid, in pixels of the sheet) -> 3-D -> camera
        R_inplane = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        t = np.deg2rad(tilt_deg)
        if tilt_axis == "x":
            R_tilt = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
        else:
            R_tilt = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
        R = R_tilt @ R_inplane
        z0 = FOCAL / s                                # depth at which one sheet pixel is s image pixels
        K = np.array([[FOCAL, 0, w / 2 + dx], [0, FOCAL, h / 2 + dy], [0, 0, 1]])
        M = np.column_stack([R[:, 0], R[:, 1], np.array([0.0, 0.0, z0])])   # (u, v, 1) -> camera point
        H_centred = K @ M
        H_centred = H_centred / H_centred[2, 2]
        shift = np.array([[1, 0, -self.centre[0]], [0, 1, -self.centre[1]], [0, 0, 1]], np.float64)
        return H_centred @ shift

    def corners(self, pose: np.ndarray) -> np.ndarray:
        """True grid corners (TL, TR, BR, BL of the SHEET) in the frame."""
        return cv2.perspectiveTransform(self.grid_corners.reshape(1, 4, 2), pose)[0].astype(np.float32)

    def inside(self, pose: np.ndarray, margin: int = 8) -> bool:
        c = self.corners(pose)
        w, h = self.size
        return bool((c[:, 0] > margin).all() and (c[:, 0] < w - margin).all()
                    and (c[:, 1] > margin).all() and (c[:, 1] < h - margin).all())

    # -- pictures -------------------------------------------------------
    def render(self, pose: np.ndarray, hand=None, blur: float = 0.0, noise: float = 0.0,
               gain: float = 1.0, gradient: float = 0.0, motion_blur: int = 0, seed: int = 0) -> np.ndarray:
        w, h = self.size
        paper = cv2.warpPerspective(self.sheet, pose, (w, h), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.full(self.sheet.shape[:2], 255, np.uint8), pose, (w, h))
        shadow = cv2.GaussianBlur(mask, (0, 0), 12)
        frame = (self.background * (1 - 0.35 * shadow[..., None] / 255.0)).astype(np.uint8)
        frame = np.where(mask[..., None] > 0, paper, frame)
        if hand is not None:
            draw_hand(frame, hand, seed)
        if gradient:
            ramp = np.linspace(1 - gradient, 1 + gradient * 0.2, w, dtype=np.float32)[None, :, None]
            frame = np.clip(frame.astype(np.float32) * ramp, 0, 255).astype(np.uint8)
        if gain != 1.0:
            frame = np.clip(frame.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        if motion_blur > 1:
            kernel = np.zeros((motion_blur, motion_blur), np.float32)
            kernel[motion_blur // 2, :] = 1.0 / motion_blur
            frame = cv2.filter2D(frame, -1, kernel, borderType=cv2.BORDER_REPLICATE)
        if blur:
            frame = cv2.GaussianBlur(frame, (0, 0), blur)
        if noise:
            rng = np.random.default_rng(seed)
            frame = np.clip(frame.astype(np.float32) + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
        return frame


def draw_hand(frame: np.ndarray, polygon, seed: int = 0) -> None:
    """A smooth skin-coloured blob (with a little texture) over the picture, in place."""
    polygon = np.round(np.asarray(polygon, np.float32)).astype(np.int32)
    rng = np.random.default_rng(seed)
    mask = np.zeros(frame.shape[:2], np.uint8)
    cv2.fillPoly(mask, [polygon], 255)
    skin = np.array([150, 170, 225], np.float32)                       # BGR
    texture = rng.normal(0, 3, frame.shape[:2]).astype(np.float32)
    texture = cv2.GaussianBlur(texture, (0, 0), 3)[..., None]
    paint = np.clip(skin[None, None, :] + texture * 4, 0, 255).astype(np.uint8)
    frame[mask > 0] = paint[mask > 0]


def hand_polygon(corners: np.ndarray, fraction: float = 0.25, side: str = "right") -> np.ndarray:
    """A hand-like polygon that covers about `fraction` of the grid, entering from one side.

    The polygon is built in the grid's own square (0..1) and mapped to the frame with
    the TRUE corners, so it always covers the same cells, whatever the pose.
    """
    x = 1.0 - fraction
    if side == "right":
        unit = np.float32([[x, 0.25], [1.15, 0.2], [1.15, 0.85], [x, 0.8]])
    elif side == "bottom":
        unit = np.float32([[0.2, x], [0.85, x], [0.8, 1.15], [0.25, 1.15]])
    else:
        raise ValueError(side)
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), np.asarray(corners, np.float32))
    return cv2.perspectiveTransform(unit.reshape(1, 4, 2), H)[0]


def smooth_path(frames: int, start: dict, end: dict) -> list[dict]:
    """Pose parameters interpolated with a smooth ease-in / ease-out between two poses."""
    out = []
    for i in range(frames):
        t = i / max(1, frames - 1)
        e = 0.5 - 0.5 * np.cos(np.pi * t)
        out.append({k: start[k] + (end[k] - start[k]) * e for k in start})
    return out


def best_cyclic_error(found: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """(mean, max) corner error, trying the 4 cyclic labellings of the truth (the tracker keeps the
    labelling of its first detection, which can be any rotation of the sheet's own labelling)."""
    found = np.asarray(found, np.float32).reshape(4, 2)
    best = None
    for shift in range(4):
        d = np.linalg.norm(found - np.roll(truth, -shift, axis=0), axis=1)
        if best is None or d.mean() < best[0]:
            best = (float(d.mean()), float(d.max()))
    return best
