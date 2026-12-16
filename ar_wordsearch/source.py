"""Video input: laptop camera, phone camera, video file or image folder.

One class, one interface::

    src = VideoSource("laptop")                       # laptop webcam
    src = VideoSource("phone", phone_url="http://192.168.1.20:8080/video")
    src = VideoSource("phone", phone_index=1)         # phone as a virtual webcam
    src = VideoSource("clip.mp4") / VideoSource("frames/") / VideoSource("a.png")
    frame = src.read()          # BGR uint8 frame, or None at the end / on failure

`mirror=True` flips the image horizontally *here*, before any other processing,
so that letters are never read mirrored (webcams often return a mirror image).
"""
from __future__ import annotations

import os
import platform
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
STREAM_PREFIXES = ("http://", "https://", "rtsp://", "rtmp://", "udp://", "tcp://")
TARGET_WIDTH = 1280
TARGET_HEIGHT = 720


class SourceError(Exception):
    """The requested source cannot be opened or is badly specified."""


@dataclass(frozen=True)
class SourceSpec:
    kind: str          # "laptop" | "phone_url" | "phone_index" | "camera" | "video" | "images" | "image"
    target: object     # camera index (int), url/path (str)
    label: str         # human readable text for the screen / logs

    @property
    def is_live(self) -> bool:
        return self.kind in ("laptop", "phone_url", "phone_index", "camera")


def parse_source(source, phone_url: str | None = None,
                 phone_index: int = 1, camera_index: int = 0) -> SourceSpec:
    """Turn the value of --source into a SourceSpec.

    * "laptop"                -> laptop webcam (camera_index, default 0)
    * "phone"                 -> phone camera: phone_url if given (IP Webcam,
                                 DroidCam ... stream), otherwise the virtual
                                 webcam number phone_index (DroidCam/Iriun/Camo)
    * "0", "1", 2             -> camera by index
    * "http://...", "rtsp://" -> network stream (phone app) directly
    * path of a video file, an image, or a folder of images
    """
    if isinstance(source, int):
        return SourceSpec("camera", source, f"camera #{source}")
    text = str(source).strip()
    if not text:
        raise SourceError("empty --source")
    low = text.lower()

    if low == "laptop":
        return SourceSpec("laptop", int(camera_index), f"laptop camera (#{camera_index})")
    if low == "phone":
        if phone_url:
            return SourceSpec("phone_url", phone_url, f"phone camera ({phone_url})")
        return SourceSpec("phone_index", int(phone_index),
                          f"phone camera as virtual webcam (#{phone_index})")
    if text.isdigit():
        return SourceSpec("camera", int(text), f"camera #{text}")
    if low.startswith(STREAM_PREFIXES):
        return SourceSpec("phone_url", text, f"network stream ({text})")

    path = Path(text)
    if path.is_dir():
        return SourceSpec("images", str(path), f"image folder ({path})")
    if path.is_file():
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            return SourceSpec("image", str(path), f"image ({path.name})")
        return SourceSpec("video", str(path), f"video file ({path.name})")
    raise SourceError(
        f"source not found: {text!r}. Use laptop, phone, a camera number, "
        f"a stream URL, a video file, an image or a folder of images.")


def _backends_for(kind: str, target) -> list[int | None]:
    """Capture backends to try, best first (None = OpenCV default)."""
    if kind in ("laptop", "phone_index", "camera"):
        system = platform.system()
        if system == "Windows":
            return [cv2.CAP_DSHOW, cv2.CAP_MSMF, None]
        return [None]
    if kind == "phone_url":
        return [cv2.CAP_FFMPEG, None]
    return [None]


def _open_capture(spec: SourceSpec, width: int, height: int) -> cv2.VideoCapture:
    for backend in _backends_for(spec.kind, spec.target):
        cap = cv2.VideoCapture(spec.target) if backend is None \
            else cv2.VideoCapture(spec.target, backend)
        if cap.isOpened():
            if spec.is_live and spec.kind != "phone_url":
                # MJPG is the only way many webcams give 720p at 30 FPS
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap.release()
    raise SourceError(f"cannot open {spec.label}. " + _hint_for(spec))


def _hint_for(spec: SourceSpec) -> str:
    if spec.kind == "laptop":
        return "Is the laptop camera used by another program? Try --camera-index 1."
    if spec.kind == "phone_url":
        return ("Check that the phone app is running, that the phone and the "
                "computer are on the same Wi-Fi, and that the URL is correct "
                "(IP Webcam: http://<phone-ip>:8080/video, DroidCam: "
                "http://<phone-ip>:4747/video).")
    if spec.kind == "phone_index":
        return ("The phone must appear as a webcam (DroidCam/Iriun/Camo). "
                "Run  python -m ar_wordsearch --list-cameras  to see the numbers.")
    return ""


class _LatestFrameReader:
    """Reads a live capture in a background thread and keeps only the newest frame.

    Network (phone) streams buffer old frames; reading them one by one makes the
    picture lag behind reality by seconds. Here the thread drains the stream as
    fast as it arrives and `read()` always returns the most recent frame.
    """

    def __init__(self, open_capture, reconnect_tries: int = 5):
        self._open = open_capture
        self._cap = open_capture()
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._stamp = 0.0
        self._counter = 0
        self._served = 0
        self._stop = threading.Event()
        self._failed = False
        self._tries = reconnect_tries
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        failures = 0
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if ok and frame is not None:
                failures = 0
                with self._lock:
                    self._frame = frame
                    self._stamp = time.time()
                    self._counter += 1
                continue
            failures += 1
            if failures < 5:
                time.sleep(0.02)
                continue
            # the stream dropped: try to reconnect a few times
            self._cap.release()
            reopened = False
            for _ in range(self._tries):
                if self._stop.is_set():
                    return
                time.sleep(0.5)
                try:
                    self._cap = self._open()
                    reopened = True
                    break
                except SourceError:
                    continue
            if not reopened:
                self._failed = True
                return
            failures = 0

    def read(self, timeout: float = 5.0) -> np.ndarray | None:
        """Newest frame not served before; waits up to `timeout` seconds."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._lock:
                if self._frame is not None and self._counter != self._served:
                    self._served = self._counter
                    return self._frame.copy()
            if self._failed:
                return None
            time.sleep(0.002)
        return None

    def release(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        if not self._thread.is_alive():      # never release a capture another thread is still reading
            self._cap.release()


class VideoSource:
    """Camera / stream / video file / image folder with one `read()` interface."""

    def __init__(self, source="0", mirror: bool = False, *,
                 phone_url: str | None = None, phone_index: int = 1,
                 camera_index: int = 0, width: int = TARGET_WIDTH,
                 height: int = TARGET_HEIGHT, max_width: int = TARGET_WIDTH,
                 loop: bool = False):
        self.spec = parse_source(source, phone_url, phone_index, camera_index)
        self.mirror = mirror
        self.max_width = max_width
        self.loop = loop
        self.frames_read = 0
        self._reader: _LatestFrameReader | None = None
        self._cap: cv2.VideoCapture | None = None
        self._images: list[str] = []
        self._image_pos = 0
        self._single: np.ndarray | None = None
        self._file_fps = 0.0
        kind = self.spec.kind

        if kind in ("laptop", "phone_url", "phone_index", "camera"):
            self._reader = _LatestFrameReader(
                lambda: _open_capture(self.spec, width, height))
        elif kind == "video":
            self._cap = cv2.VideoCapture(self.spec.target)
            if not self._cap.isOpened():
                raise SourceError(f"cannot open video file: {self.spec.target}")
            self._file_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        elif kind == "images":
            names = sorted(os.listdir(self.spec.target))
            self._images = [str(Path(self.spec.target) / n) for n in names
                            if Path(n).suffix.lower() in IMAGE_EXTENSIONS]
            if not self._images:
                raise SourceError(f"no images in folder: {self.spec.target}")
        elif kind == "image":
            self._single = cv2.imread(self.spec.target)
            if self._single is None:
                raise SourceError(f"cannot read image: {self.spec.target}")

    # ------------------------------------------------------------------
    @property
    def is_live(self) -> bool:
        return self.spec.is_live

    @property
    def label(self) -> str:
        return self.spec.label

    def _prepare(self, frame: np.ndarray) -> np.ndarray:
        if self.max_width and frame.shape[1] > self.max_width:
            scale = self.max_width / frame.shape[1]
            frame = cv2.resize(frame, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA)
        if self.mirror:
            frame = cv2.flip(frame, 1)
        self.frames_read += 1
        return frame

    def read(self) -> np.ndarray | None:
        """Next BGR frame, or None when the source ended or failed."""
        kind = self.spec.kind
        frame: np.ndarray | None = None
        if self._reader is not None:
            frame = self._reader.read()
        elif kind == "video":
            ok, frame = self._cap.read()
            if not ok and self.loop:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
            if not ok:
                frame = None
        elif kind == "images":
            if self._image_pos >= len(self._images):
                if not self.loop:
                    return None
                self._image_pos = 0
            frame = cv2.imread(self._images[self._image_pos])
            self._image_pos += 1
        elif kind == "image":
            frame = self._single.copy()
        if frame is None:
            return None
        return self._prepare(frame)

    def release(self) -> None:
        if self._reader is not None:
            self._reader.release()
        if self._cap is not None:
            self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


def list_cameras(max_index: int = 6) -> list[tuple[int, int, int]]:
    """Probe camera numbers 0..max_index-1; returns (index, width, height) of those that open."""
    found = []
    for index in range(max_index):
        spec = SourceSpec("camera", index, f"camera #{index}")
        cap = None
        for backend in _backends_for("camera", index):
            cap = cv2.VideoCapture(index) if backend is None else cv2.VideoCapture(index, backend)
            if cap.isOpened():
                break
            cap.release()
            cap = None
        if cap is None:
            continue
        ok, frame = cap.read()
        if ok and frame is not None:
            found.append((index, frame.shape[1], frame.shape[0]))
        cap.release()
    return found
