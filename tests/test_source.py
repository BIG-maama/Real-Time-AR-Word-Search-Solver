"""VideoSource: laptop / phone / file / folder inputs, mirror, phone stream."""
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.source import SourceError, VideoSource, parse_source

ROOT = Path(__file__).resolve().parents[1]


def _frames(n=4, h=120, w=160):
    return [np.full((h, w, 3), 40 * i + 10, np.uint8) for i in range(n)]


def test_parse_laptop_and_numbers():
    assert parse_source("laptop").kind == "laptop"
    assert parse_source("laptop", camera_index=2).target == 2
    assert parse_source("0").kind == "camera" and parse_source("3").target == 3
    assert parse_source(1).target == 1


def test_parse_phone_variants():
    url = parse_source("phone", phone_url="http://192.168.1.20:8080/video")
    assert url.kind == "phone_url" and url.is_live
    index = parse_source("phone", phone_index=2)
    assert index.kind == "phone_index" and index.target == 2
    assert parse_source("http://10.0.0.5:4747/video").kind == "phone_url"
    assert parse_source("rtsp://10.0.0.5/live").kind == "phone_url"


def test_parse_files_and_errors(tmp_path):
    folder = tmp_path / "imgs"
    folder.mkdir()
    assert parse_source(str(folder)).kind == "images"
    image = tmp_path / "a.png"
    cv2.imwrite(str(image), _frames(1)[0])
    assert parse_source(str(image)).kind == "image"
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    assert parse_source(str(video)).kind == "video"
    with pytest.raises(SourceError):
        parse_source(str(tmp_path / "missing.mp4"))
    with pytest.raises(SourceError):
        parse_source("   ")


def test_image_folder_in_order_then_end_and_loop(tmp_path):
    for i, img in enumerate(_frames(3)):
        cv2.imwrite(str(tmp_path / f"f{i}.png"), img)
    with VideoSource(str(tmp_path)) as src:
        got = [src.read() for _ in range(4)]
    assert [int(f[0, 0, 0]) for f in got[:3]] == [10, 50, 90] and got[3] is None
    with VideoSource(str(tmp_path), loop=True) as src:
        assert [int(src.read()[0, 0, 0]) for _ in range(5)] == [10, 50, 90, 10, 50]


def test_single_image_repeats_and_mirror_flips(tmp_path):
    img = np.zeros((20, 30, 3), np.uint8)
    img[:, :5] = 255
    path = tmp_path / "left.png"
    cv2.imwrite(str(path), img)
    with VideoSource(str(path)) as src:
        a, b = src.read(), src.read()
        assert np.array_equal(a, b) and a[0, 0, 0] == 255 and a[0, -1, 0] == 0
    with VideoSource(str(path), mirror=True) as src:
        m = src.read()
        assert m[0, 0, 0] == 0 and m[0, -1, 0] == 255
        src.mirror = False                                     # the 'm' key toggles this at run time
        assert src.read()[0, 0, 0] == 255


def test_video_file(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    for f in _frames(5):
        writer.write(f)
    writer.release()
    with VideoSource(str(path)) as src:
        count = 0
        while src.read() is not None:
            count += 1
    assert count == 5


def test_big_frames_are_scaled_to_1280_wide(tmp_path):
    path = tmp_path / "big.png"
    cv2.imwrite(str(path), np.zeros((1500, 2000, 3), np.uint8))
    with VideoSource(str(path)) as src:
        assert src.read().shape == (960, 1280, 3)


def test_unopenable_sources_give_a_helpful_error():
    with pytest.raises(SourceError) as phone:
        VideoSource("phone", phone_url="http://127.0.0.1:9/video")
    assert "same Wi-Fi" in str(phone.value)


def test_phone_stream_mjpeg_over_http():
    """A tiny server imitates the 'IP Webcam' Android app (MJPEG at /video)."""
    jpeg = cv2.imencode(".jpg", np.full((720, 1280, 3), 90, np.uint8))[1].tobytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    time.sleep(1 / 30)
            except Exception:
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        try:
            src = VideoSource("phone", phone_url=f"http://127.0.0.1:{server.server_address[1]}/video")
        except SourceError:
            pytest.skip("this OpenCV build cannot read MJPEG over HTTP")
        with src:
            frames = [src.read() for _ in range(10)]
        assert all(f is not None and f.shape == (720, 1280, 3) for f in frames)
    finally:
        server.shutdown()
