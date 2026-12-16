"""Taking a photo of the puzzle and feeding it to the application."""
import json
from pathlib import Path

import cv2

from ar_wordsearch.__main__ import main
from ar_wordsearch.app import AppConfig
from ar_wordsearch.capture import capture_photo

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = str(ROOT / "data" / "examples" / "example_2.jpg")


def test_auto_capture_saves_photo_and_metadata(tmp_path):
    cfg = AppConfig(source=EXAMPLE, display=False, snapshots_dir=str(tmp_path))
    photo = capture_photo(cfg, auto=True, timeout=60)
    assert photo is not None and photo.exists() and cv2.imread(str(photo)) is not None
    meta = json.loads(photo.with_suffix(".json").read_text())
    assert (meta["grid_rows"], meta["grid_cols"]) == (12, 12) and meta["ground_truth"] is None


def test_command_line_capture_then_run(tmp_path, capsys):
    code = main(["--capture", "--auto-capture", "--run", "--no-display", "--max-frames", "5",
                 "--source", EXAMPLE, "--words", str(ROOT / "words.txt"),
                 "--snapshots-dir", str(tmp_path), "--results-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0 and "photo saved" in out and "[fps]" in out
    assert (tmp_path / "fps.csv").exists()


def test_capture_without_window_needs_auto(tmp_path):
    import pytest
    with pytest.raises(RuntimeError):
        capture_photo(AppConfig(source=EXAMPLE, display=False, snapshots_dir=str(tmp_path)), auto=False)


def test_missing_window_support_gives_a_clear_error(monkeypatch, capsys):
    import cv2

    def broken(*args, **kwargs):
        raise cv2.error("The function is not implemented. Rebuild the library with Windows, GTK+ 2.x or Cocoa support")

    monkeypatch.setattr(cv2, "namedWindow", broken)
    opened = []
    import ar_wordsearch.app as app
    real = app.VideoSource
    monkeypatch.setattr(app, "VideoSource", lambda *a, **k: opened.append(1) or real(*a, **k))
    code = main(["--source", EXAMPLE, "--words", str(ROOT / "words.txt"), "--max-frames", "2"])
    assert code == 2 and "opencv-python-headless" in capsys.readouterr().err
    assert not opened, "the source must not be opened when the window cannot be created"
