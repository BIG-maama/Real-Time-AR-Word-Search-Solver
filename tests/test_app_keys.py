"""The keys of the application loop (window functions are replaced by fakes)."""
import json
from pathlib import Path

import cv2

from ar_wordsearch import app
from ar_wordsearch.app import PROJECT_ROOT, AppConfig

ROOT = Path(__file__).resolve().parents[1]


def _fake_window(monkeypatch, keys):
    seq = iter(keys)
    for name in ("namedWindow", "imshow", "destroyAllWindows", "destroyWindow"):
        monkeypatch.setattr(cv2, name, lambda *a, **k: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *a, **k: next(seq))


def test_s_key_saves_three_files_and_prints_the_folder(tmp_path, monkeypatch, capsys):
    _fake_window(monkeypatch, [ord("s"), 255, ord("q")])
    cfg = AppConfig(source=str(ROOT / "data/examples/example_2.jpg"), words_path=str(ROOT / "words.txt"),
                    snapshots_dir=str(tmp_path), results_dir=str(tmp_path))
    app.run(cfg)
    names = sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("snap_"))
    assert len(names) == 3 and any(n.endswith("_overlay.png") for n in names) and any(n.endswith(".json") for n in names)
    meta = json.loads(next(tmp_path.glob("snap_*.json")).read_text())
    assert (meta["grid_rows"], meta["grid_cols"]) == (12, 12) and meta["ground_truth"] is None
    assert str(tmp_path) in capsys.readouterr().out


def test_default_folders_are_inside_the_project_not_the_terminal_folder():
    cfg = AppConfig()
    assert Path(cfg.snapshots_dir) == PROJECT_ROOT / "data" / "snapshots"
    assert Path(cfg.results_dir) == PROJECT_ROOT / "results"


def test_fill_ground_truth_script(tmp_path):
    import subprocess, sys
    (tmp_path / "a.json").write_text(json.dumps({"grid_rows": 10, "grid_cols": 10, "ground_truth": None}))
    (tmp_path / "b.json").write_text(json.dumps({"grid_rows": 12, "grid_cols": 12, "ground_truth": None}))
    out = subprocess.run([sys.executable, str(ROOT / "fill_ground_truth.py"), str(tmp_path)],
                         capture_output=True, text=True, cwd=ROOT)
    assert "1 files filled, 1 skipped" in out.stdout
    assert len(json.loads((tmp_path / "a.json").read_text())["ground_truth"]) == 10
    assert json.loads((tmp_path / "b.json").read_text())["ground_truth"] is None
