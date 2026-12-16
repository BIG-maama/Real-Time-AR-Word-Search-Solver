import pytest

from ar_wordsearch.words_io import WordsFileError, read_words_file


def _write(tmp_path, text, name="words.txt", encoding="utf-8"):
    path = tmp_path / name
    path.write_bytes(text.encode(encoding))
    return path


def test_reads_the_project_words_file():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    words = read_words_file(root / "words.txt")
    assert words == ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION", "MATRIX", "EDGE", "ROBOT"]


def test_cleaning_case_blank_lines_comments_duplicates(tmp_path):
    messages = []
    path = _write(tmp_path, "camera\n\n# comment\n  Pixel  \nPIXEL\nkern-el\n12\nfilter\nedge\n")
    assert read_words_file(path, warn=messages.append) == ["CAMERA", "PIXEL", "KERNEL", "FILTER", "EDGE"]
    assert any("duplicate" in m for m in messages)
    assert any("no English letters" in m for m in messages)


def test_bom_and_windows_line_endings(tmp_path):
    path = _write(tmp_path, "\ufeffCAMERA\r\nPIXEL\r\nKERNEL\r\nFILTER\r\nEDGE\r\n")
    assert read_words_file(path) == ["CAMERA", "PIXEL", "KERNEL", "FILTER", "EDGE"]


def test_warns_when_not_between_5_and_10_words(tmp_path):
    messages = []
    read_words_file(_write(tmp_path, "ONE\nTWO\n"), warn=messages.append)
    assert any("expects" in m for m in messages)
    messages.clear()
    read_words_file(_write(tmp_path, "\n".join(f"WORD{chr(65 + i)}" for i in range(12))), warn=messages.append)
    assert any("expects" in m for m in messages)


def test_missing_and_empty_files_raise(tmp_path):
    with pytest.raises(WordsFileError):
        read_words_file(tmp_path / "nope.txt")
    with pytest.raises(WordsFileError):
        read_words_file(_write(tmp_path, "\n# nothing\n"))


def test_not_utf8_raises(tmp_path):
    with pytest.raises(WordsFileError):
        read_words_file(_write(tmp_path, "CAMERA\nÉDGE\n", encoding="latin-1"))
