"""Reading the list of words to search for from a plain .txt file.

File format (one word per line)::

    CAMERA
    PIXEL
    # lines starting with '#' are comments, blank lines are ignored
    kernel      <- case does not matter, it is converted to upper case

Rules (from the project description): 5 to 10 words, one per line, and the
list may contain a word that is NOT in the puzzle.
"""
from __future__ import annotations

import re
from pathlib import Path

MIN_WORDS = 5
MAX_WORDS = 10


class WordsFileError(Exception):
    """Raised when the words file is missing, unreadable or empty."""


def read_words_file(path: str | Path, warn=print) -> list[str]:
    """Return the words of `path` in file order (upper case, no duplicates).

    `warn` receives a message when the number of words is outside 5..10 or
    when a line had to be cleaned; it never stops the program for that.
    """
    path = Path(path)
    if not path.is_file():
        raise WordsFileError(f"words file not found: {path}")
    try:
        # utf-8-sig removes the BOM that Windows Notepad may add
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise WordsFileError(f"words file must be UTF-8 text: {path}") from exc

    words: list[str] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        word = re.sub(r"[^A-Za-z]", "", line).upper()
        if not word:
            warn(f"[words] line {number} ignored (no English letters): {raw!r}")
            continue
        if word != line.upper():
            warn(f"[words] line {number}: {raw!r} cleaned to {word}")
        if word in words:
            warn(f"[words] line {number}: duplicate word {word} ignored")
            continue
        words.append(word)

    if not words:
        raise WordsFileError(f"words file has no words: {path}")
    if not MIN_WORDS <= len(words) <= MAX_WORDS:
        warn(f"[words] {len(words)} words found; the project expects "
             f"{MIN_WORDS} to {MAX_WORDS}")
    return words
