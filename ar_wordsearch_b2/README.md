# B2 - free-path words ("Wasla" style)

Separate from the main project: nothing in `ar_wordsearch/` is changed. Run from the project folder.

| What | Command |
|---|---|
| Main project | `python -m ar_wordsearch --source laptop --words words.txt` |
| B2 on the camera | `python -m ar_wordsearch_b2 --source laptop` |
| B2 on the test sheet | `python -m ar_wordsearch_b2 --source ar_wordsearch_b2/sheet.png` |
| Search time | `python -m ar_wordsearch_b2.bench` |
| New test sheet | `python -m ar_wordsearch_b2.make_sheet` |
| Tests | `python -m pytest ar_wordsearch_b2/tests` |

Key `n` shows the next path. A ring marks the first letter, an arrow head the last one.
Method: one backtracking search over a Trie of all words, dead ends removed beforehand (`freepath.py`).
