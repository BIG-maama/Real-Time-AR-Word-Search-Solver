# AI_LOG.md - use of AI assistants (Person A)

The project allows AI coding assistants only if they are documented here, and every line
handed in must be understood by its author. Fill in the last two columns yourself after
reading and testing each part.

| Task | Tool | What was asked | What was accepted | What was rejected / changed and why | How it was checked |
|---|---|---|---|---|---|
| A1 source.py (laptop, phone, files, mirror) | Claude | first draft | | | tests/test_source.py, test with a local MJPEG server |
| A2 app.py (loop, keys, timings) | Claude | first draft | | | run with --no-display |
| A3 detection on a small copy | Claude | first draft | | | tests/test_grid.py |
| A4 preprocess.py | Claude | first draft | | | tests/test_preprocess.py |
| A5 / A7 experiments/filters.py | Claude | first draft | | | results/filters.csv, motion_blur.csv |
| A6 experiments/thresholds.py | Claude | first draft | | | results/thresholds.csv |
| A9-A15 detect.py, grid.py | Claude | first draft | | | tests/test_grid.py, 160 synthetic scenes |
| A16 statusbar.py | Claude | first draft | | | tests/test_statusbar.py, visual check |
| A17 __main__.py | Claude | first draft | | | --help, error messages |
| A19 scratch/warping.py | Claude | first draft | | | tests/test_scratch_a.py (vs cv2.warpPerspective) |
| T6-A scratch/check_a.py | AI assistant | checker vs cv2.warpPerspective + JSON | | | tests/test_scratch_a.py, results/warping_check.json |
| T1 experiments/accuracy.py, common.py, filters.py | AI assistant | fix: `reader_accuracy` was NaN in every row (the reader was imported but never called) | | | tests/test_accuracy.py; re-run `python -m experiments.filters` |
| T6-B scratch/ncc.py | AI assistant | first draft (ZNCC/NCC/SSD, FFT and direct engines) | | | tests/test_scratch_b.py, results/ncc_check.json (vs cv2.matchTemplate) |
| T6-B scratch/components.py | AI assistant | first draft (run-based labeling + union-find) | | | tests/test_scratch_b.py, results/components_check.json (vs cv2.connectedComponentsWithStats) |
| T6 T6_answers.md | AI assistant | draft answers for the 5 modules | | | numbers re-measured with check_b.py / check_c.py; rewrite in own words |
