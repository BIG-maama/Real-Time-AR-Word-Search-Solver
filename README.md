# Real-Time AR Word Search Solver

Computer Vision course project (Damascus University). Classical Computer Vision only:
Python, OpenCV and NumPy. No machine learning, no OCR libraries.

Python 3.10 or newer. Install: `pip install -r requirements.txt`

## Run (one command)

```
python -m ar_wordsearch --source laptop --words words.txt
```

`--words` is a plain text file, **one word per line** (5 to 10 words; the list may hold a
word that is not in the puzzle). Blank lines and lines starting with `#` are ignored, upper or
lower case both work. See `words.txt`.

### Where the video comes from (`--source`)

| What | Command |
|---|---|
| **Laptop camera** | `--source laptop` (use `--camera-index 1` if you have two cameras) |
| **Phone camera, as a network stream** | `--source phone --phone-url http://<phone-ip>:8080/video` |
| **Phone camera, as a virtual webcam** | `--source phone --phone-index 1` |
| Any stream URL | `--source http://192.168.1.20:4747/video` (or `rtsp://...`) |
| Video file / one image / folder of images | `--source clip.mp4`, `--source photo.jpg`, `--source frames/` |
| A camera by number | `--source 0` |

Which cameras does the computer see? `python -m ar_wordsearch --list-cameras`

Webcams often give a mirror image: add `--mirror` (key `m` switches it while running).
The flip is done first of all, so the letters are never read mirrored.

#### Using the phone

The phone and the computer must be on the **same Wi-Fi**.

* **Android, "IP Webcam" app:** start the server in the app; it shows an address such as
  `http://192.168.1.20:8080`. Use `--phone-url http://192.168.1.20:8080/video`.
* **Android/iPhone, "DroidCam":** the stream is `http://<phone-ip>:4747/video`. With the DroidCam
  PC client the phone also appears as a virtual webcam: use `--phone-index N`.
* **Iriun, Camo, EpocCam or Continuity Camera (Mac):** these appear as a normal webcam; find its
  number with `--list-cameras` and use `--phone-index N`.
* You can store the address once: `set AR_PHONE_URL=http://192.168.1.20:8080/video` (Windows) or
  `export AR_PHONE_URL=...` (Linux/macOS), then just `--source phone`.

Network frames are read in a background thread that keeps only the newest frame, so the picture
does not lag behind the paper. If the stream drops, the program tries to reconnect.

### Take a photo of the puzzle with the camera, then solve it

```
python -m ar_wordsearch --capture --source laptop --run
python -m ar_wordsearch --capture --source phone --phone-url http://192.168.1.20:8080/video --run
```

A preview opens and tells you if the grid is found ("Grid 10x10 found"). Press **SPACE** to shoot
(`--auto-capture` shoots by itself when the grid is sharp and steady). The photo and a `.json`
file go to `data/snapshots/`. With `--run` the application starts on the photo at once; without
it, solve the photo later: `python -m ar_wordsearch --source data/snapshots/photo_XXXX.png --words words.txt`.
A photo taken with the phone's own camera app works too: copy it to the computer and use it as `--source photo.jpg`.

### Keys

| Key | Action |
|---|---|
| `q` / `ESC` | quit |
| `SPACE` | pause / continue |
| `s` | save a snapshot (click the video window first so it has the keyboard focus). Saved in `data/snapshots/` of the PROJECT folder: `snap_..png` = the camera frame (not a screenshot), `_overlay.png` = with the drawing, `.json` = detected grid + empty `ground_truth` (fill it with `python fill_ground_truth.py`). A green message appears on the picture and the folder is printed in the terminal |
| `d` | debug panel: time of each stage, grid size, corners, mini view of the warped grid |
| `r` | reset (forget the sheet, search again) |
| `m` | mirror on / off |

Other options: `--debug`, `--no-display`, `--max-frames N`, `--loop`, `--save-video out.mp4`,
`--illumination background|clahe|none`, `--results-dir`, `--snapshots-dir`.
On exit the program prints the **median FPS** and writes every frame time to `results/fps.csv`
(the project requires 15 FPS or more at 1280x720).

## What is in the package

| File | Role | Owner |
|---|---|---|
| `source.py` | laptop / phone / file / folder input, mirror | A |
| `words_io.py` | reads the words `.txt` file | A |
| `preprocess.py` | gray, light correction, blur flag, `binarize` | A |
| `detect.py`, `grid.py` | find the grid, count rows/columns, warp, cell map | A |
| `statusbar.py`, `app.py`, `__main__.py` | status bar, main loop, command line | A |
| `templates.py`, `reader.py`, `search.py`, `voting.py` | letters, search, voting | B |
| `state.py`, `tracking.py`, `occlusion.py`, `overlay.py` | state machine, tracking, AR drawing | C |
| `scratch/` | T6 modules written with NumPy only | A, B, C |

`app.py` uses the state machine (`state.py`) with the reader and search of B.

The snapshots used for the measurements (`data/snapshots/`, pictures and `.json` ground truth) are not
in the repository; they are handed in separately.

## How the grid is found (T2)

1. Work on a copy 640 px wide; find convex quadrilaterals (adaptive threshold + Canny contours).
2. For each one, warp it, keep letter-sized blobs and test whether their centres form a **regular
   lattice** of rows and columns. The paper edge (bigger, but with a title and a word list) scores lower
   than the real grid, so the biggest quadrilateral is not chosen by size.
3. Rows and columns are counted from the **projection profile** (auto-correlation of the ink per
   column/row) and from clustering of the letter centres; the count with the best lattice fit wins.
4. The lattice gives the exact cell pitch, so the grid corners are refined to sub-pixel accuracy.
5. If no quadrilateral contains a letter lattice the answer is `None` ("no grid").

## Tests and experiments

```
python -m pytest tests -q
python -m experiments.filters        # Gaussian/Median/Bilateral + PSNR, Motion Blur -> results/
python -m experiments.thresholds     # Otsu vs Adaptive on uneven light       -> results/
```

## Part C: tracking, stability and AR drawing (T4, T5, C-part of T6)

Owner: **C**. Files: `state.py`, `tracking.py`, `occlusion.py`, `overlay.py`,
`experiments/limits.py`, `experiments/c_tables.py`, `tests/synth.py` and `tests/synth_motion.py` (the `plant` option), `scratch/homography.py`, `scratch/morphology.py`,
`scratch/check_c.py`.

### What this part does (in one paragraph)

A and B work on one frame. C makes the system work on a **live video**: it decides what to do in each
frame (state machine), follows the paper between full grid detections (tracking), checks every frame that the
drawn grid really sits on the letters (alignment check), finds the cells that a hand or pen covers
(occlusion), and draws the found words on the paper (overlay). Reading letters and searching words are NOT
done in every frame; C calls B only when needed.

### What the others need to know (the contract)

| Function / class | Use |
|---|---|
| `StateMachine(words, backend=None).step(packet)` | Call once per frame. Returns `(state, matches, grid, covered)`. |
| `StateMachine.reset()` | Forget the sheet and go back to SEARCH (key `r`, or a new sheet). |
| `draw_overlay(frame, grid, matches, covered)` | Draws IN PLACE on the camera frame, returns `None`. |
| `reset_overlay()` | Clears the overlay cache (not called by the application at the moment). |
| `StateMachine.full_detection_ratio` | Share of TRACK frames that needed a full detection (must be 20 % or less). |
| `StateMachine.timings`, `.transitions` | Time per stage (for the debug panel) and the list of state changes. |

* `matches` has the same order as `words.txt`, so word `i` has colour `word_color(i)` in the status bar (A)
  and in the line (C).
* `covered` is a `set[(row, col)]` in the coordinates of the warped grid (see `contracts.py`).
  B's `Voter.add(reading, covered)` ignores those cells; `draw_overlay` does not draw over them.
* If `grid` is `None` there is nothing to draw (state SEARCH, or the sheet is not visible).
* C needs from A: `detect_grid`, `warp_grid`, `Preprocessor` (gray, `is_blurry`). C needs from B:
  `read_grid`, `detect_rotation`, `search_words`, `Voter`. They are found automatically by `Backend.default()`.
* The words file must hold 5 to 10 words (the application prints a warning otherwise).

### The five states

| State | Meaning | Goes to |
|---|---|---|
| SEARCH | no sheet; full detection (A) | LOCK as soon as a grid is found |
| LOCK | grid found, waiting for a sharp, steady picture (a few frames) | READ |
| READ | letters are read (B, in a background thread) and voted; rotation is found once; words are searched | TRACK when the vote is stable and the search is done |
| TRACK | follow the sheet with the tracker, draw the overlay | LOST when tracking fails |
| LOST | sheet lost; the predicted pose is drawn for a few frames, the grid is detected again | back to TRACK if it is the same sheet, else SEARCH |

Any state goes to SEARCH on key `r` or when a different sheet is recognised (other letters or another grid size).
The numbers (frames to wait, thresholds) are in `StateConfig` at the top of `state.py`. They were **tuned by hand**
for a phone camera at 12 to 15 FPS and for a hand-held sheet; they are not the result of a systematic search.

Rules the state machine keeps:
* A **blurred** frame (`packet.is_blurry`) is never used for reading; after `blur_patience` frames it works with what it has.
* The letters are read in READ and re-checked from time to time in TRACK (in a background thread). The word search
  runs again only when the letter matrix changes.
  (`read_only_when_steady` is `False` in the current setting: the letters are also read while the paper moves slowly,
  only blurred frames are skipped. Set it to `True` to read only when the corners are steady.)
* Full detection runs in SEARCH and LOST, to confirm or refine the pose in LOCK and TRACK, and when tracking or
  alignment fails (limit: 20 % of the TRACK frames).
* If no word is found after the retries, the grid is detected again (once).
* Nothing is hard-coded to a grid size: rows and columns always come from the detection.

#### What the state machine does in addition (dynamic version)

* **Alignment check every frame:** the rectified grid is compared with a reference taken when the paper was locked
  (masked NCC). If the pose is off by a fraction of a cell (Lucas-Kanade can snap to the next letter of a repetitive
  grid) the grid is detected again and the pose is corrected at once, without reading the letters again. A weak
  alignment is refined by direct image alignment (ECC). In LOCK, READ and TRACK the words are hidden when the alignment score is low or tracking has failed for more than 3 frames; during a short failure or LOST a predicted (unverified) pose is drawn for a few frames.
* **Relocalization keeps the orientation:** after a fast move or a short loss the 4 corner labellings are tried against
  the reference, so the found words stay valid.
* **Coasting:** while tracking fails, the tracker predicts the pose from the corner velocity and the overlay follows
  the prediction for a few frames instead of staying where the paper was.
* **New sheet:** if the letters differ from the reference (or the grid size changes) for several frames, a new sheet
  is assumed and a new reading starts.
* A first answer comes after ONE reading; later readings add votes and improve it.

### How tracking works (`tracking.py`)

1. Good points on the grid (`goodFeaturesToTrack`) are followed with Lucas-Kanade optical flow
   (`calcOpticalFlowPyrLK`) with a forward-backward check.
2. `findHomography` with RANSAC gives the new pose; a pose that is not a sane quadrilateral or has a high
   reprojection error is rejected.
3. The corner velocity is predicted and used as the first guess of LK, so a fast sheet is still followed.
4. If LK fails, ORB features against the reference grid are the fallback, then a new full detection.
5. The corners are smoothed over time (`CornerSmoother`) so the lines do not shake.

### How occlusion works (`occlusion.py`)

`OcclusionDetector.update(grid, is_blurry)` compares every cell with its reference saved at reading
time (contrast and normalised correlation). A cell with no letter contrast, or that no longer matches its
reference for a few frames, is covered. Thin letters (I, L) have little ink, so a cell that still matches its
reference is never called covered. The detector freezes on blurred frames and while the paper moves (corners shift by more than 5 % of a cell per frame). It also reports
`content_changed` (cells whose letters look different, which a hand does not cause) so that a swapped sheet is noticed.

### How the overlay works (`overlay.py`)

A canvas the size of the warped grid gets one thick, semi-transparent, round-ended line per found word
(through the cell centres, colour `word_color(i)`). The canvas is projected onto the frame with the
**inverse homography** `grid.H_inv`, so the line stays on the letters for any rotation, tilt and distance.
It is redrawn only when the matches or `covered` change. A lone covered cell is ignored (a hand covers
a group). Words found with doubt are drawn paler. `projection_error(grid, true_corners)` gives the
reprojection error in pixels.

### T6 modules (NumPy only, no OpenCV inside)

* `scratch/homography.py`: DLT with coordinate normalization, 4-point solution, RANSAC.
* `scratch/morphology.py`: erosion, dilation, opening, closing (and gradient).
* `python -m scratch.check_c` compares both with OpenCV on the project data and writes
  `results/homography_check.json` and `results/morphology_check.json`.

### How to run part C

Part C has no separate program: `state.py` is the "brain" of the application, and `app.py` (A) uses it
automatically. So to see part C working, run the normal application.

**1. Live camera (the real thing)**

```
python -m ar_wordsearch --source laptop --words words.txt --debug
python -m ar_wordsearch --source phone --phone-url http://<phone-ip>:8080/video --words words.txt --debug
```

Hold the printed sheet in front of the camera and watch the top of the picture:

| You see | It means |
|---|---|
| state `SEARCH`, then `LOCK`, then `READ` | grid found, waiting for a steady picture, letters being read |
| state `TRACK` + coloured lines on the letters | the paper is followed, words are drawn on it |
| lines stop at your hand | `covered` works: put a hand or pen over part of the grid |
| state goes to `LOST`, then back | the sheet was lost or moved too fast, and was found again |

Keys: `d` debug panel (time of each stage, shows the cost of tracking and overlay), `r` reset (back to SEARCH),
`m` mirror, `s` snapshot, `SPACE` pause, `q` quit. Add `--save-video out.mp4` to record what the app shows
(useful for the demo video).

**2. A video file or photo instead of the camera**

```
python -m ar_wordsearch --source clip.mp4 --words words.txt --debug
python -m ar_wordsearch --source clip.mp4 --words words.txt --no-display --max-frames 300
```

`--no-display --max-frames N` runs without a window and prints the median FPS at the end (also written to `results/fps.csv`).

### How to run the experiments and tests of C

```
python -m experiments.limits          # C5 (smallest cell, tilt, speed, tracking video)
python -m experiments.c_tables        # C3, C6, C7, C11 tables (about 5-8 minutes)
python -m scratch.check_c             # C12, C13 (T6 vs OpenCV)
python -m pytest tests/test_tracking.py tests/test_overlay.py tests/test_scratch_c.py \
                 tests/test_integration_c.py tests/test_dynamic_tracking.py -q
```

Times depend on the computer. The reader of B works in a background thread, so the number of frames needed
to reach TRACK changes a little from run to run (about 30 frames in `experiments/limits.py`). The experiments
therefore show the still sheet until the machine reaches TRACK, and only then start the movement.

The synthetic sheets of the experiments **contain the words of the list** (`plant=` in `tests/synth.py` and
`tests/synth_motion.py`, default `None` = random letters as before). With random letters the word search finds nothing,
and the state machine goes back from READ to SEARCH instead of reaching TRACK.

### Results of C (`results/`)

| File | Content |
|---|---|
| `tracking_stats.csv` | share of frames with a full detection, per phase of the test video (C3) |
| `reprojection.csv` | reprojection error of the overlay at the corners and cell centres (C11) |
| `occlusion.csv` | synthetic hand on a 10x10 grid: is tracking kept, quality of `covered` (C6) |
| `lighting.csv` | gain and uneven light x illumination method: detection and reading (C7) |
| `limits_cell.csv`, `limits_tilt_x.csv`, `limits_tilt_y.csv` | smallest cell and largest tilt (C5) |
| `limits_speed.csv` | fastest movement: share of frames in TRACK and share with the grid really on the paper (C5) |
| `limits_track.csv`, `limits_summary.json` | tracking video frame by frame, and the summary of all limits (C5) |
| `homography_check.json`, `morphology_check.json` | T6 comparison with OpenCV (C12, C13) |

These numbers come from a **synthetic** video (`tests/synth_motion.py`), where the true corners and letters
are known. Live-camera numbers must still be measured on paper.

Results of the simulation:

* Full detections in TRACK: about 1.7 % of the TRACK frames (limit 20 %).
* Mean tracking error 0.17 px (max 0.83 px); mean reprojection error 0.17 px at the corners and 0.10 px at the cell centres.
* The state machine alone (without the reader) needs about 15 ms per frame in TRACK (about 66 FPS); this is not the
  speed of the full application, see `results/fps.csv`.
* Hand over a 10x10 grid: TRACK was reached before the hand appeared in every run, tracking was kept in 100 % of the
  30 frames with the hand, no full detection was needed, and the F1 score of `covered` was between 0.89 and 0.97.
  The `hand_fraction_%` values (10 to 40) are the width of the hand relative to the grid; the cells actually covered
  are 6 to 24 %.
* Smallest cell that is still read correctly (100 % pass): 20 px. Largest tilt: 60 degrees around the horizontal
  axis and 65 degrees around the vertical axis.
* **Fastest movement** (the sheet slides sideways, with motion blur of speed/2 px): the grid sits on the paper in
  100 % of the frames up to 10 px per frame, 93 % at 20 px, 60 % at 30 px, 27 % at 45 px, 47 % at 60 px and 0 % at
  90 px. In this run the limit is about **20 px per frame**; repeated runs on another computer gave only 60 % at 20 px,
  so the safe limit is between 10 and 20 px per frame (about 300 to 600 px per second at 30 FPS).
  Important: the state stays `TRACK` (100 % of the frames at every speed) even when the grid is already off the paper,
  so the state alone does not prove that the pose is right. "On the paper" here means the corners of the returned grid are
  closer than a quarter of a cell to the true corners.
* In the tracking video of `limits_summary.json` the machine is in TRACK in 77 % of the frames (the rest is the warm-up).
  In `tracking_stats.csv` the share of TRACK frames over the whole video is lower, because the first still phase is
  spent mostly in LOCK and READ; the full-detection share is therefore computed only over the TRACK frames.

### Known limits of C

* A sheet that moves faster than about 10 to 20 px per frame (with motion blur) is no longer followed accurately: the
  state can stay `TRACK` while the lines are off the letters, until the alignment check corrects the pose.
  A very fast sheet is lost and the system detects the grid again.
* A hand covering more than about 45 % of the grid delays the first reading (for the first 15 frames of READ), then
  the letters are read anyway. In TRACK the letters are not re-checked while more than 20 % of the cells are covered,
  unless the letters look changed. Tracking continues while enough points stay visible.
* Strong tilt makes the cells small and the reading worse (see `limits_tilt_*.csv`).
* If two sheets with the same letters are swapped quickly, they are treated as the same sheet.

## Person B: letter reading, word search, voting

Person B takes the rectified grid from Person A (one 64x64 cell per letter) and returns, for every word,
whether it was found, which cells it covers and in which direction.

### Files

| File | What it does |
|---|---|
| `ar_wordsearch/templates.py` | Letter templates A-Z: 4 OpenCV Hershey fonts (SIMPLEX, DUPLEX, COMPLEX, TRIPLEX) x 2 thicknesses, cropped and scaled to 32x32 with the aspect ratio kept. Optional real letter crops from `data/templates/*.png`. |
| `ar_wordsearch/reader.py` | Cell cleaning (margin crop, empty-cell test, Otsu, connected components), template matching (zero-mean normalised correlation, same value as `TM_CCOEFF_NORMED`, shifts up to +-2 px, whole grid in one matrix product), top-3 candidates per cell, hole-count feature, orientation by trying the 4 rotations. |
| `ar_wordsearch/search.py` | `load_words`, 8-direction search, repeated words, crossing words, palindromes, tolerant search (1-2 substitutions from the 2nd/3rd candidates, margin 0.08) marked "found with doubt". A missing word stays missing (ROBOT). |
| `ar_wordsearch/voting.py` | `Voter`: sums the scores of the last 7 readings per cell, ignores cells covered by the hand, stable after 4 frames. `is_new_sheet` (more than 35 % of letters differ). `changed` flag so the search only re-runs when the letter matrix changes. |
| `experiments/confusion.py` | Reading accuracy (B12) and confusion matrix (B4), with and without the hole check. |
| `experiments/font_test.py` | Accuracy on 10x10 random-letter sheets drawn in 9 different fonts (needs `pip install pillow`). |
| `experiments/make_templates.py` | Cuts real letters out of a printed sheet into `data/templates/`. |
| `experiments/bench_reader.py` | Reader speed benchmark, writes `results/bench_<name>.json`. |
| `scratch/ncc.py` | T6: NCC / ZNCC / SSD template matching in NumPy only (direct and FFT engines). |
| `scratch/components.py` | T6: Connected Components Labeling in NumPy only (horizontal runs + union-find). |
| `scratch/check_b.py` | Compares both T6 modules with OpenCV, writes `results/ncc_check.json` and `results/components_check.json`. |
| `tests/test_reader.py`, `test_search.py`, `test_voting.py`, `test_accuracy.py`, `test_words.py`, `test_scratch_b.py` | Unit tests for the files above. |

### How to run

```
python -m pytest tests/test_reader.py tests/test_search.py tests/test_voting.py tests/test_scratch_b.py -q
python -m scratch.check_b                 # T6-B vs OpenCV
python -m experiments.confusion           # results/confusion.csv, results/reading_accuracy.csv
pip install pillow
python -m experiments.font_test           # accuracy on 9 fonts
```

### Results (details in the report)

* Example sheets: 99/100 letters (example_1, also rotated 180 degrees) and 143/144 (example_2); 8 of 9 words found, ROBOT is correctly not found.
* The hole check raises example_2 from 137 to 143 correct letters.
* 9 different fonts: 94.6 % (851 of 900 letters, 92.9 % without the hole check, `results/font_accuracy.csv`). Weakest: J (read as I), Q (read as O).
* Reading a 10x10 grid takes about 29 ms, 12x12 about 42 ms; finding the rotation (4 readings) about 120-170 ms, once.

### Known limits

* Templates come from Hershey fonts only; heavy serif or italic fonts are weaker (lowest in the 9-font test: Segoe UI 90 %).
* J is the weakest letter; a word containing J can be lost.
* `HOLE_PENALTY` (0.06), the tolerant-search margin (0.08) and the voting window (7) were chosen by hand, not searched systematically.
* Reading needs cells larger than about 20 px and a good warp from Person A.
