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

Until the files of B and C exist, `app.py` runs a stand-in that detects the grid every frame, so the
video, the grid detection and the status bar can be tested alone. When `state.py` appears,
the application uses it automatically.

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
