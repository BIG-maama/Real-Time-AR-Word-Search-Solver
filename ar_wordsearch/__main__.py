"""python -m ar_wordsearch --source laptop --words words.txt"""
from __future__ import annotations

import argparse
import os
import sys

from .app import PROJECT_ROOT, AppConfig, run
from .source import SourceError, list_cameras
from .words_io import WordsFileError

EXAMPLES = """
examples:
  laptop camera          python -m ar_wordsearch --source laptop --words words.txt
  laptop (camera #1)     python -m ar_wordsearch --source laptop --camera-index 1 --words words.txt
  phone, stream URL      python -m ar_wordsearch --source phone --phone-url http://192.168.1.20:8080/video
  phone, virtual webcam  python -m ar_wordsearch --source phone --phone-index 1
  video / image / folder python -m ar_wordsearch --source clip.mp4   (or photo.jpg, or frames/)
  mirrored webcam        add --mirror          which cameras exist?   --list-cameras
  photo of the puzzle    python -m ar_wordsearch --capture --source laptop --run
"""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m ar_wordsearch", description="Real-time AR word search solver",
                                epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="0",
                   help="laptop | phone | camera number | http://... stream | video file | image | image folder (default 0)")
    p.add_argument("--words", default="words.txt", help="text file with one word per line (default words.txt)")
    p.add_argument("--mirror", action="store_true", help="flip the image horizontally (webcams that mirror)")
    p.add_argument("--phone-url", default=os.environ.get("AR_PHONE_URL"),
                   help="phone camera stream URL (or set the AR_PHONE_URL environment variable)")
    p.add_argument("--phone-index", type=int, default=1,
                   help="phone seen as a virtual webcam (DroidCam/Iriun/Camo): camera number (default 1)")
    p.add_argument("--camera-index", type=int, default=0, help="laptop camera number (default 0)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--debug", action="store_true", help="start with the debug panel on")
    p.add_argument("--loop", action="store_true", help="repeat a video file / image folder")
    p.add_argument("--no-display", action="store_true", help="no window (tests, servers)")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = never)")
    p.add_argument("--results-dir", default=str(PROJECT_ROOT / "results"))
    p.add_argument("--snapshots-dir", default=str(PROJECT_ROOT / "data" / "snapshots"))
    p.add_argument("--save-video", default=None, help="write the processed video to this .mp4 file")
    p.add_argument("--illumination", default="background", choices=["background", "clahe", "none"],
                   help="light correction applied to every frame")
    p.add_argument("--capture", action="store_true",
                   help="take a photo of the puzzle with the camera (SPACE) and save it, instead of running live")
    p.add_argument("--auto-capture", action="store_true", help="with --capture: shoot automatically when the grid is sharp and steady")
    p.add_argument("--run", action="store_true", help="with --capture: start the application on the photo afterwards")
    p.add_argument("--list-cameras", action="store_true", help="show the cameras the computer can open and exit")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_cameras:
        cams = list_cameras()
        if not cams:
            print("no camera found")
            return 1
        for index, w, h in cams:
            print(f"camera #{index}: {w}x{h}")
        print("laptop camera is usually #0; a phone used as a webcam appears as #1 or higher.")
        return 0
    cfg = AppConfig(source=args.source, words_path=args.words, mirror=args.mirror, phone_url=args.phone_url,
                    phone_index=args.phone_index, camera_index=args.camera_index, width=args.width,
                    height=args.height, display=not args.no_display, debug=args.debug,
                    max_frames=args.max_frames, loop=args.loop, results_dir=args.results_dir,
                    snapshots_dir=args.snapshots_dir, save_video=args.save_video,
                    illumination=args.illumination)
    try:
        if args.capture:
            from .capture import capture_photo
            photo = capture_photo(cfg, auto=args.auto_capture)
            if photo is None:
                return 1
            if not args.run:
                return 0
            cfg.source, cfg.mirror = str(photo), False       # the photo is already in the right orientation
        return run(cfg)
    except (SourceError, WordsFileError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
