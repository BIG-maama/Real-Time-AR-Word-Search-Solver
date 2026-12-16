"""Opening the video window, with a clear message when OpenCV has no window support."""
import cv2

from .source import SourceError

FIX = ("OpenCV was installed WITHOUT window support (opencv-python-headless, or two OpenCV packages "
       "installed together). Fix, in Anaconda Prompt:\n"
       "    pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless\n"
       "    pip install \"opencv-python<5\"\n"
       "then restart the Spyder kernel (Consoles > Restart kernel).")


def open_window(name: str) -> None:
    try:
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    except cv2.error as exc:
        raise SourceError(FIX) from exc


def check_window_support() -> None:
    """Fail early, BEFORE the camera is opened, when OpenCV cannot show windows."""
    try:
        cv2.namedWindow("_check", cv2.WINDOW_NORMAL)
        cv2.destroyWindow("_check")
    except cv2.error as exc:
        raise SourceError(FIX) from exc
