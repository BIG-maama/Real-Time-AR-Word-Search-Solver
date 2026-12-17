"""Reference images for A-Z: four OpenCV Hershey fonts + optional real crops."""
import glob
import os
from functools import lru_cache
import cv2
import numpy as np

SIZE = 32
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
FONTS = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX,
         cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX]

def normalize_glyph(mask):
    """White-on-black letter -> centred SIZE x SIZE image, aspect ratio kept."""
    ys, xs = np.nonzero(mask)
    out = np.zeros((SIZE, SIZE), np.uint8)
    if len(xs) == 0:
        return out
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    scale = (SIZE - 4) / max(crop.shape)
    w = max(1, round(crop.shape[1] * scale))
    h = max(1, round(crop.shape[0] * scale))
    y, x = (SIZE - h) // 2, (SIZE - w) // 2
    out[y:y + h, x:x + w] = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)
    return out

@lru_cache(maxsize=None)
def build_templates(folder="data/templates"):
    """List of (letter, image). Extra crops are files such as data/templates/A_1.png (black on white)."""
    templates = []
    for letter in LETTERS:
        for font in FONTS:
            for thickness in (5, 9):
                canvas = np.zeros((160, 160), np.uint8)
                cv2.putText(canvas, letter, (30, 125), font, 4, 255, thickness, cv2.LINE_AA)
                templates.append((letter, normalize_glyph((canvas > 127).astype(np.uint8) * 255)))
    for path in glob.glob(os.path.join(folder, "*.png")):
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        _, mask = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        templates.append((os.path.basename(path)[0].upper(), normalize_glyph(mask)))
    return templates
