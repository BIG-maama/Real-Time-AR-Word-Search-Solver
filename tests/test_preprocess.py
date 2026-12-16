import cv2
import numpy as np

from ar_wordsearch.preprocess import Preprocessor, binarize, normalize_background, preprocess
from experiments.thresholds import f1, lighting
from tests.synth import make_sheet


def _sheet_gray():
    sheet, _, _ = make_sheet(10, 10, seed=1)
    return cv2.cvtColor(sheet, cv2.COLOR_BGR2GRAY)


def test_preprocess_returns_a_full_packet():
    frame = cv2.cvtColor(_sheet_gray(), cv2.COLOR_GRAY2BGR)
    packet = preprocess(frame, 7, 1.5)
    assert packet.gray.shape == frame.shape[:2] and packet.index == 7 and packet.timestamp == 1.5
    assert packet.frame is frame


def test_background_normalization_flattens_a_light_gradient():
    gray = _sheet_gray()
    uneven = lighting(gray, "gradient_55%")
    paper = (slice(10, 50), slice(10, 790))                       # empty paper strip above the title
    assert uneven[paper].std() > 20
    assert normalize_background(uneven)[paper].std() < 5


def test_otsu_fails_on_shadow_but_normalization_fixes_it():
    gray = _sheet_gray()
    ref = binarize(gray, "otsu")
    shadow = lighting(gray, "soft_shadow")
    assert f1(ref, binarize(shadow, "otsu")) < 0.6
    assert f1(ref, binarize(normalize_background(shadow), "otsu")) > 0.95
    assert f1(ref, binarize(shadow, "adaptive")) > 0.9


def test_blur_flag_needs_sharp_history_then_catches_motion_blur():
    frame = cv2.cvtColor(_sheet_gray(), cv2.COLOR_GRAY2BGR)
    pre = Preprocessor()
    assert not any(pre(frame).is_blurry for _ in range(8))
    blurred = cv2.GaussianBlur(frame, (0, 0), 6)
    assert pre(blurred).is_blurry
    assert not pre(frame).is_blurry
