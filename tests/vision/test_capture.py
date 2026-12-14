"""Spezifikation Bildaufbereitung (rein, ohne Bildschirm)."""
import numpy as np
from vision import capture


def test_prep_bgra_to_rgb_and_size():
    img = np.zeros((100, 200, 4), np.uint8)
    img[..., 0] = 255                                  # BGRA: blau
    out = capture.prep(img, crop=(0, 1, 0, 1), size=(128, 64))
    assert out.shape == (64, 128, 3) and out.dtype == np.uint8
    assert out[..., 2].min() == 255 and out[..., 0].max() == 0     # RGB: blau = Kanal 2


def test_prep_bgr_3channel():
    img = np.zeros((64, 128, 3), np.uint8)
    img[..., 2] = 200                                  # BGR: rot
    out = capture.prep(img, crop=(0, 1, 0, 1), size=(128, 64))
    assert out[..., 0].min() == 200 and out[..., 2].max() == 0


def test_prep_crop():
    img = np.zeros((100, 200, 3), np.uint8)
    img[50:, :, :] = 200
    out = capture.prep(img, crop=(0.5, 1.0, 0, 1), size=(128, 64))
    assert out.min() == 200


def test_prep_left_right_preserved_from_big_image():
    img = np.zeros((1000, 1920, 3), np.uint8)
    img[:, 960:] = 255
    out = capture.prep(img, crop=(0, 1, 0, 1), size=(128, 64))
    assert out.shape == (64, 128, 3)
    assert out[:, :60].max() == 0 and out[:, 68:].min() == 255


def test_prep_is_fast_for_big_images():
    import time
    img = np.random.randint(0, 255, (1007, 1918, 4), np.uint8)
    capture.prep(img, crop=(0, 1, 0, 1), size=(128, 64))
    t = time.perf_counter()
    for _ in range(10):
        capture.prep(img, crop=(0, 1, 0, 1), size=(128, 64))
    assert (time.perf_counter() - t) / 10 < 0.004


def test_region_from_geometry():
    r = capture.region((1920, 28, 1918, 1007), crop=(0.4, 1.0, 0.1, 0.9))
    assert r == {"left": 1920 + int(0.1 * 1918), "top": 28 + int(0.4 * 1007),
                 "width": int(0.9 * 1918) - int(0.1 * 1918), "height": 1007 - int(0.4 * 1007)}
