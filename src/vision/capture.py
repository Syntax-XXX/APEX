"""Vision: schnelles Kamera-Aufbereiten und -Grabben."""

import time
from typing import Optional, Tuple, Dict, Any

import cv2
import numpy as np


def prep(
    img: np.ndarray,
    crop: Tuple[float, float, float, float] = (0, 1, 0, 1),
    size: Tuple[int, int] = (128, 64),
) -> np.ndarray:
    """Prep an image for the vision pipeline.

    Fast path:
      - crop fractionally
      - strided downsample
      - cv2 resize with INTER_AREA
      - BGR -> RGB
    Returns numpy uint8 array of shape (size[1], size[0], 3) in RGB order.

    img is HxWx4 BGRA (from mss) or HxWx3 BGR.
    crop are fractions of height (top,bottom) and width (left,right):
      rows int(top*H):int(bottom*H), cols int(left*W):int(right*W).
    """
    # Determine number of channels
    if img.ndim == 3 and img.shape[2] == 4:
        bgra = img
        h, w = bgra.shape[:2]
    elif img.ndim == 3 and img.shape[2] == 3:
        bgr = img
        h, w = bgr.shape[:2]
    else:
        raise ValueError("img must be HxWx3 BGR or HxWx4 BGRA")

    top, bottom, left, right = crop

    # Fractional crop
    r_top = int(top * h)
    r_bottom = int(bottom * h)
    c_left = int(left * w)
    c_right = int(right * w)

    # Crop image
    if img.ndim == 3 and img.shape[2] == 4:
        cropped = bgra[r_top:r_bottom, c_left:c_right, :]
    else:
        cropped = bgr[r_top:r_bottom, c_left:c_right, :]

    h2, w2 = cropped.shape[:2]

    # Stride for fast downsample
    s = max(1, int(min(h2 / size[1], w2 / size[0]) // 2))

    # Strided view (drops alpha if present)
    if img.ndim == 3 and img.shape[2] == 4:
        # Drop alpha channel before striding
        down = cropped[::s, ::s, :3]
    else:
        down = cropped[::s, ::s, :]

    # Make contiguous
    down = np.ascontiguousarray(down)

    # Resize with INTER_AREA
    resized = cv2.resize(down, (size[0], size[1]), interpolation=cv2.INTER_AREA)

    # BGR -> RGB
    rgb = resized[..., ::-1]

    # Ensure contiguous
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)

    return rgb


def region(geom: Tuple[int, int, int, int], crop: Tuple[float, float, float, float]) -> Dict[str, int]:
    """Convert a geometry tuple and crop fractions into an mss-compatible dict.

    geom = (x, y, w, h) of the game window.
    Returns dict for mss: {'left', 'top', 'width', 'height'}.
    height = int(bottom*h) - int(top*h)
    """
    x, y, w, h = geom
    top, bottom, left, right = crop

    left_px = int(left * w)
    top_px = int(top * h)
    right_px = int(right * w)
    bottom_px = int(bottom * h)

    return {
        "left": x + left_px,
        "top": y + top_px,
        "width": right_px - left_px,
        "height": bottom_px - top_px,
    }


def find_window(pattern: str = "^BeamNG.drive - ") -> Optional[Tuple[int, int, int, int]]:
    """Find the BeamNG.drive game window using xdotool.

    Returns (x, y, w, h) or None if not found.
    Only considers windows >= 200x200.
    Picks the one with the largest area.
    """
    try:
        import subprocess
    except ImportError:
        return None

    # Search for windows matching the pattern
    result = subprocess.run(
        ["xdotool", "search", "--name", pattern],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0 or not result.stdout.strip():
        return None

    window_ids = result.stdout.strip().split("\n")
    best: Optional[Tuple[int, int, int, int]] = None
    best_area = 0

    for wid in window_ids:
        wid = wid.strip()
        if not wid:
            continue

        try:
            geo_result = subprocess.run(
                ["xdotool", "getwindowgeometry", "--shell", wid],
                capture_output=True,
                text=True,
            )
            if geo_result.returncode != 0:
                continue

            # Parse the output for X, Y, WIDTH, HEIGHT
            geo_text = geo_result.stdout
            params = {}
            for line in geo_text.splitlines():
                line = line.strip()
                if "=" in line:
                    key, val = line.split("=", 1)
                    params[key.strip()] = int(val.strip())

            x = params.get("X", 0)
            y = params.get("Y", 0)
            w = params.get("WIDTH", 0)
            h = params.get("HEIGHT", 0)

            # Skip windows smaller than 200x200
            if w < 200 or h < 200:
                continue

            area = w * h
            if area > best_area:
                best_area = area
                best = (x, y, w, h)
        except Exception:
            continue

    return best


class Grabber:
    """Capture screen region using mss."""

    def __init__(self, region: Dict[str, int]):
        """Initialize grabber with an mss region dict.

        Falls back to plain mss.mss() if the MSS class is unavailable.
        """
        try:
            from mss import MSS
            self.mss = MSS()
        except Exception:
            import mss
            self.mss = mss.mss()

        self.region = region

    def grab(self) -> np.ndarray:
        """Grab the region and return a numpy uint8 array (height, width, 4) BGRA."""
        shot = self.mss.grab(self.region)
        arr = np.frombuffer(shot.raw, np.uint8).reshape(shot.height, shot.width, 4)
        return arr

    def close(self):
        """Close the mss instance."""
        try:
            self.mss.close()
        except Exception:
            pass