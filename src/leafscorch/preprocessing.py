"""Image loading and the background-removal step (paper Sect. 3.2 and Eq. 1-3).

Convention used everywhere in this package: images are uint8 **BGR** arrays,
as returned by ``cv2.imread``. This matches the notebook the published numbers
came from. Callers holding RGB arrays (PIL, Gradio) must convert first, see
:func:`from_rgb`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def read_image(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def from_rgb(rgb: np.ndarray) -> np.ndarray:
    """RGB or RGBA array -> BGR uint8. Transparent pixels become black,
    which is what the background-removed training images look like."""
    arr = np.asarray(rgb)
    if arr.ndim == 2:
        return cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    if arr.shape[2] == 4:
        alpha = arr[..., 3:4].astype(np.float32) / 255.0
        arr = (arr[..., :3].astype(np.float32) * alpha).astype(np.uint8)
    return cv2.cvtColor(arr[..., :3].astype(np.uint8), cv2.COLOR_RGB2BGR)


def resize(img: np.ndarray, size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    return cv2.resize(img, size)


def remove_background(bgr: np.ndarray) -> np.ndarray:
    """Optional: put a raw photo on a black background with rembg, as in the
    paper's preprocessing. The published dataset also had manual fixes, so
    rembg output on new photos is an approximation of that step."""
    try:
        from rembg import remove
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("Background removal needs `pip install rembg`.") from exc
    rgba = remove(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return from_rgb(np.asarray(rgba))


def background_fraction(bgr: np.ndarray) -> float:
    """Share of exactly-black pixels. Near zero means the background was not
    removed, so the foreground mask (Eq. 1) will cover the whole frame."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray == 0))


def extract_foreground(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Eq. 1: every non-black pixel is leaf."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = gray > 0
    foreground = cv2.bitwise_and(bgr, bgr, mask=mask.astype(np.uint8))
    return foreground, mask


def enhance(bgr: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    """Eq. 2-3: 5x5 Gaussian blur, then CLAHE on the HSV value channel."""
    blurred = cv2.GaussianBlur(bgr, (5, 5), 0)
    h, s, v = cv2.split(cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV))
    v = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(v)
    return cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2BGR)
