"""Synthetic background-removed leaves for tests (no dataset needed)."""
import cv2
import numpy as np


def make_leaf(seed: int = 0, n_spots: int = 20, brown_fraction: float = 0.0, size: int = 224) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.uint8)
    centre = (size // 2 + int(rng.integers(-8, 8)), size // 2 + int(rng.integers(-8, 8)))
    axes = (int(rng.integers(70, 95)), int(rng.integers(50, 75)))
    hue = int(rng.integers(35, 60))
    leaf_hsv = np.uint8([[[hue, int(rng.integers(120, 220)), int(rng.integers(90, 200))]]])
    colour = cv2.cvtColor(leaf_hsv, cv2.COLOR_HSV2BGR)[0, 0].tolist()
    cv2.ellipse(img, centre, axes, float(rng.uniform(0, 180)), 0, 360, colour, -1)
    noise = rng.integers(-12, 12, img.shape, dtype=np.int16)
    leafmask = img.sum(axis=2) > 0
    img = np.where(leafmask[..., None], np.clip(img.astype(np.int16) + noise, 1, 255), 0).astype(np.uint8)
    if brown_fraction > 0:  # a dried, yellow-brown margin
        cv2.ellipse(img, centre, axes, 0, 0, int(360 * brown_fraction), (40, 110, 150), -1)
    for _ in range(n_spots):
        r = int(rng.integers(2, 7))
        x, y = int(rng.integers(40, size - 40)), int(rng.integers(40, size - 40))
        if leafmask[y, x]:
            cv2.circle(img, (x, y), r, (20, 40, int(rng.integers(110, 160))), -1)
    return img
