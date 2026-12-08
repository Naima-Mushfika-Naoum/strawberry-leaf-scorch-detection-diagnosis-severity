"""Module-2 handcrafted symptom measurements (paper Sect. 4.2.1, 4.2.2, 4.2.4).

Each function reproduces the logic of the evaluation notebook that produced
the published results. Where the notebook and the paper's equations differ,
the notebook's behaviour is kept and the difference is listed in
docs/IMPLEMENTATION_NOTES.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

from .config import Config
from .preprocessing import enhance, extract_foreground

GLCM_FEATURES = ("contrast", "homogeneity", "energy", "correlation", "dissimilarity", "entropy")


# --------------------------------------------------------------------------
# 4.2.1  Leaf greenness and infection level
# --------------------------------------------------------------------------
def green_peak(bgr: np.ndarray, window=(25, 85)) -> int:
    """Eq. 4: dominant hue inside the green window."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0], None, [180], [0, 180])
    lo, hi = window
    return int(np.argmax(hist[lo:hi]) + lo)


def lower_green_bound(peak: int) -> int:
    """Eq. 5 (C1 = 25, C2 = 30, C3 = 35)."""
    if peak <= 29:
        return 25
    if 30 <= peak <= 34:
        return peak
    if 35 <= peak <= 39:
        return 30
    if 40 <= peak <= 43:
        return 35
    if 44 <= peak <= 50:
        return 25
    return 30  # peak >= 51


def green_mask(bgr: np.ndarray, peak: int, cfg: Config) -> np.ndarray:
    """Eq. 6-7."""
    lower = np.array([lower_green_bound(peak), *cfg.green_sv_min], dtype=np.uint8)
    upper = np.array([cfg.green_hue_window[1], 255, 255], dtype=np.uint8)
    return cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), lower, upper)


def split_regions(bgr: np.ndarray, mask: np.ndarray, kernel_size: int = 5):
    """Eq. 8-11: open + close the green mask, then cut out both regions."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    refined = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    green = cv2.bitwise_and(bgr, bgr, mask=refined)
    non_green = cv2.bitwise_and(bgr, bgr, mask=cv2.bitwise_not(refined))
    return green, non_green, refined


def area_percentages(mask: np.ndarray, fg_mask: np.ndarray):
    """Eq. 12-16. Returns (% green, % non-green) of the leaf area."""
    total = int(np.sum(fg_mask > 0))
    if total == 0:
        return 0.0, 0.0
    green_area = int(np.sum(mask > 0))
    non_green_area = int(np.sum((fg_mask > 0) & (mask == 0)))
    return 100.0 * green_area / total, 100.0 * non_green_area / total


def greenness_label(pct_green: float, cuts=(40.0, 75.0)) -> str:
    """Eq. 17."""
    lo, hi = cuts
    if pct_green <= lo:
        return "High stress"
    if pct_green <= hi:
        return "Medium stress"
    return "Low stress"


def infection_label(pct_non_green: float, cuts=(25.0, 55.0)) -> str:
    """Eq. 18."""
    lo, hi = cuts
    if pct_non_green <= lo:
        return "Slightly-infected"
    if pct_non_green <= hi:
        return "Moderately-infected"
    return "Highly-infected"


GREENNESS_TO_STAGE = {"Low stress": "Early_Stage", "Medium stress": "Medium_Stage", "High stress": "Severe_Stage"}
INFECTION_TO_STAGE = {"Slightly-infected": "Early_Stage", "Moderately-infected": "Medium_Stage", "Highly-infected": "Severe_Stage"}


# --------------------------------------------------------------------------
# 4.2.2  Spot density
# --------------------------------------------------------------------------
def spot_mask(bgr: np.ndarray, cfg: Config) -> np.ndarray:
    """Eq. 19-25: union of brown, red and reddish-brown HSV ranges."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    combined = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in cfg.spot_hsv_ranges.values():
        combined |= cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))
    return combined


def spot_density(bgr: np.ndarray, spots: np.ndarray) -> float:
    """Eq. 26-29: spot pixels / leaf pixels (leaf = HSV value >= 1)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    leaf = cv2.inRange(hsv, np.array([0, 0, 1], np.uint8), np.array([179, 255, 255], np.uint8))
    leaf_px = cv2.countNonZero(leaf)
    return cv2.countNonZero(spots) / leaf_px if leaf_px > 0 else 0.0


def density_label(density: float, cuts=(0.022, 0.17)) -> str:
    """Eq. 30."""
    lo, hi = cuts
    if density < lo:
        return "Low"
    if density < hi:
        return "Moderate"
    return "High"


DENSITY_TO_STAGE = {"Low": "Early_Stage", "Moderate": "Medium_Stage", "High": "Severe_Stage"}
DISTRIBUTION_TO_STAGE = {
    "Scattered": "Early_Stage",
    "Speckled": "Medium_Stage",
    "Clustered": "Severe_Stage",
    "Varied": "Severe_Stage",
}
TEXTURE_CLASSES = ("Smooth", "Crinkled", "Rough")  # RF class indices 0, 1, 2
TEXTURE_TO_STAGE = {"Smooth": "Early_Stage", "Crinkled": "Medium_Stage", "Rough": "Severe_Stage"}


# --------------------------------------------------------------------------
# 4.2.4  Leaf texture (GLCM features; the Random Forest lives in models.py)
# --------------------------------------------------------------------------
def glcm_features(non_green_bgr: np.ndarray, distances=(1,), angles=(0.0,)) -> Dict[str, float]:
    """Eq. 31 normalisation + Table 7 features, in the column order the
    scaler and Random Forest were fitted with."""
    gray = non_green_bgr if non_green_bgr.ndim == 2 else cv2.cvtColor(non_green_bgr, cv2.COLOR_BGR2GRAY)
    peak = float(gray.max())
    if peak == 0:  # leaf is entirely green: no non-green texture to describe
        norm = np.zeros_like(gray, dtype=np.uint8)
    else:
        norm = (gray.astype("float32") / peak * 255).astype("uint8")
    glcm = graycomatrix(norm, distances=list(distances), angles=list(angles),
                        levels=256, symmetric=True, normed=True)
    feats: Dict[str, float] = {}
    for prop in GLCM_FEATURES[:-1]:
        vals = graycoprops(glcm, prop)
        for a, angle in enumerate(angles):
            for d, dist in enumerate(distances):
                feats[f"{prop}_d{dist}_a{int(angle)}"] = float(vals[d, a])
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -np.sum(glcm * np.log2(glcm + (glcm == 0)), axis=(0, 1))
    for a, angle in enumerate(angles):
        for d, dist in enumerate(distances):
            feats[f"entropy_d{dist}_a{int(angle)}"] = float(entropy[d, a])
    return feats


# --------------------------------------------------------------------------
# One call that returns every handcrafted measurement for a diseased leaf
# --------------------------------------------------------------------------
@dataclass
class HandcraftedResult:
    pct_green: float
    pct_non_green: float
    green_peak: int
    density: float
    greenness: str
    infection: str
    density_level: str
    glcm: Dict[str, float]
    masks: Dict[str, np.ndarray]


def measure(bgr: np.ndarray, cfg: Config) -> HandcraftedResult:
    foreground, fg_mask = extract_foreground(bgr)
    # As in the evaluation notebook: the peak is found on the enhanced image,
    # but the threshold and the area count use the un-enhanced foreground and
    # the mask *before* morphology (see IMPLEMENTATION_NOTES.md, items 1-2).
    peak = green_peak(enhance(foreground, cfg.clahe_clip, cfg.clahe_tile), cfg.green_hue_window)
    gmask = green_mask(foreground, peak, cfg)
    _, non_green, refined = split_regions(foreground, gmask, cfg.morph_kernel)
    pct_g, pct_ng = area_percentages(gmask, fg_mask)

    spots = spot_mask(bgr, cfg)
    density = spot_density(bgr, spots)

    return HandcraftedResult(
        pct_green=pct_g,
        pct_non_green=pct_ng,
        green_peak=peak,
        density=density,
        greenness=greenness_label(pct_g, cfg.greenness_cuts),
        infection=infection_label(pct_ng, cfg.infection_cuts),
        density_level=density_label(density, cfg.density_cuts),
        glcm=glcm_features(non_green, cfg.glcm_distances, cfg.glcm_angles),
        masks={
            "foreground": (fg_mask.astype(np.uint8) * 255),
            "green": gmask,            # the mask the percentages are computed from
            "green_refined": refined,  # after Eq. 8; defines the non-green region
            "non_green_region": non_green,
            "spots": spots,
        },
    )
