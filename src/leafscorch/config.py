"""Every fixed constant of the published method, in one place.

Values follow the paper (Mushfika & Jaha, IJCIS 2026, doi:10.1007/s44196-026-01458-x)
and the final evaluation notebook. Equation numbers refer to the paper.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

import yaml

STAGES = ("Early_Stage", "Medium_Stage", "Severe_Stage")
ALL_CLASSES = ("Healthy",) + STAGES
ATTRIBUTES = ("greenness", "infection", "spot_density", "spot_distribution", "texture")

# Keras flow_from_directory orders classes alphabetically; this is the order
# the spot-distribution InceptionV3 head was trained with.
SPOT_DISTRIBUTION_CLASSES = ("Clustered", "Scattered", "Speckled", "Varied")


@dataclass
class Config:
    image_size: Tuple[int, int] = (224, 224)
    detection_threshold: float = 0.5           # sigmoid < 0.5 -> Healthy

    # Eq. 3 (CLAHE) and Eq. 4 (green hue search window)
    clahe_clip: float = 2.0
    clahe_tile: int = 8
    green_hue_window: Tuple[int, int] = (25, 85)
    green_sv_min: Tuple[int, int] = (30, 30)     # Eq. 6 lower S, V
    morph_kernel: int = 5                        # Eq. 8

    # Eq. 17 (greenness, on % green) and Eq. 18 (infection, on % non-green)
    greenness_cuts: Tuple[float, float] = (40.0, 75.0)
    infection_cuts: Tuple[float, float] = (25.0, 55.0)

    # Eq. 19-21 spot colour ranges, (H, S, V) lower / upper
    spot_hsv_ranges: Dict[str, Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = field(
        default_factory=lambda: {
            "brown": ((10, 100, 20), (20, 255, 200)),
            "red": ((0, 100, 20), (25, 255, 255)),
            "reddish_brown": ((0, 100, 50), (20, 255, 150)),
        }
    )
    density_cuts: Tuple[float, float] = (0.022, 0.17)   # Eq. 30

    # GLCM (Table 7): distance 1, angle 0
    glcm_distances: Tuple[int, ...] = (1,)
    glcm_angles: Tuple[float, ...] = (0.0,)

    # Table 9 / notebook weights for Eq. 33-34
    weights: Dict[str, float] = field(
        default_factory=lambda: {
            "greenness": 94.81301,
            "infection": 94.13645,
            "spot_density": 94.43714,
            "spot_distribution": 84.11953,
            "texture": 96.84270,
        }
    )
    # "weighted": Eq. 33-34 exactly (default, deterministic).
    # "count_then_weight": the notebook's majority_voting_1 rule
    #   (plurality first, weights only when every model disagrees),
    #   with ties broken by weight instead of set iteration order.
    voting_mode: str = "weighted"

    weights_dir: str = "weights"
    detection_model: str = "disease_detection_inceptionv3.h5"
    spot_distribution_model: str = "spot_distribution_inceptionv3.h5"
    texture_model: str = "texture_random_forest.joblib"
    texture_scaler: str = "texture_scaler.joblib"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        cfg = cls()
        for key, value in raw.items():
            if not hasattr(cfg, key):
                raise KeyError(f"Unknown config key: {key}")
            current = getattr(cfg, key)
            if isinstance(current, tuple) and isinstance(value, list):
                value = tuple(tuple(v) if isinstance(v, list) else v for v in value)
            if key == "spot_hsv_ranges":
                value = {k: (tuple(v[0]), tuple(v[1])) for k, v in value.items()}
            setattr(cfg, key, value)
        return cfg

    def path(self, name: str) -> Path:
        return Path(self.weights_dir) / getattr(self, name)
