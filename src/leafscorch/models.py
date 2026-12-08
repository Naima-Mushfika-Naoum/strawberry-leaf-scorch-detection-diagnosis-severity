"""Loading the three trained models (Module-1 detector, spot-distribution CNN,
texture Random Forest + scaler).

TensorFlow is imported lazily so the handcrafted parts and the tests run
without it.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config


def inception_preprocess(batch_bgr: np.ndarray) -> np.ndarray:
    """Same arithmetic as keras.applications.inception_v3.preprocess_input:
    scale to [-1, 1]. Applied to the BGR array, exactly as in the notebook
    that produced the published results (IMPLEMENTATION_NOTES.md, item 5)."""
    return batch_bgr.astype("float32") / 127.5 - 1.0


def load_keras(path: Path) -> Any:
    import tensorflow as tf  # noqa: WPS433

    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python scripts/download_weights.py` first.")
    return tf.keras.models.load_model(str(path), compile=False)


def load_joblib(path: Path) -> Any:
    from joblib import load

    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python scripts/download_weights.py` first.")
    return load(str(path))


def scale_features(scaler: Any, values: np.ndarray) -> np.ndarray:
    """Positional scaling, as in the notebook. If the scaler remembers column
    names, wrap the row in a DataFrame with those names (same order) so
    scikit-learn does not warn on every image."""
    names = getattr(scaler, "feature_names_in_", None)
    if names is not None and len(names) == values.shape[1]:
        import pandas as pd

        return scaler.transform(pd.DataFrame(values, columns=list(names)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return scaler.transform(values)


def load_all(cfg: Config):
    return (
        load_keras(cfg.path("detection_model")),
        load_keras(cfg.path("spot_distribution_model")),
        load_joblib(cfg.path("texture_model")),
        load_joblib(cfg.path("texture_scaler")),
    )
