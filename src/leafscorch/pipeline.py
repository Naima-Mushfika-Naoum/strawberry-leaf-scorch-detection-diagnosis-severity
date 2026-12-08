"""The three-module framework end to end, for one image at a time.

    Module-1  detection      InceptionV3, healthy vs. leaf scorch
    Module-2  diagnosis      five symptom attributes, each mapped to a stage
    Module-3  severity       weighted majority voting over the five stages
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from .config import ATTRIBUTES, SPOT_DISTRIBUTION_CLASSES, Config
from .models import inception_preprocess, load_all, scale_features
from .preprocessing import background_fraction, resize
from . import symptoms as S
from .voting import vote


@dataclass
class AttributeResult:
    label: str          # human-readable symptom, e.g. "Moderately-infected"
    stage: str          # severity stage this attribute votes for
    value: Optional[float] = None   # the measurement behind the label
    unit: str = ""


@dataclass
class LeafReport:
    status: str                         # "Healthy" or "Leaf scorch"
    p_unhealthy: float                  # Module-1 sigmoid output
    severity: str                       # Healthy / Early_Stage / Medium_Stage / Severe_Stage
    attributes: Dict[str, AttributeResult] = field(default_factory=dict)
    stage_scores: Dict[str, float] = field(default_factory=dict)
    timings_ms: Dict[str, float] = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def votes(self) -> Dict[str, str]:
        return {k: v.stage for k, v in self.attributes.items()}

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["attributes"] = {k: asdict(v) for k, v in self.attributes.items()}
        return d

    def explain(self) -> str:
        """One plain-language paragraph, the 'semantic' output of the paper."""
        if self.status == "Healthy":
            return f"Healthy leaf (detector p(scorch) = {self.p_unhealthy:.3f}); no symptom analysis needed."
        a = self.attributes
        parts = [
            f"{a['greenness'].label.lower()} ({a['greenness'].value:.1f}% of the leaf is green)",
            f"{a['infection'].label.lower()} ({a['infection'].value:.1f}% non-green)",
            f"{a['spot_density'].label.lower()} spot density ({a['spot_density'].value:.3f})",
            f"{a['spot_distribution'].label.lower()} spot distribution",
            f"{a['texture'].label.lower()} texture",
        ]
        stage = self.severity.replace("_", " ").lower()
        return f"Leaf scorch, {stage}: " + "; ".join(parts) + "."


class LeafScorchPipeline:
    """Any objects with a ``predict`` method can be passed in, which is how the
    tests run without the trained weights."""

    def __init__(self, detector, spot_model, texture_model, texture_scaler, cfg: Optional[Config] = None):
        self.detector = detector
        self.spot_model = spot_model
        self.texture_model = texture_model
        self.texture_scaler = texture_scaler
        self.cfg = cfg or Config()

    @classmethod
    def from_weights(cls, cfg: Optional[Config] = None) -> "LeafScorchPipeline":
        cfg = cfg or Config()
        return cls(*load_all(cfg), cfg=cfg)

    def _predict(self, model, batch):
        try:
            return np.asarray(model.predict(batch, verbose=0))
        except TypeError:  # sklearn-style or stub model without `verbose`
            return np.asarray(model.predict(batch))

    def analyze(self, bgr: np.ndarray, return_masks: bool = False):
        """``bgr``: uint8 BGR image with a black background (see preprocessing.py)."""
        cfg, t = self.cfg, {}
        t0 = time.perf_counter()
        img = resize(bgr, cfg.image_size)
        t["load_resize"] = time.perf_counter() - t0

        notes = []
        if background_fraction(img) < 0.01:
            notes.append("No black background found. The method expects background-removed "
                         "leaves (use --remove-bg); colour percentages will be unreliable.")

        t0 = time.perf_counter()
        batch = inception_preprocess(img[None, ...])
        p = float(self._predict(self.detector, batch).ravel()[0])
        t["detection"] = time.perf_counter() - t0

        if p < cfg.detection_threshold:
            # Healthy leaves stop here, and every attribute is Healthy. (The
            # notebook left some attribute variables holding the previous
            # image's values at this point; IMPLEMENTATION_NOTES.md, item 7.)
            report = LeafReport(status="Healthy", p_unhealthy=p, severity="Healthy",
                                timings_ms={k: v * 1e3 for k, v in t.items()}, warnings=notes)
            return (report, None) if return_masks else report

        t0 = time.perf_counter()
        hc = S.measure(img, cfg)
        t["handcrafted"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        probs = self._predict(self.spot_model, batch).ravel()
        dist = SPOT_DISTRIBUTION_CLASSES[int(np.argmax(probs))]
        t["spot_distribution"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        feats = np.array(list(hc.glcm.values()), dtype=float).reshape(1, -1)
        tex_idx = int(np.asarray(self.texture_model.predict(scale_features(self.texture_scaler, feats))).ravel()[0])
        texture = S.TEXTURE_CLASSES[tex_idx]
        t["texture"] = time.perf_counter() - t0

        attrs = {
            "greenness": AttributeResult(hc.greenness, S.GREENNESS_TO_STAGE[hc.greenness], hc.pct_green, "% green"),
            "infection": AttributeResult(hc.infection, S.INFECTION_TO_STAGE[hc.infection], hc.pct_non_green, "% non-green"),
            "spot_density": AttributeResult(hc.density_level, S.DENSITY_TO_STAGE[hc.density_level], hc.density, "spot/leaf ratio"),
            "spot_distribution": AttributeResult(dist, S.DISTRIBUTION_TO_STAGE[dist], float(np.max(probs)), "softmax"),
            "texture": AttributeResult(texture, S.TEXTURE_TO_STAGE[texture]),
        }

        t0 = time.perf_counter()
        stage, scores = vote({k: v.stage for k, v in attrs.items()}, cfg.weights, cfg.voting_mode)
        t["voting"] = time.perf_counter() - t0

        report = LeafReport(status="Leaf scorch", p_unhealthy=p, severity=stage, attributes=attrs,
                            stage_scores=scores, timings_ms={k: v * 1e3 for k, v in t.items()}, warnings=notes)
        return (report, {"image": img, **hc.masks}) if return_masks else report


__all__ = ["LeafScorchPipeline", "LeafReport", "AttributeResult", "ATTRIBUTES"]
