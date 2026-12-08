"""Semantic analysis of strawberry leaf scorch: detection, symptom diagnosis
and severity prediction (Mushfika & Jaha, IJCIS 2026)."""
from .config import ALL_CLASSES, ATTRIBUTES, STAGES, Config
from .pipeline import AttributeResult, LeafReport, LeafScorchPipeline
from .preprocessing import from_rgb, read_image, remove_background

__version__ = "1.0.0"
__all__ = [
    "Config", "LeafScorchPipeline", "LeafReport", "AttributeResult",
    "read_image", "from_rgb", "remove_background", "STAGES", "ALL_CLASSES", "ATTRIBUTES",
]
