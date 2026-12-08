"""Diagnostic panel: what the framework measured and how it voted."""
from __future__ import annotations

import textwrap
from typing import Dict, Optional

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .config import STAGES  # noqa: E402
from .pipeline import LeafReport  # noqa: E402

STAGE_COLOURS = {"Early_Stage": "#4C9F70", "Medium_Stage": "#D9A441", "Severe_Stage": "#B5473A", "Healthy": "#3E7CB1"}
NICE = {"greenness": "Leaf greenness", "infection": "Infection level", "spot_density": "Spot density",
        "spot_distribution": "Spot distribution", "texture": "Leaf texture"}


def _rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def render_panel(report: LeafReport, masks: Optional[Dict[str, np.ndarray]], image_bgr: np.ndarray,
                 title: str = "", out_path: Optional[str] = None, dpi: int = 150):
    img = masks["image"] if masks else cv2.resize(image_bgr, (224, 224))

    if report.status == "Healthy":
        fig, ax = plt.subplots(figsize=(3.6, 3.9))
        ax.imshow(_rgb(img)); ax.axis("off")
        ax.set_title(f"{title}\nHealthy  (p(scorch) = {report.p_unhealthy:.3f})", fontsize=9)
        fig.tight_layout()
        if out_path:
            fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        return fig

    overlay = _rgb(img).copy()
    overlay[masks["spots"] > 0] = (255, 0, 255)
    panels = [
        (_rgb(img), "Input (background removed)"),
        (masks["green"], f"Green mask: {report.attributes['greenness'].value:.1f}% green"),
        (_rgb(masks["non_green_region"]), "Non-green region (texture input)"),
        (overlay, f"Detected spots: density {report.attributes['spot_density'].value:.3f}"),
    ]
    fig = plt.figure(figsize=(12, 4.2))
    gs = fig.add_gridspec(2, 5, height_ratios=[3, 1.25], width_ratios=[1, 1, 1, 1, 1.35])
    for i, (im, cap) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
        ax.set_title(cap, fontsize=8); ax.axis("off")

    ax = fig.add_subplot(gs[0, 4])
    scores = [report.stage_scores.get(s, 0.0) for s in STAGES]
    ax.barh([s.replace("_", " ") for s in STAGES], scores, color=[STAGE_COLOURS[s] for s in STAGES])
    ax.invert_yaxis(); ax.set_xlabel("Accumulated weight (Eq. 33)", fontsize=8)
    ax.tick_params(labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(f"Severity: {report.severity.replace('_', ' ')}", fontsize=10, fontweight="bold",
                 color=STAGE_COLOURS[report.severity])

    ax = fig.add_subplot(gs[1, :])
    ax.axis("off")
    rows = [[NICE[k], v.label, v.stage.replace("_", " ")] for k, v in report.attributes.items()]
    tbl = ax.table(cellText=rows, colLabels=["Symptom attribute", "Diagnosis", "Votes for"],
                   loc="center", cellLoc="left", colWidths=[0.22, 0.3, 0.2])
    tbl.auto_set_font_size(False); tbl.set_fontsize(8); tbl.scale(1, 1.05)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if r == 0:
            cell.set_text_props(fontweight="bold")
        elif c == 2:
            cell.set_text_props(color=STAGE_COLOURS[rows[r - 1][2].replace(" ", "_")])

    head = title + "\n" if title else ""
    fig.suptitle(head + "\n".join(textwrap.wrap(report.explain(), 150)), fontsize=8.5, y=1.0)
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    return fig
