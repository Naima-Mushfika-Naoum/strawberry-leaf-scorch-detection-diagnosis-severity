"""Interactive demo (Gradio). Runs locally with `python app.py` and as a
Hugging Face Space without changes.

Requires the four weight files in weights/ (see README).
"""
from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from leafscorch import Config, LeafScorchPipeline, from_rgb, remove_background  # noqa: E402
from leafscorch.visualize import NICE, render_panel  # noqa: E402

PIPE = LeafScorchPipeline.from_weights(Config())
EXAMPLES = sorted(str(p) for p in (Path(__file__).parent / "assets" / "samples").glob("*.*"))

INTRO = """
# Strawberry leaf scorch: detection, symptoms and severity
Demo of *Semantic Analysis of Strawberry Leaf Scorch for Disease Detection, Symptom Diagnosis,
and Severity Prediction* (Mushfika & Jaha, IJCIS 2026,
[doi:10.1007/s44196-026-01458-x](https://doi.org/10.1007/s44196-026-01458-x)).

Upload a photo of **one strawberry leaf**. The model was built on background-removed,
single-leaf images; tick *Remove background* for ordinary photos. It is a research
prototype evaluated under controlled conditions, not a field diagnostic tool.
"""


def analyse(image: np.ndarray, strip_bg: bool):
    if image is None:
        return None, "Upload an image first.", None
    bgr = from_rgb(image)
    if strip_bg:
        bgr = remove_background(bgr)
    report, masks = PIPE.analyze(bgr, return_masks=True)
    fig = render_panel(report, masks, bgr)
    text = report.explain() + "".join(f"\n\n⚠️ {w}" for w in report.warnings)
    table = None
    if report.attributes:
        table = pd.DataFrame(
            [[NICE[k], v.label, "" if v.value is None else f"{v.value:.3f} {v.unit}", v.stage.replace("_", " ")]
             for k, v in report.attributes.items()],
            columns=["Attribute", "Diagnosis", "Measurement", "Votes for"])
    plt.close(fig)
    return fig, text, table


with gr.Blocks(title="Strawberry leaf scorch") as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="numpy", label="Leaf image", image_mode="RGBA")
            bg = gr.Checkbox(label="Remove background (rembg)", value=False)
            btn = gr.Button("Analyse", variant="primary")
            if EXAMPLES:
                gr.Examples(EXAMPLES, inputs=inp)
        with gr.Column(scale=2):
            panel = gr.Plot(label="Diagnostic panel")
            summary = gr.Markdown()
            table = gr.Dataframe(label="Symptom attributes", interactive=False)
    btn.click(analyse, [inp, bg], [panel, summary, table])

if __name__ == "__main__":
    demo.launch()
