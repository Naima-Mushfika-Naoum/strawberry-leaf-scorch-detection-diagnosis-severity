# Strawberry leaf scorch: detection, symptom diagnosis and severity

[![Paper](https://img.shields.io/badge/IJCIS-10.1007%2Fs44196--026--01458--x-1f6feb)](https://doi.org/10.1007/s44196-026-01458-x)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Naima-Mushfika-Naoum/strawberry-leaf-scorch-detection-diagnosis-severity/blob/main/notebooks/demo.ipynb)
<!-- [![Demo](https://img.shields.io/badge/%F0%9F%A4%97-live%20demo-yellow)](https://huggingface.co/spaces/HF_USER/strawberry-leaf-scorch) -->

Code and trained models for

> Naima Mushfika and Emad Sami Jaha. **Semantic Analysis of Strawberry Leaf Scorch for Disease Detection, Symptom Diagnosis, and Severity Prediction.** *International Journal of Computational Intelligence Systems* 19, 368 (2026). https://doi.org/10.1007/s44196-026-01458-x

A classifier that says "leaf scorch" gives a grower little to act on. The disease has to be staged, and a stage is only useful if someone can check it against the leaf. This framework detects the disease, describes five visible symptoms in the terms a plant pathologist would use, and lets each symptom vote on the severity stage. Every prediction comes with the measurements behind it.

<!-- Uncomment once assets/panel_example.png exists (python scripts/predict.py <leaf> --out outputs/, then copy the _panel.png):
<p align="center"><img src="assets/panel_example.png" width="900" alt="Diagnostic panel for one leaf"></p>
-->

## How it works

```mermaid
flowchart LR
    A[Leaf image<br/>background removed] --> B{Module 1<br/>InceptionV3}
    B -- healthy --> H[Healthy]
    B -- leaf scorch --> C[Module 2: five symptom attributes]
    C --> G[Leaf greenness<br/>% green area]
    C --> I[Infection level<br/>% non-green area]
    C --> D[Spot density<br/>spot / leaf pixels]
    C --> S[Spot distribution<br/>InceptionV3]
    C --> T[Leaf texture<br/>GLCM + Random Forest]
    G & I & D & S & T --> V[Module 3<br/>weighted vote]
    V --> R[Early / Medium / Severe<br/>+ symptom report]
```

| Attribute | Measured by | Early | Medium | Severe |
|---|---|---|---|---|
| Leaf greenness | share of green pixels, leaf-adaptive hue bound (Eq. 4–7, 17) | > 75 % | 40–75 % | ≤ 40 % |
| Infection level | share of non-green pixels (Eq. 16, 18) | ≤ 25 % | 25–55 % | > 55 % |
| Spot density | brown / red / reddish-brown pixels over leaf pixels (Eq. 19–30) | < 0.022 | 0.022–0.17 | ≥ 0.17 |
| Spot distribution | InceptionV3, 4 classes | scattered | speckled | clustered, varied |
| Leaf texture | six GLCM features of the damaged region, Random Forest | smooth | crinkled | rough |

Healthy leaves stop after Module 1, so the symptom models only run on diseased leaves. In Module 3 each attribute adds its weight (paper Table 9) to the stage it chose, and the stage with the largest total is returned (Eq. 33–34).

## Quick start

```bash
git clone https://github.com/Naima-Mushfika-Naoum/strawberry-leaf-scorch-detection-diagnosis-severity.git
cd strawberry-leaf-scorch-detection-diagnosis-severity
pip install -e ".[models]"          # add ,demo for the web app and background removal
python scripts/download_weights.py  # four files into weights/
```

Analyse a leaf (or a folder of leaves):

```bash
python scripts/predict.py path/to/leaf.jpg --out outputs/
# leaf.jpg: Leaf scorch, medium stage: medium stress (...% of the leaf is green); moderately-infected (...); ...
```

Each image gets `outputs/<name>.json` with every measurement and vote, and `outputs/<name>_panel.png` like the figure above. The models expect one leaf on a black background, as in the paper. For ordinary photos add `--remove-bg`, which runs [rembg](https://github.com/danielgatis/rembg) first.

From Python:

```python
from leafscorch import LeafScorchPipeline, read_image

pipe = LeafScorchPipeline.from_weights()
report = pipe.analyze(read_image("leaf.jpg"))
report.severity              # 'Medium_Stage'
report.votes()               # {'greenness': 'Medium_Stage', 'infection': ..., ...}
report.attributes["infection"].value   # % of leaf area that is not green
print(report.explain())
```

Interactive demo: `pip install -e ".[models,demo]" && python app.py`.

## Reproducing the paper

The images come from the public [PlantifyDr dataset](https://www.kaggle.com/datasets/lavaman151/plantifydr-dataset). The curated, background-removed and expert-checked subsets (Datasets 1–4) are available from the corresponding author on reasonable request. With Dataset_4 arranged as

```
data/Dataset_4/{Healthy, Early_Stage, Medium_Stage, Severe_Stage}/*.jpg
```

run

```bash
python scripts/evaluate.py --data data/Dataset_4 --out results/
```

This writes `predictions.csv`, `metrics.md`, `metrics.json` and `confusion_matrices.png`. The report covers Module-1 accuracy, per-attribute and overall severity metrics on all images and on diseased leaves only, fold-wise variability, the leave-one-attribute-out ablation (Table 15) and time per image. To re-score saved predictions with other weights or voting rules without re-running the models:

```bash
python scripts/evaluate.py --from-csv results/predictions.csv --config configs/paper_table9.yaml --out results/table9
```

`--only-files list.txt` restricts the evaluation to a list of file names, such as a held-out split.

Where the code and the paper's equations differ, the code follows the notebook that produced the published numbers. [docs/IMPLEMENTATION_NOTES.md](docs/IMPLEMENTATION_NOTES.md) lists each case.

## Results

Reported in the paper (Dataset_4, 5,321 images: 2,739 healthy, 337 early, 1,407 medium, 838 severe):

| Model | Accuracy (%) | Precision | Recall | F1 |
|---|---|---|---|---|
| Greenness → severity | 94.136 | 0.9417 | 0.9414 | 0.9409 |
| Infection level → severity | 94.813 | 0.9487 | 0.9481 | 0.9481 |
| Spot density → severity | 94.437 | 0.9444 | 0.9444 | 0.9439 |
| Spot distribution → severity | 84.119 | 0.8614 | 0.8412 | 0.8419 |
| Leaf texture → severity | 96.842 | 0.9695 | 0.9684 | 0.9686 |
| **Overall (weighted vote)** | **97.143** | **0.9721** | **0.9714** | **0.9716** |

Module-1 detection: 100 % on the 533-image held-out test set; 99.90 ± 0.21 % mean 5-fold cross-validation accuracy.

Reproduced with this release (`python scripts/evaluate.py --data data/Dataset_4`, weighted voting, all 5,321 images):

| Model | Accuracy (%) | Precision | Recall | F1 |
|---|---|---|---|---|
| Greenness → severity | 94.16 | 0.9419 | 0.9416 | 0.9410 |
| Infection level → severity | 94.83 | 0.9487 | 0.9483 | 0.9483 |
| Spot density → severity | 94.53 | 0.9454 | 0.9453 | 0.9449 |
| Spot distribution → severity | 84.21 | 0.8618 | 0.8421 | 0.8428 |
| Leaf texture → severity | 97.11 | 0.9720 | 0.9711 | 0.9712 |
| **Overall (weighted vote)** | **96.75** | **0.9682** | **0.9675** | **0.9675** |

On scorch leaves only (n = 2,582) the overall severity accuracy is 93.30 %. Module-1 detection over all 5,321 images is 99.62 % (2,739/2,739 healthy correct, 20 scorch leaves called healthy); the paper's 100 % refers to the 533-image held-out test set, which this run does not isolate.

The overall result is 21 images below the paper's 97.14 %. Re-scoring the same predictions with the notebook's voting rule or with the Table 9 weights gives the same 96.75 %, so the gap comes from the detector, whose 20 missed scorch leaves account for nearly all of it; the detector weights changed slightly between notebook runs (see [IMPLEMENTATION_NOTES](docs/IMPLEMENTATION_NOTES.md), item 11).

<p align="center"><img src="assets/confusion_matrices_full.png" width="800" alt="Confusion matrices from the reproduction run"></p>

## Scope

- All images are single, fully visible leaves with the background removed. Field photos with clutter, several leaves or strong glare are outside what was tested.
- The severity stages in Dataset_4 were defined from the same visual attributes the framework measures. Severity accuracy is agreement with that rubric, not with an independent assessment such as lab-measured disease severity.
- The severity figures are computed on all 5,321 images of Dataset_4, which also contains the images the detector and the texture classifier were trained on.
- Colour thresholds were calibrated on this dataset and are likely to need re-tuning under other cameras or lighting.

## Repository layout

```
src/leafscorch/    package: preprocessing, symptoms, models, voting, pipeline, evaluation, visualize
scripts/           predict.py, evaluate.py, download_weights.py
app.py             Gradio demo (also runs as a Hugging Face Space)
notebooks/         demo.ipynb, Colab-ready walkthrough
original_notebooks/ the study's training and evaluation notebooks, cleaned
configs/           default.yaml (notebook values), paper_table9.yaml
tests/             parity with the original notebook, pipeline behaviour (no weights needed)
docs/              implementation notes
```

Run the tests with `pip install -e ".[dev]" && pytest`.

## Next steps

The paper's future-work items: adaptive weighting of the symptom modules, comparison against end-to-end and multi-task baselines, formal inter-annotator agreement, and validation on field images and other crops.

## Citation

```bibtex
@article{mushfika2026semantic,
  title   = {Semantic Analysis of Strawberry Leaf Scorch for Disease Detection, Symptom Diagnosis, and Severity Prediction},
  author  = {Mushfika, Naima and Jaha, Emad Sami},
  journal = {International Journal of Computational Intelligence Systems},
  volume  = {19},
  pages   = {368},
  year    = {2026},
  doi     = {10.1007/s44196-026-01458-x}
}
```

## Acknowledgements

Dr. Md. Golap Hossain and Dr. Md. Dulal Sarkar (Department of Agriculture, King Abdulaziz University) validated the visual criteria and symptom labels. The work was supported by the KAU Endowment (WAQF) and the Deanship of Scientific Research, King Abdulaziz University, Jeddah.

Code: MIT licence. Paper: CC BY 4.0.
