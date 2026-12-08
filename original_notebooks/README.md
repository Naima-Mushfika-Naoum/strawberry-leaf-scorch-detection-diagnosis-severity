# Original research notebooks

The notebooks used during the study, with outputs and personal file paths removed. They are kept for reference; the `leafscorch` package in `src/` is the maintained version of the same pipeline and is what the results in the main README were reproduced with.

| Notebook | Contents |
|---|---|
| `01_spot_distribution.ipynb` | Training the InceptionV3 spot-distribution classifier (Sect. 4.2.3) |
| `02_texture_classification.ipynb` | GLCM feature extraction and the texture classifiers, including the Random Forest grid search (Sect. 4.2.4) |
| `03_disease_symptoms_severity.ipynb` | The evaluation notebook behind the paper: detection, symptom attributes, voting |

Each notebook starts with a configuration block; set `PROJECT_ROOT` to a folder containing `data/`, `models/` and `results/`. The study images are not included (see the main README). Where these notebooks and the paper's equations differ, `docs/IMPLEMENTATION_NOTES.md` explains which behaviour the package follows.
