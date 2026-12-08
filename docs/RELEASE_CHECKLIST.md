# Release checklist

Delete this file (or move it out of `docs/`) once v1.0.0 is public.

## 1. Collect from Google Drive

| # | Item | Path in the evaluation notebook | Goes to |
|---|---|---|---|
| 1 | Module-1 detector | `MyDrive/Clean_Reviwers_DisDetect_best_final_model.h5` | `weights/disease_detection_inceptionv3.h5` |
| 2 | Spot-distribution CNN | `MyDrive/Model Directory/Spots_Distribution_best_model_overall.h5` | `weights/spot_distribution_inceptionv3.h5` |
| 3 | Texture Random Forest | `MyDrive/Model Directory/SVM_PCA_GLCM/NG_random_forest_model.joblib` | `weights/texture_random_forest.joblib` |
| 4 | Texture scaler | `MyDrive/Model Directory/SVM_PCA_GLCM/NG_scaler.joblib` | `weights/texture_scaler.joblib` |
| 5 | Dataset_4 | `MyDrive/All_Included_Final_Severity_Stage.zip` | `data/Dataset_4/` (local only, never committed) |
| 6 | Training notebooks | detector (5-fold CV + final model), spot distribution (Algorithm 1), GLCM extraction + Random Forest grid search | `training/` |
| 7 | Split lists | the 533-image Module-1 test set; texture train/val/test; spot-distribution folds | `splits/*.txt` |
| 8 | Figures | Fig. 3 (workflow), Fig. 11, Fig. 12 from the paper (CC BY 4.0, credit the article) | `assets/` |
| 9 | Example leaves | 2–3 per stage, background removed; only if the PlantifyDr licence allows redistribution | `assets/samples/` |

Item 6 also settles the question in IMPLEMENTATION_NOTES item 5 (how the CNN inputs were scaled during training).

## 2. Decide

- [x] GitHub account and repo name: Naima-Mushfika-Naoum/strawberry-leaf-scorch-detection-diagnosis-severity (filled in)
- [ ] Code licence (MIT is filled in; check with the co-author)
- [ ] Where the weights live: GitHub Release assets (simplest), Zenodo (gives a DOI), or Hugging Face (needed for a hosted Space)
- [ ] Hosted demo on Hugging Face Spaces: yes / no

## 3. Run, in this order

```bash
pip install -e ".[models,dev]"
pytest                                            # must pass
python scripts/download_weights.py --hash weights/   # paste checksums into download_weights.py
python scripts/evaluate.py --data data/Dataset_4 --out results/full
python scripts/evaluate.py --data data/Dataset_4 --only-files splits/module1_test.txt --out results/heldout
python scripts/predict.py assets/samples/<a medium-stage leaf>.jpg --out outputs/
cp outputs/<that leaf>_panel.png assets/panel_example.png
```

- [ ] Paste the table from `results/full/metrics.md` into README → "Reproduced with this release"
- [ ] If the reproduced numbers differ from the paper, say so in one sentence under the table and point to IMPLEMENTATION_NOTES
- [ ] Upload the four weight files to the chosen host, set `WEIGHTS_BASE_URL`
- [ ] Fresh Colab: run notebooks/demo.ipynb top to bottom
- [ ] Tag `v1.0.0`; with Zenodo's GitHub integration switched on, the tag gets a DOI

## 4. After release

- [ ] Add the repo link (and DOI) to the CV, Google Scholar profile, ORCID works and the KAUST / KFUPM applications
- [ ] Pin the repo on the GitHub profile
