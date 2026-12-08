Place the four model files here (or run `python scripts/download_weights.py`):

| File | Model | Paper section |
|---|---|---|
| disease_detection_inceptionv3.h5 | Module-1 detector, InceptionV3 + dense head, sigmoid | 4.1 |
| spot_distribution_inceptionv3.h5 | Spot distribution, InceptionV3, 4-way softmax | 4.2.3 |
| texture_random_forest.joblib | Texture Random Forest (150 trees, depth 10) | 4.2.4 |
| texture_scaler.joblib | StandardScaler for the six GLCM features | 4.2.4 |
