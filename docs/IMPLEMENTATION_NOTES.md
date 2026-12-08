# Implementation notes

This package was refactored from the evaluation notebook behind the paper. The
handcrafted measurements are checked against verbatim copies of the notebook
functions (`tests/test_parity.py`, 206 cases), so where the notebook and the
paper's equations differ, **the package follows the notebook**, because the
notebook produced the reported numbers. Each difference is listed here so a
reader of the paper can match the two.

### 1. Green threshold is applied to the un-enhanced foreground
Eq. 7 thresholds the CLAHE-enhanced image *I′*. The notebook finds the green
peak *P_g* on *I′* (Eq. 4) but builds the green mask from the foreground *F*
before blurring and CLAHE.

### 2. Area percentages use the mask before morphology
Eq. 8 opens and closes the green mask before the areas in Eq. 12–16. In the
notebook, `separate_regions` refines a local copy; the percentages are computed
from the unrefined mask. The refined mask still defines the non-green region
used for texture (Eq. 11, 31).

### 3. Voting weights
| Attribute | Paper Table 9 | Notebook / package default |
|---|---|---|
| Leaf greenness | 94.14 | 94.81301 |
| Infection level | 94.81 | 94.13645 |
| Spot density | 94.44 | 94.43714 |
| Spot distribution | 84.12 | 84.11953 |
| Leaf texture | 96.14 | 96.84270 |

Greenness and infection carry each other's accuracy (Table 14) in the notebook,
and the texture weight differs. `configs/paper_table9.yaml` runs with the
printed values.

### 4. Voting rule
Eq. 33–34 take the stage with the largest accumulated weight. The notebook's
`majority_voting_1` first takes a plurality of raw votes and uses weights only
when all five attributes disagree. On a 2–2–1 split it picks whichever tied
stage comes first in Python's set iteration order, which depends on string
hashing and can differ between sessions. The package defaults to Eq. 33–34
(`voting_mode: weighted`); `count_then_weight` gives the notebook rule with ties
broken by weight, so the result no longer varies between runs.

### 5. Input preprocessing for the two CNNs
At inference the notebook reads images with OpenCV (BGR channel order) and
applies InceptionV3 `preprocess_input` (scale to [−1, 1]). Table 5 lists
rescaling to [0, 1] for training, which with Keras generators also means RGB
order. The package keeps the notebook's inference path so it reproduces the
reported predictions. If the training notebook confirms [0, 1] RGB inputs,
the detector and spot-distribution model are being fed differently from how
they were trained, and both should be re-checked.

### 6. One code path for single images and folders
The notebook's single-image cell computed the green peak on the raw
foreground, unlike the evaluation loop. The package uses the evaluation-loop
logic everywhere.

### 7. Healthy leaves and voting
In the notebook, a leaf that Module-1 calls healthy sets three of the five
attribute variables to "Healthy" and leaves two holding the previous diseased
image's values. Voting still returned "Healthy" because three of five agreed;
a variant cell that set none of them dropped overall accuracy to 45.6%. The
package returns "Healthy" directly and never votes on healthy leaves.

### 8. Per-class report labels
`classification_report(..., target_names=[...])` without `labels=` sorts
classes alphabetically (Early, Healthy, Medium, Severe), so the notebook's
printed rows for *Healthy* and *Early_Stage* carry each other's numbers (note
the supports, 337 and 2,739). Weighted averages and confusion matrices were
unaffected. The package always passes `labels=` explicitly.

### 9. "Cross-validation" of the ensemble
The 5-fold figure for Module-3 (Sect. 5.4, Table 15) splits a fixed table of
predictions into five subsets and scores each. Nothing is fitted per fold.
`evaluate.py` reports it as fold-wise variability.

### 10. Leaves with no non-green pixels
GLCM normalisation divided by the maximum grey level, which is zero when the
whole leaf is green. The package returns an all-zero region instead of NaNs.

### 11. Model files
Two notebook runs with the same code gave slightly different detector outputs
(2,737 vs 2,739 healthy leaves correct), so the weight files changed between
runs. `scripts/download_weights.py --hash weights/` prints SHA-256 checksums;
publish them with the weights so anyone can confirm they have the files that
produced a given table.
