# Reducing false alerts on RWF-2000

Two CPU experiments tested whether difficult negative examples or additional
visual features improve R3D-18. Both reduced false alerts at their selected
thresholds and missed more violent clips than the existing v1 model. Neither
met its predefined improvement target.

The experiments reused the frozen feature caches. They fit on **1,074** RWF
clips, chose epochs and thresholds on **215** clips from the original training
partition, then scored the existing **299** validation clips. The split keeps
source groups together. The original validation results had informed previous
experiments, so these findings are exploratory. The 400 reserved RWF clips
and the external datasets were excluded from fitting, calibration and scoring.

| Model and operating point | Accuracy | Balanced accuracy | Recall | False alerts | Missed violent clips | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| R3D v1, published threshold | 82.61% | 82.54% | 85.62% | 30/146 | 22/153 | 0.906 |
| R3D v1, recalibrated | 79.93% | 80.27% | 66.01% | 8/146 | 52/153 | 0.906 |
| New head, control | 80.94% | 80.90% | 82.35% | 30/146 | 27/153 | 0.893 |
| New head, mixup | 80.94% | 80.86% | 84.31% | 33/146 | 24/153 | 0.897 |
| New head, mixup and difficult negatives | 80.94% | 80.97% | 79.74% | 26/146 | 31/153 | 0.891 |
| Linear probe, R3D features | 80.94% | 80.98% | 79.08% | 25/146 | 32/153 | 0.884 |
| Linear probe, R3D plus MobileNet features | 81.61% | 81.63% | 80.39% | 25/146 | 30/153 | 0.901 |

The [hard-negative experiment](r3d-hard-negative-protocol.md) upweighted
131 negative training clips that the control head scored highest. Compared
with v1 recalibrated on the same fold, its final recall rose 13.73 percentage
points and its false-positive rate rose 12.33 points. The 95% paired interval
for the balanced accuracy difference was −3.66 to +5.28 points. V1 originally
trained on the entire development training partition, so its calibration scores
on the 215-clip fold were in-sample.

The [fusion experiment](rwf-feature-fusion-protocol.md) added MobileNet frame
appearance and change features to a linear R3D probe. It improved that probe's
ROC-AUC from 0.884 to 0.901 and detected two more violent clips at the same
false-alert count. The 95% paired interval for balanced accuracy versus the
single-backbone probe was −4.41 to +5.53 points. At its selected threshold,
fusion produced five fewer false alerts and eight more misses than v1 at its
published threshold. These results do not establish a generalization gain.

The experiments return fitted weights, frozen selection records, prediction
lists, trial histories and JSON metrics under ignored `artifacts/`. The
hard-negative candidate reloads through the existing safe checkpoint loader
and reproduces cached inference on two real validation clips. Neither
experimental model is registered in the app.

From the repository root in Git Bash, with the existing RWF caches and transfer
weights, run on a fresh local output directory:

```bash
ml/.venv/Scripts/python.exe -m vista_ml.hard_negative
ml/.venv/Scripts/python.exe -m vista_ml.feature_fusion
```

The first run writes `artifacts/rwf-r3d-hard-negative-v3/`. The second reuses
its locked split and writes `artifacts/rwf-feature-fusion-v1/`. Both commands
refuse to overwrite an existing run.
