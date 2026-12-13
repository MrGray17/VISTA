# RWF feature fusion experiment

Use the fit, calibration and validation IDs from the hard-negative experiment.
Compare a logistic probe on pooled R3D features with an otherwise identical
probe that adds two MobileNet summaries. Those summaries are per-channel means
across eight frames and per-channel means of the absolute differences between
consecutive frames. Compare both with the frozen v1 reference. This checks
whether the complementary visual representation improves score ranking.

Standardize each dimension with fit data only and use L2 logistic regression
(C=0.01, max_iter=2000). Divide each standardized block by the square root
of its dimension and multiply by the square root of 512, so wider blocks do
not receive greater weight merely because of their dimension. Select each
probe's threshold on calibration scores at a minimum 85% recall, as in the
previous experiment. Freeze fitted coefficients, transforms and thresholds
before scoring the original 299 RWF validation clips. Preserve existing v1
results for comparison. Report accuracy, recall, FPR and ROC-AUC, with paired
source-group intervals against the R3D-only probe.

The evaluation reuses internal validation. A result meeting the target of
higher point-estimate ROC-AUC than both references and no more than a three
percentage point loss in recall against v1 at its published operating point
supports fresh evaluation. It does not replace the production detector.
