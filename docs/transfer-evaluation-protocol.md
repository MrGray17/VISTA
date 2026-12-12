# Frozen transfer-model evaluation — 2026-12-12

This is an exploratory reuse of the 400-video RWF test partition previously
evaluated for scratch baselines. It is not a new independent confirmatory holdout.
The transfer models have not been trained on these test videos. Earlier baseline
test outcomes are known, so subsequent architecture development is not blind to
the dataset. Filename grouping and exact deduplication do not establish complete
scene independence; pretraining overlap cannot be ruled out.

Before scoring, freeze both registered `rwf-transfer-validation-v1` entries,
including the artifact hashes, architecture, preprocessing, frame count and
thresholds: CNN–LSTM 0.44 and R3D–18 0.41. Require the cleaned manifest SHA-256
`b00f9de0383c1fff35cba8991df538a4617876b1d7c287d188d36afb9864298b`.
Record UTC time, protocol hash and entries in a local frozen-selection file before
opening any test video. Evaluate both candidates, regardless of their outcomes.

Use the actual full inference adapter, CPU with two Torch threads, uniformly
sampled RGB frames across each whole video, and shared official preprocessing.
Evaluate the 400 exact manifest IDs, with no errors skipped. Resume only against
the same frozen entries and protocol; preserve completed predictions.

Report fixed-threshold accuracy, balanced accuracy, precision, recall, F1,
false-positive rate, ROC-AUC, PR-AUC, confusion matrix and source-group percentile
bootstrap 95% intervals (1,000 replicates, seed 42). Keep predictions, error ledger,
figures and artifact/manifest/protocol fingerprints locally. Intervals quantify
sampling uncertainty under the grouping assumptions, not independence or safety.

Do not change thresholds, tune heads, select a replacement or overwrite original
validation metadata based on these results. Keep the models labelled validation
candidates and attach this separately scoped evaluation. Any subsequent tuning
needs a new evaluation source before confirmatory claims are made.
