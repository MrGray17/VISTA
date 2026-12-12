# Regularization investigation — validation only

The fixed [protocol](regularization-protocol.md) was executed on cached frozen features from the existing 1,289 training and 299 validation videos. No reserved test video was decoded or scored. Training statistics alone normalize the representations. Completed local artifacts remain under `artifacts/rwf-*-regularized-v2/`; the comparison is `artifacts/regularization-comparison.json`.

| Candidate | Accuracy | Balanced accuracy | Recall | False-positive rate | Decision |
|---|---:|---:|---:|---:|---|
| MobileNet–LSTM v1 | 76.25% | 76.28% | 75.16% | 22.60% | Keep |
| Smaller normalized LSTM v2 | 76.59% | 76.34% | 86.93% | 34.25% | Reject promotion |
| R3D–18 MLP v1 | 82.61% | 82.54% | 85.62% | 20.55% | Keep |
| R3D–18 L2 linear head v2 | 82.94% | 83.15% | 74.51% | 8.22% | Reject promotion |

Promotion required at least one percentage point of balanced-accuracy improvement over the parent, with no more than two percentage points of additional false positives. Neither candidate passes. The smaller LSTM produces 50 false positives rather than 33. The linear R3D head reduces false positives from 30 to 12 but misses 39 violent videos rather than 22. Its slightly higher accuracy does not justify presenting it as an unconditional improvement.

The registered defaults remain the v1 transfer candidates. This investigation is an ablation, not another blind benchmark: the validation data have been used repeatedly for selection. Thresholds were selected after minimum-validation-BCE model selection. The unchanged 400-video baseline test is not reused.

Full-model versus cached-feature output agreement, frozen backbone equality, checkpoint and cache fingerprints are recorded. Logistic solver iterations were below the 2,000 iteration cap and exported Torch logits agree with sklearn. The local sklearn/SciPy combination emitted `OptimizeWarning: Unknown solver options: iprint`; this warning is retained in `data/regularization-v2-resume.log`. A Windows file-lock interruption during history replacement led to a bounded retry fix; the completed rerun is the source of the reported values.
