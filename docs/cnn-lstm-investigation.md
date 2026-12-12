# CNN–LSTM investigation: training-only BatchNorm recalibration

The original small, randomly initialized MobileNet/LSTM baseline learned training examples but predicted the validation set as nonviolent at threshold 0.5. Its original held-out results are preserved in `hockey-baseline-results.md`.

## Hypothesis and intervention

MobileNet's BatchNorm running statistics may be unreliable after a short training run. The investigation loaded the original selected checkpoint, kept all learned weights fixed, and recomputed the running statistics of 34 BatchNorm layers using training videos only. Spatial augmentation and dropout were disabled for that pass. No validation or test frames updated the statistics.

The candidate was then evaluated on the validation partition, with its threshold selected by validation F1. The command decodes only train and validation splits:

```
ml/.venv/Scripts/python.exe -m vista_ml.recalibrate artifacts/hockey-cnn-lstm-baseline/best.safetensors data/hockey-manifest.csv data/datasets/hockey artifacts/cnn-lstm-bn-validation-candidate
```

## Measured validation results

| Measure | Candidate validation value |
|---|---:|
| Validation videos | 145 |
| Selected threshold | 0.34 |
| Accuracy | 0.8621 |
| Precision | 0.7957 |
| Recall | 0.9867 |
| F1 | 0.8810 |
| False-positive rate | 0.2714 |
| ROC-AUC | 0.9120 |

Confusion matrix: `[[51, 19], [1, 74]]`, with rows as actual labels and columns as predictions, ordered nonviolence/violence. Candidate SHA-256: `53f6ebbede6ea750236f5d9ed4d5917111633a878e3c876e7c344a8aa76810fe`.

This supports investigating BatchNorm statistics as a cause of the original failure. It does not establish generalization. The test set was not evaluated for this candidate, and validation figures must not be placed beside C3D test figures as an equivalent benchmark. Original checkpoints and reports are unchanged. The candidate is registered as `hockey-bn-validation-candidate-v1`, with test metrics absent and explicit limitations.
