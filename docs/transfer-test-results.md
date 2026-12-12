# Frozen transfer models — exploratory RWF test reuse

Both `rwf-transfer-validation-v1` checkpoints and their existing thresholds were
frozen before this evaluation. Each full inference adapter scored the exact 400
reserved RWF videos (200 per class). No checkpoint, threshold or default model was
changed using these outcomes. See the [frozen protocol](transfer-evaluation-protocol.md).

**This is exploratory test reuse, not independent confirmation.** The 400 videos
were already evaluated for the original scratch baselines, and those outcomes
were known during later development. The transfer heads did not train on these
test videos, but this does not make the overall development process blind to
the dataset. Scene and pretraining independence remain unproven.

| Fixed model | Threshold | Accuracy / balanced accuracy | Precision | Recall | F1 | FPR | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| MobileNet–LSTM | 0.44 | 74.50% | 76.92% | 70.00% | 0.733 | 21.00% | 0.828 |
| R3D–18 | 0.41 | 79.00% | 75.66% | 85.50% | 0.803 | 27.50% | 0.896 |

Confusion matrices use actual rows and predicted columns, ordered nonviolent,
violent:

- MobileNet–LSTM: `[[158, 42], [60, 140]]` — 42 false positives, 60 missed violent clips.
- R3D–18: `[[145, 55], [29, 171]]` — 55 false positives, 29 missed violent clips.

![R3D-18 measured confusion matrix, exploratory test reuse](figures/r3d-exploratory-confusion.png)

![MobileNet-LSTM measured confusion matrix, exploratory test reuse](figures/lstm-exploratory-confusion.png)

The source-group percentile bootstrap uses 180 filename-derived groups,
1,000 replicates and seed 42. Its 95% accuracy intervals are **68.46–80.89%** for
MobileNet–LSTM and **73.84–83.94%** for R3D–18. R3D's recall interval is
75.86–93.59% and FPR interval 20.31–35.05%. These intervals describe uncertainty
under imperfect grouping assumptions, not operational guarantees.

## Interpretation

On these same videos, the earlier scratch CNN–LSTM achieved 52.5% accuracy and
95% FPR; C3D achieved 74.0% accuracy and 49% FPR. The transfer models reduce false
positives, but their recalls also decrease: from 100% to 70% for CNN–LSTM, and
from 97% for the old C3D to 85.5% for R3D–18. The latter comparison changes both
architecture and pretraining, so it is not an isolated pretraining ablation.
No statistical superiority or deployment-readiness claim is made.

Do not confuse these figures with the separate 299-video internal validation
results of 76.25% and 82.61%. The original validation-candidate metadata and
registered metric fields remain unchanged. The updated Experiments source includes
a separately labelled section for this evaluation and its JSON evidence; local
runtime availability requires rebuilding the app when Docker is running.

## Evidence and reproducibility

![R3D-18 measured ROC and precision-recall, exploratory test reuse](figures/r3d-exploratory-curves.png)

`artifacts/reports/transfer-test-exploratory/frozen-selection.json` records the
UTC freeze time, exact model entries, protocol and manifest hashes. Per-model
directories contain predictions, recomputed metrics, error ledgers and figures.
Coverage/labels, thresholds, prediction/checkpoint/protocol hashes and all reported
metrics were independently recomputed locally. Safe-tensor checkpoints and source
videos remain outside Git.

```bash
ml/.venv/Scripts/python.exe scripts/evaluate_transfer.py
```

The runner preserves completed reports and can resume against unchanged frozen
entries. Adapter timing includes preprocessing and model forward pass; it is
single-process local measurement without dedicated hardware isolation. Do not
present it as a multi-camera capacity benchmark.

The next external checks are [SCFD, Movies Fight and Violent-Flows](external-datasets.md).
SCFD is now complete in [a separate external report](scfd-external-results.md);
The [Movies mirror evaluation](movies-external-results.md) is also complete;
Violent-Flows still requires author-provided access.
