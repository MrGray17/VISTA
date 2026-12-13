# R3D last-block fine-tuning results

We trained the last residual block and classification head of R3D–18 using
320 balanced RWF clips, including 48 difficult negatives selected by the
published model. Three residual blocks and the batch normalization parameters
and statistics were held fixed. A separate 215-clip fold selected each
checkpoint and threshold. Both variants trained for four epochs on the CPU.
The standard variant restored epoch 1 and the weighted variant restored
epoch 2. See the [fixed protocol](r3d-last-block-protocol.md).

## Internal RWF validation

| Model | Accuracy | Recall | False-positive rate | False alerts | Missed violent clips | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Published R3D v1 | 82.61% | 85.62% | 20.55% | 30/146 | 22/153 | 0.9059 |
| Last block, standard loss | 78.26% | 62.75% | 5.48% | 8/146 | 57/153 | 0.9055 |
| Last block, difficult negatives weighted | 79.60% | 66.01% | 6.16% | 9/146 | 52/153 | 0.9123 |

The weighted candidate missed 30 additional violent clips at its locked
threshold. Its recall fell 19.61 points, with a 95% paired source-group
bootstrap interval of −27.95 to −11.47 points. Its false-positive rate fell
14.38 points (95% interval −20.40 to −8.69). Balanced accuracy fell from
82.54% to 79.92%, with a difference interval of −7.51 to +2.35 points.
The candidate misses the predefined acceptance target.

At the descriptive 85% recall point of the validation ROC curve, the weighted
candidate makes 28 false alerts and the published model makes 30. This is
equivalent to an FPR of 19.18% and 20.55% respectively. That comparison uses
the validation scores to locate an operating point. It is a ranking diagnostic,
not an estimate of performance at a threshold frozen on fresh data.

The prefix and batch normalization tensors were verified against the
published checkpoint. The exported candidate yielded the same scores through
full-video inference and the activation cache on two validation examples.
The original validation cohort has already guided earlier experiments.
The reserved 400-clip RWF test was excluded from this run.

Local evidence is in `artifacts/rwf-r3d-last-block-v1/`. The training used
four Torch threads and updated layer4 and the binary head. The first output
JSON inherited the parent's hardware and limitations text, an export metadata
issue corrected in the runner. The frozen tail hashes and scores record the
actual training run.

## External RLVS mirror test

The [pinned mirror protocol](rlvs80-protocol.md) selected 80 files totaling
56,892,371 bytes. All files passed publisher SHA-256, byte-count and full
decode checks. The frozen overlap screen flagged one violent clip as a
possible match with RWF. The final cohort contains 79 clips (40 nonviolent,
39 violent) in 77 heuristic source groups. The clips, labels and scores
were excluded from both fitting and threshold selection.

| Model | Accuracy | Recall | False-positive rate | False alerts | Missed violent clips | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Published R3D v1, threshold 0.41 | 82.28% | 94.87% | 30.00% | 12/40 | 2/39 | 0.8833 |
| Weighted last block, threshold 0.48957 | 87.34% | 97.44% | 22.50% | 9/40 | 1/39 | 0.9385 |

The candidate reduces false alerts by three and misses one fewer violent
clip on this cohort. Balanced accuracy rises from 82.44% to 87.47%.
The paired 95% group-bootstrap interval for the balanced accuracy difference
is −1.32 to +11.75 points. The FPR difference interval is −19.05 to +3.04
points. The small cohort and unknown recording identities limit the evidence
for a general improvement. The RWF recall loss at the candidate's frozen
threshold also remains a material trade-off. Keep the candidate experimental.

From the Vista root in Git Bash, with the previous audits and weights available:

```bash
ml/.venv/Scripts/python.exe -m vista_ml.finetune_r3d
ml/.venv/Scripts/python.exe scripts/fetch_rlvs_subset.py --download
ml/.venv/Scripts/python.exe scripts/evaluate_fresh_r3d.py --rlvs80 data/rlvs80/clips data/rlvs80/manifest.csv
```

The independently verified selection, audit, predictions and metrics are
stored locally under `data/rlvs80/` and
`artifacts/reports/r3d-rlvs80-comparison/`.
