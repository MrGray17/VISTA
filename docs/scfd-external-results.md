# External evaluation — Surveillance Camera Fight Dataset

The two frozen RWF transfer candidates were evaluated on a new source using
their original thresholds. No external clip was used for fitting the heads or
choosing thresholds. This is a cross-dataset test after heuristic overlap
screening; complete scene, camera and pretraining independence is not certified.

## Source and audit

The [authors' SCFD repository](https://github.com/seymanurakti/fight-detection-surv-dataset)
is pinned to commit `ff83b7c521e5ca4eb67a212cc42dbc54f39d6290`.
The downloaded archive is **88,505,845 bytes**, with **91,539,597 bytes of video**.
All 300 source clips (150 fight / 150 noFight) passed Git blob/size verification
and full-frame decode. The archive SHA-256 is
`57e43579f957338d50e46cf814db65b8f834572efab8a0c5700adf48a243c231`.

All 2,985 local RWF/Hockey videos were fingerprinted and checked against their
earlier content audits. Exact duplicate screening found no external exact copies.
The predeclared perceptual rule excluded **71 possible overlapping scenes**:
45 fight and 26 noFight clips. These are conservative heuristic exclusions,
not 71 proven duplicates. They can include unrelated but visually similar scenes.
The rule was fixed before external inference and was not adjusted using scores.

The actual evaluation contains **229 eligible clips: 105 fight / 124 noFight**,
organized into **166 heuristic scene groups** for bootstrap intervals. Therefore
the results below are not performance estimates on all 300 raw clips. See the
[fixed protocol](external-evaluation-protocol.md) for the sampling, Hamming-distance
rule, exclusions and interpretation limits.

## Fixed-threshold results

| Model | Threshold | Accuracy | Balanced accuracy | Precision | Recall | F1 | FPR | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MobileNet–LSTM | 0.44 | 65.07% | 66.57% | 58.17% | 84.76% | 0.690 | 51.61% | 0.764 |
| R3D–18 | 0.41 | 78.60% | 79.66% | 70.29% | 92.38% | 0.798 | 33.06% | 0.873 |

Actual rows / predicted columns, ordered noFight, fight:

- MobileNet–LSTM: `[[60, 64], [16, 89]]` — 64 false positives, 16 missed fight clips.
- R3D–18: `[[83, 41], [8, 97]]` — 41 false positives, 8 missed fight clips.

![R3D-18 confusion matrix on screened SCFD clips](figures/r3d-scfd-confusion.png)

The 95% accuracy intervals from 1,000 group-bootstrap replicates (seed 42) are
**57.82–72.44%** for MobileNet–LSTM and **72.44–84.39%** for R3D–18. R3D's recall
interval is 87.00–97.20%; its FPR interval is 22.76–44.45%. Heuristic groups do not
recover original recording identities; these intervals do not remove dataset bias.

## Interpretation and reproducibility

R3D–18 transfers better than the recurrent candidate in this measured run, while
still producing many false positives. Its 78.60% external accuracy, 79% exploratory
RWF test accuracy and 82.61% internal RWF validation accuracy are different
measurements on different populations. They must not be merged or presented as
one final accuracy. No default model or threshold was changed using SCFD results.
Neither model is deployment-validated.

The repository licence is MIT for software/documentation; the third-party video
sources are not redistributed by Vista. SCFD source bias, residual scene overlap,
unknown pretraining overlap and video-level labels limit the conclusions.

Local evidence is under `artifacts/reports/external-scfd/`: frozen entries and
protocol/archive hashes, full source audit/exclusion ledger, screened manifest,
per-video scores, metrics, group intervals and figures. Prediction coverage,
labels, reported metrics and manifest/protocol/prediction hashes were recomputed
after inference. Both evaluations completed successfully. Footage and checkpoints
stay outside Git; the application displays separately scoped external evidence
only when its artifact fingerprint matches the registered checkpoint.

The separate [Movies mirror evaluation](movies-external-results.md) is also complete. Its cohort and results are not pooled with SCFD.
