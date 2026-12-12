# External evaluation — audited Movies Fight mirror

Both frozen `rwf-transfer-validation-v1` models were evaluated without fitting on
Movies data or changing their RWF validation thresholds. These results describe
the audited Kaggle mirror cohort, not an exact reproduction of a published
200-clip benchmark. See the [base protocol](external-evaluation-protocol.md) and
the pre-inference [source admission addendum](movies-source-audit-addendum.md).

## Source integrity and cohort

The complete version 1 [Kaggle archive](https://www.kaggle.com/datasets/naveenk903/movies-fight-detection-dataset)
is 465,677,291 bytes, SHA-256
`d95ed70c19dfcf0e1b94256ad1ab164156f3a5bca6abd7e5133678328185b5fa`.
Its CRC passes, and every extracted video matches the corresponding ZIP member's
content hash and size. Full decoding confirms **201 nonempty videos**, with
reported and decoded frame counts agreeing: **100 fight AVI / 101 noFight MPG**.
The nominal source count of 200 was therefore not silently assumed or enforced
by arbitrarily discarding a file. The original count-check failure and freeze
remain recorded; a separate admission record precedes all model predictions.

Exact deduplication removes three same-class copies:

- `fights/newfi2.avi` duplicates `fights/newfi1.avi`.
- `noFights/93.mpg` duplicates `noFights/73.mpg`.
- `noFights/94.mpg` duplicates `noFights/74.mpg`.

The fixed exact/perceptual screen flags no additional overlap with the 2,985
audited RWF/Hockey references. That is an outcome of a limited heuristic, not
proof of independent scenes. The final cohort has **198 clips: 99 per class**,
organized into **116 heuristic scene groups** for confidence intervals.

## Actual fixed-threshold results

| Model | Threshold | Accuracy / balanced accuracy | Precision | Recall | F1 | FPR | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| MobileNet–LSTM | 0.44 | 53.03% | 55.00% | 33.33% | 0.415 | 27.27% | 0.568 |
| R3D–18 | 0.41 | 73.74% | 68.80% | 86.87% | 0.768 | 39.39% | 0.875 |

Actual rows / predicted columns, ordered noFight, fight:

- MobileNet–LSTM: `[[72, 27], [66, 33]]` — 27 false positives and 66 missed fights.
- R3D–18: `[[60, 39], [13, 86]]` — 39 false positives and 13 missed fights.

![R3D-18 measured confusion matrix on the audited Movies cohort](figures/r3d-movies-confusion.png)

Percentile group-bootstrap 95% accuracy intervals (1,000 replicates, seed 42) are
**37.01–63.98%** for MobileNet–LSTM and **63.72–86.84%** for R3D–18. R3D's recall
interval is 80–93%; its FPR interval is 14.81–56.97%. The broad intervals and
unverified recording identities limit strong conclusions.

## Interpretation and evidence

The recurrent candidate transfers poorly to this film/action domain. R3D–18
performs better in the measured cohort but still flags 39 of 99 nonfight clips.
No threshold, checkpoint or default model is selected or replaced using these
results. Do not combine them with the RWF and SCFD results into a single accuracy.

Container and source confounding is substantial: all fight clips are AVI movie
footage and all nonfight clips are MPG footage from another source domain.
The mirror licence is marked Unknown; original recording identities and
pretraining overlap are not verified. The videos are not redistributed by Vista.
Neither accuracy nor AUC establishes suitability for surveillance deployment.

Local reproducibility evidence lives in `artifacts/reports/external-movies/`:
original frozen selection, append-only source admission, cohort audit/exclusions,
manifest, predictions, metrics, intervals, errors and figures. Prediction ID/label
coverage, all metrics and intervals, checkpoint/archive/prediction/manifest hashes,
the original protocol hash and source-admission linkage were recomputed after
inference. Original SCFD reports and model-selection metadata remain untouched.
