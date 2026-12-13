# External evaluation — AIRTLab cam2 subset, 2026-12-13

Both frozen transfer candidates obtain **51.67% accuracy** on this predeclared
balanced cohort. This is close to the 50% majority-class baseline and exposes
poor transfer to these acted scenes. It does not improve or replace the RWF,
SCFD or Movies results. Neither checkpoint nor threshold changes after this test.

## Source and audit

The [authors' corpus](https://github.com/airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos)
contains 350 clips: two camera views of staged performances in one room.
Vista evaluates **120 original cam2 clips**, 60 per class, selected using publisher
metadata before downloading or scoring. This is not the complete AIRTLab benchmark.
See the [frozen protocol](airtlab-external-protocol.md) and
[reproducible acquisition/evaluation commands](airtlab-acquisition.md).

- Publisher commit: `1f7747e104301ccaa82ef5a2f6804b51ced1c398`.
- Reconstructed Git tree: `88a3cb8d7c83c977faffbd4a3a3194857510f77c`.
- Original selected video payload: **345,502,297 bytes**, about 345.5 MB.
- All 120 files match their publisher Git blob hashes and sizes; every frame
  decodes and agrees with the reported frame count.
- Exact deduplication and the frozen eight-frame perceptual screen flag no
  exclusions against the 3,486 RWF/Hockey/SCFD/Movies source records. This limited
  screen is not proof of scene, actor or pretraining independence.
- The retained cohort contains **120 native recording groups**, using class and
  filename, with only one camera per performance. Similar backgrounds do not
  collapse different staged actions into one heuristic scene group.

The initial seeking audit and optimized sequential full-decode audit agree
exactly across all 120 records. Separate RGB checks at 8 and 16 samples agree
pixel for pixel on one clip per class. Optimization does not change the cohort,
sample indices, thresholds or official tensor preprocessing.

## Measured results

| Model | Threshold | Accuracy / balanced accuracy | Precision | Recall | F1 | FPR | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MobileNet–LSTM | 0.44 | 51.67% | 53.85% | 23.33% | 0.326 | 20.00% | 0.585 | 0.545 |
| R3D–18 | 0.41 | 51.67% | 50.98% | 86.67% | 0.642 | 83.33% | 0.546 | 0.580 |

The JSON field `pr_auc` uses scikit-learn average precision, not trapezoidal
integration of the precision-recall curve. Actual rows / predicted columns,
ordered nonviolent, violent:

- MobileNet–LSTM: `[[48, 12], [46, 14]]`: **12 false alerts, 46 missed violent clips**.
- R3D–18: `[[10, 50], [8, 52]]`: **50 false alerts, 8 missed violent clips**.

![Measured R3D-18 confusion matrix on the 120-clip AIRTLab cam2 subset](figures/r3d-airtlab120-confusion.png)

Percentile source-group bootstrap intervals use 1,000 replicates and seed 42:

| Model | Accuracy, 95% interval | Recall, 95% interval | FPR, 95% interval |
|---|---:|---:|---:|
| MobileNet–LSTM | 42.50–60.83% | 13.33–35.30% | 11.11–31.15% |
| R3D–18 | 42.50–60.83% | 77.61–94.92% | 73.43–91.67% |

These intervals are conditional on the room, camera and actors in this cohort.
They do not estimate generalization uncertainty over new locations or people.
Both accuracy intervals include 50%; high R3D recall alone conceals its very
high false-positive rate.

## Interpretation and reproducibility

Hard negatives include hugs, high fives and hand gestures. Positive labels can
include simulated weapons or threats, whereas the RWF task emphasizes physical
fights. Source domain, actors, room and label semantics differ; this test alone
cannot identify which factor causes the errors. It does establish that the
current models do not separate these classes reliably at their frozen thresholds.
Even their threshold-independent ROC-AUCs are low in this cohort.

The appropriate next training experiment would require separate development
data with these hard negatives and protected location/actor groups, plus a new
untouched test. This completed cohort is not reused to tune thresholds or promote
a model. No deployment-readiness claim follows from any of the reported cohorts.

Local evidence remains in `artifacts/reports/external-airtlab120/`: frozen
selection, source audit, manifest, both prediction lists, actual metrics and
confidence intervals, confusion/ROC/PR figures and misclassification ledgers.
The consistency auditor independently recomputes prediction coverage/labels,
metrics, intervals and checkpoint/protocol/manifest/prediction fingerprints;
it also verifies publisher inventory and four prior source-audit fingerprints.

```bash
ml/.venv/Scripts/python.exe scripts/audit_external_results.py airtlab120
```

Both live API evidence downloads and the separately labelled Experiments cards
contain these actual reports. Original validation-only selection metadata is
preserved. Footage, weights, inventories, predictions and browser screenshots
stay local and outside Git; the committed figure contains numerical counts only.

Cite: M. Bianculli et al., *A dataset for automatic violence detection in videos*,
Data in Brief 33 (2020), [doi:10.1016/j.dib.2020.106587](https://doi.org/10.1016/j.dib.2020.106587).
The authors release the corpus for research and educational use with citation;
Vista does not redistribute its videos.
