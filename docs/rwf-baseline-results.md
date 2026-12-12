# RWF-2000 measured baseline results

Protocol: [fixed experiment plan](rwf-experiment-protocol.md). Both thresholds were frozen before final test inference.

| Model | Accuracy | Precision | Recall | F1 | FPR | ROC-AUC | Mean adapter ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cnn_lstm | 0.5250 | 0.5128 | 1.0000 | 0.6780 | 0.9500 | 0.6502 | 42.981 |
| c3d | 0.7400 | 0.6644 | 0.9700 | 0.7886 | 0.4900 | 0.8647 | 70.869 |

Ratios in this table range from 0 to 1. The held-out set has 400 videos,
200 per class, from 180 filename-derived source groups. The manifest contains
1,289 train / 299 validation / 400 test videos after 12 development exclusions.
Both thresholds and artifact hashes were frozen at 2026-12-11 21:11:46 UTC.
CNN-LSTM stopped after 8 epochs (selected epoch 4); C3D completed 12 (selected
epoch 11). Both ran from scratch on the same 8-frame/64-pixel protocol.

## What these results mean

**The CNN-LSTM baseline fails as an operational detector.** It flags 190 of the
200 nonviolent test videos. Its 100% observed recall and 0.678 F1 must be read
alongside a 95% false-positive rate and only 5% specificity. A constant-positive
classifier already obtains 0.667 F1 on this balanced test set. The source-group
bootstrap accuracy interval includes chance. The observed perfect recall yields
a degenerate bootstrap recall interval; it does not prove perfect population
sensitivity. The training curve shows falling training loss with rising validation
loss after epoch 4. This observation does not establish a unique cause of failure.

C3D has a higher measured point estimate, but still flags 98 of 200 nonviolent
videos and misses 6 of 200 violent videos. Its 74% accuracy, 97% recall and
0.789 F1 are useful baseline findings; **49% false positives are too high to
claim deployment readiness**. No post-test threshold adjustment or retraining
was performed. F1-based threshold selection is not an operational false-alarm
budget. A future policy would need to be specified and selected on validation
data, then assessed on a new independent holdout.

| Model | Accuracy 95% source-group interval | F1 95% source-group interval |
| --- | --- | --- |
| CNN-LSTM | 44.7%-59.9% | 0.603-0.740 |
| C3D | 69.2%-78.9% | 0.732-0.836 |

Intervals use 1,000 percentile-bootstrap resamples of whole source groups,
seed 42. They do not measure variation across training seeds or unseen cameras.

## cnn_lstm

Confusion matrix (actual rows, predicted columns): `[[10, 190], [0, 200]]`.
All unrounded source-group intervals are recorded in `cnn_lstm/metrics.json`.
Artifact bytes: 5226436; parameters: 1288609; measured end-to-end videos/s: 3.279.
Raw predictions, errors, curves, thresholds, benchmark scope and hashes are local under `artifacts/reports/rwf/`.

## c3d

Confusion matrix (actual rows, predicted columns): `[[102, 98], [6, 194]]`.
All unrounded source-group intervals are recorded in `c3d/metrics.json`.
Artifact bytes: 2888516; parameters: 721921; measured end-to-end videos/s: 3.322.
Raw predictions, errors, curves, thresholds, benchmark scope and hashes are local under `artifacts/reports/rwf/`.

## Interpretation limits

Measurements ran on Intel Core i7-1165G7, Windows 11, Python 3.12.16,
PyTorch 2.6.0+cpu, two Torch compute threads, batch-one inference. CNN-LSTM
median/p95 adapter latency: 34.80/89.14 ms; C3D: 66.53/119.34 ms. The adapter
timer includes preprocessing and the model forward pass, excluding video decode
and model load. End-to-end throughput includes decoding and excludes model load;
OS disk-cache state was not controlled. These are single-run local measurements.

Safe tensor artifacts occupy 4.98 MiB (CNN-LSTM) and 2.75 MiB (C3D). OS-reported
peak process working-set memory was 445.08 MiB and 469.78 MiB respectively,
including Python, Torch, decoder and model allocations. It is not isolated model
memory, GPU memory or whole-system memory.

Recheck evidence without rerunning inference:
`ml/.venv/Scripts/python.exe scripts/audit_rwf_results.py`.
The audit passed partition/source protection, exact prediction coverage, labels,
artifact/protocol/manifest hashes, frozen validation thresholds, recomputed test
metrics and the false-positive/negative ledgers. Raw predictions and error ledgers
remain local; footage and weights are excluded from Git.

Single training seed; compact 8-frame/64-pixel CPU baselines; filename-derived source grouping cannot exclude all scene/camera leakage. No statistical claim of superiority or deployment suitability. Test results must not guide further selection without a new independent holdout.
Scores are uncalibrated. These video-level labels do not establish incident boundary accuracy. OS-reported peak process memory is recorded in benchmark JSON; GPU/whole-system memory and multi-stream capacity were not measured. Human review remains required.
