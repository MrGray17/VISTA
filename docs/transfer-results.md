# RWF transfer-learning investigation

This is an improvement experiment on **299 internal-validation videos**, not a
new blind test. The original 400-video test results are unchanged. Both pretrained
backbones, original weight checksums, feature caches and fitting decisions follow
the [fixed protocol](transfer-experiment-protocol.md). No new dataset was added.

## MobileNet-LSTM

The ImageNet-pretrained MobileNet V3 Small backbone remains frozen, including its
BatchNorm statistics. Eight RGB frames use the official 224px preprocessing.
Only the LSTM and binary head are fitted. The selected learning rate is 0.001,
with minimum validation BCE at epoch 3; training stops after epoch 13. The second
fixed trial, learning rate 0.0003, stops after epoch 14. Both histories are retained.

At the validation-balanced-accuracy threshold 0.44:

| Measure | Internal validation |
| --- | ---: |
| Accuracy | 76.25% |
| Balanced accuracy | 76.28% |
| Precision | 77.70% |
| Recall | 75.16% |
| Specificity | 77.40% |
| False-positive rate | 22.60% |
| F1 | 0.7641 |
| ROC-AUC | 0.8461 |
| Average precision | 0.8533 |

Confusion matrix, actual rows/predicted columns, labels 0=nonviolent and 1=violent:
`[[113, 33], [38, 115]]`. The old scratch CNN-LSTM's balanced accuracy on the same
validation cohort was 51.76%, compared with 76.28% here. This comparison combines
pretraining, higher resolution and a different threshold criterion; it does not
isolate the contribution of any one change. Validation was used for selection,
so its numbers must not be described as an independent test estimate.

The artifact is registered as `cnn_lstm / rwf-transfer-validation-v1`, with
`validation_candidate=true` and no new held-out metrics. Its full pipeline output
agrees with the cached-feature head output. A tensor-by-tensor audit confirms
that every frozen backbone parameter and BatchNorm buffer still equals the
official pretrained source. The saved full model loads through the trusted
safe-tensor adapter. Two real Docker analyses of preselected validation examples
completed, each with five persisted score windows and 8 FPS sampling.

Local evidence: `artifacts/rwf-cnn_lstm-transfer-candidate/` includes the source
and artifact hashes, both trial histories, labels/scores, acceptance decision,
explicitly labelled validation figures and preprocessing version.

## R3D-18

The Kinetics-pretrained residual 3D model is a separate architecture, not a renamed
compact C3D. It uses 16 frames, official 112px center-crop/Kinetics normalization,
and a trained binary MLP over frozen 512-dimensional features. The learning-rate
0.001 trial selects epoch 21 and stops at 31; the 0.0003 trial stops at 30.
The first trial has lower validation BCE (0.3841 versus 0.4048) and is selected.

At threshold 0.41, selected on internal-validation balanced accuracy:

| Measure | Internal validation |
| --- | ---: |
| Accuracy | 82.61% |
| Balanced accuracy | 82.54% |
| Precision | 81.37% |
| Recall | 85.62% |
| Specificity | 79.45% |
| False-positive rate | 20.55% |
| F1 | 0.8344 |
| ROC-AUC | 0.9059 |
| Average precision | 0.9135 |

Confusion matrix: `[[116, 30], [22, 131]]`. The old compact C3D has 70.90%
accuracy, 70.50% balanced accuracy and 46.58% FPR on the same 299 validation
videos. This is a different 3D architecture with pretraining, not evidence that
the compact scratch C3D was itself improved. R3D-18 still misses 22 violent
videos and flags 30 nonviolent ones.

R3D-18 is registered as `r3d_18 / rwf-transfer-validation-v1`, explicitly
validation-only. Its artifact is 132,979,428 bytes. The tensor audit confirms
all frozen pretrained backbone tensors are unchanged, and the full video model
agrees with the cached-feature head. Local evidence is in
`artifacts/rwf-r3d_18-transfer-candidate/`.

The feature extraction resumed after interruption using 1,441 existing cached
videos. Recorded invocation wall times exclude earlier invocations and downloads;
they must not be presented as total original extraction or end-to-end training
time. The cache avoids repeating model extraction, while source file SHA-256
checks are still repeated on resume.

## Limits

The MobileNet candidate is better than the failed scratch model on internal
validation, but still misses 38 violent videos and flags 33 nonviolent videos.
It is not deployment-ready. No operational false-alarm budget was validated.
There is one training seed and two fixed learning-rate trials. Pretraining-source
overlap and visually related source scenes cannot be ruled out. Video-level labels
cannot establish temporal incident boundary accuracy. No test-driven retraining
or threshold adjustment is claimed. Inference on arbitrary new camera footage
still requires separate evaluation and human review.

Both candidates passed the independently rerun validation acceptance audit:
exact IDs/labels, 299-video coverage, threshold/metric recomputation, manifest and
protocol SHA-256, official pretrained-file hash, full-artifact hash, immutable
version checks and exact frozen-backbone tensor equality. Original held-out test
figures remain in [the baseline report](rwf-baseline-results.md).
