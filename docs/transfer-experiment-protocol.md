# Transfer-learning improvement protocol

Fixed before fitting the new heads, 2026-12-11. The previous scratch models and
their test results remain unchanged. This investigation uses only the existing
1,289 training and 299 internal-validation videos. The 400 test videos are not
decoded or scored here. Validation results are explicitly not a fresh blind test.

Two distinct families: ImageNet-1K MobileNet V3 Small followed by the existing
128-unit LSTM, and Kinetics-400 residual R3D-18 with a binary MLP head. R3D-18 is
named separately; it is not relabelled as C3D. Official Torchvision 0.21 weights
are downloaded from download.pytorch.org, checked against the filename's SHA-256
prefix and recorded with their full SHA-256. No new dataset is downloaded.

Use the official weight-specific transforms. MobileNet takes 8 uniformly sampled
RGB frames at 224px after resize/center crop. R3D-18 takes 16 uniformly sampled
frames with the official 128x171 resize, 112px center crop and Kinetics normalization.
Uniform sampling over the five-second video differs from the pretraining temporal
recipe; this limitation is retained. Inference and feature extraction share the
same versioned preprocessing function.

Freeze the pretrained backbones, including BatchNorm statistics. Extract features
once and cache them with source-content and pretrained-weight fingerprints. Train
only the LSTM/classification head or residual-video MLP. This is a deliberate CPU
laptop strategy, not end-to-end fine-tuning. No claim that cached-head epoch times
represent full video training/inference cost. No spatial augmentation is applied
to cached features. Both architectures use CPU, two Torch threads, seed 42,
AdamW, batch 32, weight decay 0.01, gradient clipping 1.0, up to 80 epochs,
early stopping after 10 epochs without improved validation BCE. Two fixed learning
rates (0.001, 0.0003); choose by lowest validation BCE. Report all trial histories.

Select the threshold from 0.01..0.99 by maximum validation balanced accuracy,
breaking ties by lower FPR, then higher threshold. This gives equal weight to
sensitivity and specificity instead of rewarding nearly constant positive
predictions. It is still not an operational guarantee on false alarms. Record
both balanced accuracy and F1, recall, specificity, FPR, ROC-AUC and confusion
matrix. Register a validation-only candidate only when its validation balanced
accuracy exceeds the corresponding scratch baseline by at least 0.02.

Do not replace the original versions or place validation metrics in the held-out
test field. Candidate predictions, histories, thresholds, checksums, preprocessing
and frozen-backbone provenance remain local in artifacts/. Check full-pipeline
versus cached-feature output agreement before accepting a checkpoint. Later test
reuse would need to be labelled exploratory; a new confirmatory result requires
an independent holdout. Pretraining-source overlap with RWF cannot be ruled out.

References: [MobileNet weights and transforms](https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.mobilenet_v3_small.html),
[R3D-18 weights and transforms](https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.video.r3d_18.html).
