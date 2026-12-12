# Regularized-head investigation, 2026-12-12

The previous pretrained models remain immutable. This additional investigation
uses their existing frozen feature caches and the identical 1,289 training / 299
internal-validation split. It does not load any of the 400 test videos or scores.
Validation has already guided several experiments; these results are exploratory,
not independent confirmation. No target accuracy is promised.

Hypothesis: the previous recurrent head and 65k-parameter R3D MLP can overfit this
small dataset. Standardize features using training-only mean/std (constant
channels use scale 1). Train a smaller 32-unit MobileNet-LSTM, concatenate mean
and last recurrent outputs, dropout 0.5. Three fixed AdamW learning rates:
0.001, 0.0003, 0.0001; batch 32, weight decay 0.1, max 60 epochs, patience 8,
clipping 1. Select the minimum validation BCE checkpoint across trials.

For R3D, replace the MLP with a standardized linear logistic classifier, keeping
the complete pretrained 3D backbone. Fit L2-regularized logistic regression with
C=0.01, 0.1, 1, solver lbfgs, max_iter=2000. Select by minimum validation BCE.
Export the coefficients, normalization and frozen backbone into a native PyTorch
model/safetensors; require sklearn/exported logits to agree numerically.

Only after selecting the head, choose a threshold from 0.01..0.99 to maximize
validation balanced accuracy, tie-breaking by lower FPR, then higher threshold.
A candidate is eligible only if balanced accuracy improves at least 0.01 over
its previous pretrained head without increasing FPR more than 0.02. This is an
engineering acceptance rule, not a significance test. Keep all trial evidence,
cache-content fingerprints, normalization parameters and failed experiments.

Verify frozen backbone equality, no train/validation source-group overlap,
cached/full-forward agreement, artifact hashes and unchanged test evidence.
Do not place validation scores in the held-out-metrics field. The model family
and actual head architecture must be labelled accurately in the application.
