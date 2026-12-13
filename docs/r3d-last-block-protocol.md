# Last-block R3D fine-tuning

Use the locked group split from the previous RWF training follow-up. Select
320 fit clips, 160 per class, with seed 42. Use 48 high-scoring negatives
according to the original R3D head, then choose the remaining 112 negatives
and 160 positives uniformly without replacement from the fit fold. Keep the
215 calibration and 299 validation clips intact. Verify source hashes when
reading clips. Use the existing 16-frame sampling and preprocessing.

Cache the frozen output of the first three residual blocks in float32.
Initialize each trial from the original R3D checkpoint. Fit layer4 and the
binary head with batch size 8 for four epochs. Keep batch normalization
statistics and parameters fixed. Use AdamW at 0.00003 for the block and
0.0001 for the head, weight decay 0.01, and gradient norm clipping at 1.
Compare unit weights with weight 1.5 on the 48 difficult negatives. Select
the minimum calibration BCE epoch for each arm. The weighted arm is primary.

Freeze each checkpoint and choose the highest calibration score reaching
at least 85% recall before scoring original validation. Report the frozen
v1 operating point, candidate scores and a descriptive 85% recall ROC
comparison. The primary candidate's target on validation is at least five
percentage points lower FPR, recall within three points of v1, and balanced
accuracy at least as high. Report paired source-group bootstrap intervals
against v1. Verify frozen parameters and full inference equivalence before
reporting results.

The 299 clips are reused development validation. Exclude the reserved RWF
test and external cohorts from fitting and threshold selection. Previously
scored external data can inform an error audit. A fresh confirmation needs
independently recorded and labelled clips. Any candidate remains experimental
until that confirmation.
