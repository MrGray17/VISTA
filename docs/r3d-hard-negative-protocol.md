# R3D hard-negative training protocol

The previous AIRTLab run exposed a high false-alert rate. This experiment asks
whether emphasizing difficult negative examples during RWF training improves
the ranking and the false-alert rate without sacrificing much recall.

Use the existing verified RWF feature cache and frozen R3D-18 backbone. Use a
single stratified group split (first fold of five, seed 42) of the original
1,289 training clips. Fit on four folds and use the fifth for epoch selection
and threshold choice. The original 299 validation clips are used for the
final comparison after locking the checkpoints and thresholds. They have
informed prior work, so the comparison remains exploratory. The reserved RWF
test and all external cohorts are excluded from this run.

Fit three fresh heads with the existing R3D MLP in the same split and with the
same seed, AdamW (0.001, weight decay 0.01), batch size 64 and 30 epochs.
Restore the epoch with the lowest unweighted calibration BCE in each arm.

1. Control with standard binary cross entropy.
2. Mixup on cached features and labels with Beta(0.2, 0.2), one draw per batch.
3. The same mixup plus a weight of 2 for the hardest quartile of negative
   fit clips ranked by the restored control head. Use the weighted sum of the
   two binary cross entropy terms in each mixup pair, normalized by their
   total weights. The control's training scores serve only as a mining heuristic.

Calibrate each head on the fifth fold at the highest observed score with at
least 85% empirical recall. Compare all three arms and the frozen v1 model at
their own fixed thresholds. Also show the original v1 operating point. Report
accuracy, balanced accuracy, recall, FPR, ROC-AUC and error counts. Compare the
primary arm (mixup plus hard negatives) to recalibrated v1 using paired 95%
percentile group bootstrap intervals for metric differences (1,000 replicates,
seed 42). V1 was previously fit on the whole original training partition,
including the new calibration fold, so its recalibration scores are in-sample.

The primary arm meets the exploratory improvement target if it reduces FPR
by at least five percentage points against recalibrated v1, loses no more than
three points of recall and has no lower balanced accuracy. Passing this target
would support a follow-up on fresh data. Keep all trial metrics and leave
production model selection to that follow-up.
