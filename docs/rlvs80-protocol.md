# Small RLVS mirror external test

Use the public [Baivab001 mirror](https://huggingface.co/datasets/Baivab001/Real_Time_Violence)
at revision `e7f0cc676e8fde82806924f8616c0c011b492a44`. The original
[Real Life Violence Situations release](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset)
provides source context. This is a mirror subset with no assertion of complete
bitwise equivalence to the original release.

Within each directory, consider MP4 files of at most 1,500,000 bytes. Choose
the first 40 by ascending LFS SHA-256, then path. This selection uses no model
scores. Total video payload is capped at 120 MB. The same container type in
both classes limits one source of confounding. The size cap may shift the
distribution of duration, resolution and encoding.

Verify all selected source hashes and full decodes. Screen exact matches and
sampled visual overlap against the five prior audited corpora. Exclude exact
within-cohort copies and possible prior-corpus overlaps before scoring. Form
heuristic groups from connected components of the same within-cohort perceptual
rule. Record all exclusions and require ten clips per class after screening.
Original recording session IDs are unavailable. This test cannot certify
independence from previous datasets or pretraining.

Compare published R3D v1 with the primary last-block candidate after both
selections and thresholds are frozen. Report confusion matrices, recall, FPR,
accuracy and paired source-group intervals at the fixed thresholds. Keep this
cohort outside fitting and threshold selection. Source videos and individual
predictions stay local.
