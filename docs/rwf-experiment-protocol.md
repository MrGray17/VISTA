# RWF-2000 experiment protocol

Protocol fixed before RWF model training and final test inference, 2026-12-11.

## Data and leakage controls

The 13 downloaded [Zenodo volumes](https://zenodo.org/records/15687512) pass their published MD5 checks. 7-Zip extraction
completed with all CRC checks passing: 2,000 AVI videos, 12,702,052,768 bytes.
Original files remain local and unchanged. `scripts/prepare_rwf.py` hashes each video.

This particular archive contains 11 exact-duplicate pairs. Six pairs cross its
official `train` and `val` folders. Therefore the unmodified official split is
not safe for this experiment. Copies connect their filename-derived source groups.
All development videos belonging to a group connected to official `val` are
excluded, including other clips of the same source. Remaining exact copies are
deduplicated. Conflicting labels cause a hard failure. No exclusions depend on
model scores, predicted labels, or test performance.

The original `val` folder is reserved as final **test**. Internal validation uses
20% of the remaining development source groups, stratified by their label sets,
seed 42. A source identifier is the filename with its final numeric clip suffix
removed. Duplicate-linked source identifiers form one indivisible group.

| Split | Nonviolent | Violent | Total |
| --- | ---: | ---: | ---: |
| Train | 645 | 644 | 1,289 |
| Internal validation | 146 | 153 | 299 |
| Final test | 200 | 200 | 400 |

Twelve development files are excluded. The exact exclusion ledger is
`data/rwf-manifest.protocol.json`; the manifest SHA-256 is
`b00f9de0383c1fff35cba8991df538a4617876b1d7c287d188d36afb9864298b`.
Full incremental decoding must succeed before training. Reusing that audit
requires matching the manifest, every row, and every source file SHA-256.

Filename groups and exact hashes cannot rule out all differently encoded copies,
visually similar scenes, or unidentified common camera sources. Results must not
be described as proven camera-independent generalization. The paper describes an
80/20 development/test split: [original paper](https://sites.duke.edu/dkusmiip/files/2023/03/RWF-2000.pdf).
The local archive's folder naming and duplicate findings are reported separately.

## Training and selection

Both distinct architectures use the same manifest and seed 42. This laptop run
uses CPU PyTorch, 2 compute threads, batch size 8, 8 uniformly sampled RGB frames,
64 by 64 pixels, AdamW learning rate 0.0001, at most 12 epochs, early stopping
after 4 non-improving validation losses. No downloaded pretrained weights. The
CNN backbone is trainable from epoch one (`--freeze-epochs 0`).

The sampled-frame cache stores deterministic RGB frames resized to 64 pixels;
fresh coherent crop/flip/brightness augmentation follows resizing during training.
Validation and inference apply no augmentation. Content hashes, sampling settings,
and a preprocessing version identify cache files. Cache use and augmentation order
are recorded in checkpoint metadata. These are compact baselines, not full
resolution or fully converged research reproductions.

The checkpoint with lowest internal validation BCE loss is selected. Its threshold
maximizes internal validation F1 on 0.01 to 0.99, taking the largest threshold on
ties. Both thresholds and checkpoint hashes must be written before either final
test is inferred. No RWF test-driven retraining, threshold adjustment, BatchNorm
recalibration, or selection between models follows the test results in this run.
The earlier Hockey BatchNorm investigation is a separate experiment.

## Reporting

Report accuracy, precision, recall, F1, specificity, false-positive and false-negative
rates, ROC-AUC, average precision, confusion matrix, actual train/validation curves,
and predictions. Adapter latency includes preprocessing and batch-one model forward
pass, excluding decoding and model loading; end-to-end throughput includes decoding
but excludes model loading. Record hardware, threads, model parameter count and
artifact bytes and OS-reported peak process memory. This memory measurement includes
the Python/Torch runtime, decoding and model allocations since process launch; it
does not isolate model memory or measure GPU/whole-system memory. Do not equate
batch-one latency with a multi-stream capacity guarantee.

Save the predictions, frozen thresholds, hashes and false-positive/negative ledger.
Report uncertainty using a deterministic bootstrap of test source groups. A single
training seed does not measure training variability. Video-level labels do not
provide temporal annotations: extracted incident windows remain heuristic proposals
requiring human review, with no claimed temporal localization accuracy.
