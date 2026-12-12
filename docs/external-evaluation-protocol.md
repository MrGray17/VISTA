# External small-dataset evaluation protocol — 2026-12-12

Source: [Surveillance Camera Fight Dataset, Aktı et al., IPTA 2019](https://github.com/seymanurakti/fight-detection-surv-dataset), pinned commit `ff83b7c521e5ca4eb67a212cc42dbc54f39d6290`.
The source tree lists 300 MP4 clips (150 fight, 150 noFight), totalling
91,539,597 bytes. The repository includes an MIT software licence; its third-party
YouTube footage is kept locally and not redistributed by Vista.

Additional predeclared sources are Movies Fight (200 clips, 100 per class;
[Kaggle mirror](https://www.kaggle.com/datasets/naveenk903/movies-fight-detection-dataset),
version 1, reported size 465,677,291 bytes, licence marked Unknown) and Violent-Flows
(246 clips, 123 per class; [official source](https://www.openu.ac.il/home/hassner/data/violentflows/),
access through the authors' request form). These are external tests only, with
the same fixed checkpoints, thresholds and screening procedure. Record archive
SHA-256, paths, class mapping and source URL for each dataset. For sources without
a published manifest, the local archive hash records provenance, not a verified
publisher checksum. No rights to redistribute footage are assumed.

Use the entire eligible external dataset as evaluation, not as training or
threshold-selection data. Freeze the two `rwf-transfer-validation-v1` checkpoint
entries and their existing thresholds (0.44 / 0.41) before video decoding.
Validate every downloaded MP4 against its pinned Git blob hash and byte count.
Require both classes and the stated source counts (300/200/246 respectively);
fail on a missing/corrupt file. Never silently evaluate an incomplete download.

Exclude exact SHA-256 copies of any audited RWF/Hockey video, deduplicate exact
copies within SCFD, and reject conflicting labels for identical content. Before
inference, screen resized grayscale perceptual fingerprints against all existing
RWF/Hockey videos: eight uniformly spaced frames, 32x32 grayscale DCT, upper 8x8
coefficients, median threshold excluding DC; Hamming distance <=6 on at least two
distinct external sampled frames is a possible overlapping scene. Conservatively
exclude these candidates and record every matched source ID. This heuristic can
both miss overlap and remove unrelated but visually similar scenes. It cannot
certify complete scene/camera independence or pretraining independence.

Group retained clips connected by the same perceptual matching rule before
source-group bootstrap intervals. These are heuristic groups, not verified
original recording identities. Preserve the full raw count and exclusion ledger.
Require at least ten retained clips per class; otherwise report insufficient
eligible material without computing a benchmark.

Run the full CPU inference adapters on all retained clips without augmentation,
test-time model selection or threshold changes. Report both models, fixed-threshold
accuracy, balanced accuracy, precision, recall, F1, FPR, ROC-AUC, PR-AUC, confusion
matrices and actual predictions. Keep the source audit, exclusions, manifest,
protocol/checkpoint hashes and errors. Do not promote a model using this test.
Treat the result as cross-dataset external evidence with unresolved scene and
pretraining overlap, not proof of real-world deployment suitability. The dataset
also has source and scene biases and only video-level labels.
