# AIRTLab cam2 subset protocol — 2026-12-13

The cohort selection rule was fixed before download. This written evaluation
protocol and its model freeze precede any cohort scoring. The
[authors' corpus](https://github.com/airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos)
contains 350 clips, including paired camera views of the same performances.
It is freely released for research and educational purposes with citation.
The complete video payload is 1,100,846,444 bytes; it is not acquired here.

Pin repository commit `1f7747e104301ccaa82ef5a2f6804b51ced1c398` and its root
Git tree `88a3cb8d7c83c977faffbd4a3a3194857510f77c`. Verify the recursive
publisher inventory by reconstructing all tree hashes before selecting files.

## Fixed small cohort

Use only cam2: all 60 nonviolent clips and 60 violent clips. Select the violent
clips by ascending publisher Git blob SHA-1, with path as a deterministic tie
breaker, taking the first 60 of the 115 candidates. This rule uses publisher
metadata, not model scores, visual success or manual clip curation. The selected
payload is exactly **345,502,297 bytes**, 120 original videos, 60 per class.
No resized or recompressed replacement is described as original data.

The other camera is excluded to avoid counting two views of each performance.
This selected, balanced cohort is not the full 350-clip AIRTLab benchmark and
does not support claims about all original actions or camera viewpoints.

Downloads remain user initiated. Verify every file's size and Git blob hash;
preserve verified files and resumable partial transfers. Store all footage and
inventories under ignored data/. No footage or weights are pushed to Git.

## Frozen evaluation

Freeze both `rwf-transfer-validation-v1` entries and their original thresholds
(CNN–LSTM 0.44, R3D–18 0.41), protocol hash, publisher inventory hash and the four
existing RWF/Hockey/SCFD/Movies source-audit hashes before opening cohort videos.
Check all 120 source clips and decode every frame. Fail on missing, altered or
undecodable material; never quietly score an incomplete download.

Exclude exact content copies within the cohort and exact or possible visual
overlap against the existing RWF, Hockey, SCFD and Movies source videos. Use the
same eight-frame, grayscale-DCT, Hamming-distance <=6 / two-frame screen specified
in the earlier external protocol. Reuse prior fingerprints only with verified
source content hashes. Record every exclusion. This heuristic cannot establish
scene, person, session or pretraining independence.

For bootstrap grouping, use the authors' recording identity: class plus clip
filename, with only cam2 retained. Do not merge different acted events solely
because they share a room/background. Group-bootstrap intervals use 1,000
replicates and seed 42; they are conditional on this room, camera and actors,
not uncertainty over new rooms or populations. Require >=10 retained clips per
class. Evaluate both models and report all outcomes with the fixed thresholds.

Do not train, calibrate, change thresholds or select replacement models using
this cohort. Report accuracy, balanced accuracy, precision, recall, F1, FPR,
ROC-AUC, PR-AUC, confusion matrices, group intervals and artifact/provenance hashes.
Keep this evidence separate from RWF, SCFD and Movies.

## Interpretation

The actors simulate violence and hard negatives such as hugs, high fives and
clapping. Some positive labels include simulated weapons and threats, which
differ from the physical-fight labels in RWF. All performances share one room
and a small actor group. Neither high nor low scores establish real surveillance
deployment performance. Publication of the corpus in 2020 does not by itself
prove the filming date or exclude overlap with pretrained model sources.

Cite: M. Bianculli et al., *A dataset for automatic violence detection in videos*,
Data in Brief 33 (2020), doi:10.1016/j.dib.2020.106587.
