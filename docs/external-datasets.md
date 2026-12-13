# Small external datasets

These sources complement the local RWF/Hockey development data. They are reserved
for cross-dataset evaluation with frozen transfer checkpoints, never mixed into
training. Data, archives and predictions stay under ignored `data/` and
`artifacts/`. Downloads are user initiated, not performed at application startup.
The [fixed evaluation protocol](external-evaluation-protocol.md) specifies
screening, thresholds and reporting limits.

| Source | Videos | Download budget | Availability |
|---|---:|---:|---|
| [SCFD, authors' repository](https://github.com/seymanurakti/fight-detection-surv-dataset) | 300 | approximately 92 MB; video payload 91,539,597 bytes | Public, pinned commit; repository MIT licence, third-party footage |
| [Movies Fight, version 1 mirror](https://www.kaggle.com/datasets/naveenk903/movies-fight-detection-dataset) | 200 nominal; 201 in the audited mirror | 466 MB announced by Kaggle; script caps transfer at 500 MB | Licence marked Unknown; keep local, check source conditions |
| [Violent-Flows, authors' page](https://www.openu.ac.il/home/hassner/data/violentflows/) | 246 | approximately 167 MB reported in [this dataset comparison](https://ojs.cvut.cz/ojs/index.php/ap/article/download/9725/7400/45272) | Authors' request form supplies FTP credentials; exact transfer size pending verification |

AIRTLab adds a predeclared **120-clip cam2 subset** of its 350-clip corpus:
60 clips per class, exactly **345,502,297 video bytes**. The publisher releases it
for research/education with citation. See [the acquisition guide](airtlab-acquisition.md)
and [its separate frozen protocol](airtlab-external-protocol.md). The complete
1.1 GB video corpus is not downloaded. Git tree and blob hashes pin the subset.

The three tabulated reported downloads total approximately 725 MB; AIRTLab adds
345.5 MB for the selected original clips. Extracted data and archives
require additional disk space. Do not run multiple downloads of the same output
file concurrently. Do not treat the secondary Violent-Flows size as a publisher
checksum or a verified local archive size.

## Git Bash commands

From the Vista root, after any earlier SCFD transfer finishes:

```bash
bash scripts/download_small_dataset.sh scfd
ml/.venv/Scripts/python.exe scripts/evaluate_external.py scfd \
  data/datasets/fight-detection-surv-dataset-ff83b7c521e5ca4eb67a212cc42dbc54f39d6290 \
  --archive data/downloads/scfd.zip
```

The script validates a complete existing SCFD ZIP and reuses it. It downloads the
source tree metadata required for Git blob checks, then extracts the archive.
The evaluation validates all source videos, screens overlap with RWF/Hockey,
and records exclusions before running either model. Reference scene fingerprints
are cached to avoid repeating the same preprocessing for each dataset.

```bash
bash scripts/download_small_dataset.sh movies
ml/.venv/Scripts/python.exe scripts/evaluate_external.py movies \
  data/datasets/movies --archive data/downloads/movies.zip
```

If Kaggle requires authentication, download version 1 using your signed-in Kaggle
account and save the archive at `data/downloads/movies.zip`; then extract it with
`ml/.venv/Scripts/python.exe -m zipfile -e data/downloads/movies.zip data/datasets/movies`.
The command tests the ZIP before extraction; an HTML challenge is not accepted
as a dataset. No account credentials belong in this repository.

For Violent-Flows, complete the form linked on the authors' official page.
It provides the FTP username/password and the location of `Movies.zip`.
Save that archive as `data/downloads/violentflows.zip`, then run:

```bash
ml/.venv/Scripts/python.exe -m zipfile -e data/downloads/violentflows.zip data/datasets/violentflows
ml/.venv/Scripts/python.exe scripts/evaluate_external.py violentflows \
  data/datasets/violentflows --archive data/downloads/violentflows.zip
```

Only explicit class directories are accepted: fight/fights/violence/violent and
noFight/noFights/nonviolence/non-violence/nonviolent/non-violent, ignoring case.
Unexpected layouts fail rather than guessing labels. Report the layout if the
official archive uses other names. Missing files, unexpected class counts, broken
decoding or insufficient eligible clips stop evaluation. No scores are invented.

## Interpretation

SCFD is closer to surveillance footage; Movies probes a cinematic domain;
Violent-Flows probes crowd scenes. None establishes deployment safety. Web-video
sources can overlap; exact and perceptual screening are safeguards with known
false positives and false negatives. The pretrained datasets may also overlap
these sources. Heuristic scene-group confidence intervals do not establish true
camera independence. The complete external benchmark remains pending until the
corresponding source data pass audit and both model evaluations finish.

## Completed SCFD evaluation

SCFD is downloaded and audited. After 71 conservative possible-overlap exclusions,
229 clips were evaluated with both frozen models: MobileNet-LSTM accuracy 65.07%,
R3D-18 accuracy 78.60%. See [the complete external report](scfd-external-results.md).
Movies Fight is also complete; see [the audited mirror results](movies-external-results.md). Violent-Flows still requires author-provided access.

## Completed Movies mirror evaluation

The downloaded archive contains 201 raw videos (100 fight / 101 noFight), not the
nominal 200. After three exact copies are removed, both frozen models score the
same 198 clips (99 per class). R3D-18 accuracy is 73.74%, recall 86.87%, FPR 39.39%;
MobileNet-LSTM accuracy is 53.03%. The initial raw-count failure is preserved and
an append-only [source admission addendum](movies-source-audit-addendum.md) was
recorded before inference. All extracted videos match their ZIP members and pass
full decoding. See [the full report](movies-external-results.md).

## Completed AIRTLab subset evaluation

All 120 predeclared original cam2 clips are downloaded and fully audited;
60 per class remain after the fixed overlap screen against all four earlier
source corpora. Both frozen models achieve only **51.67% accuracy**. R3D-18 has
86.67% recall but 83.33% FPR; MobileNet-LSTM has 23.33% recall and 20.00% FPR.
These failures are preserved, with conditional native-recording bootstrap
intervals and unchanged thresholds. See [the results and limitations](airtlab-external-results.md).
This is a 120-clip subset of the 350-clip corpus, not the full AIRTLab benchmark.
