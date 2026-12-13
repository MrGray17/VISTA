# AIRTLab small-cohort acquisition

The original [AIRTLab corpus](https://github.com/airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos)
contains 350 Full HD clips, with two camera views of each acted event. The complete
video payload is about 1.1 GB. Vista acquires a predeclared **120-clip cam2 subset**
instead: 60 nonviolent clips and 60 violent clips, exactly **345,502,297 bytes**.
See [the fixed protocol](airtlab-external-protocol.md) for selection, grouping and
interpretation. This is not the complete AIRTLab benchmark.

## Git Bash

From the Vista root:

```bash
ml/.venv/Scripts/python.exe scripts/fetch_airtlab.py
```

This validates the pinned publisher inventory and prints the cohort without
transferring video files. To download, verify or resume:

```bash
ml/.venv/Scripts/python.exe scripts/fetch_airtlab.py --download
```

Two transfers at most run concurrently; add `--workers 1` if desired. Ctrl+C
terminates the downloader's own active curl children, cancels queued work and
keeps verified files and `.part` files. Rerun the same command to resume. If HTTP
resume is unsupported, only that incomplete file is restarted. Every completed
file must match the publisher's exact size and Git blob hash. Network overhead
and retries can add traffic beyond the cohort's fixed video payload.

The code reconstructs the publisher's recursive Git trees against a pinned root
hash before selecting paths. Files stay in `data/datasets/airtlab120/`, with the
publisher inventory in `data/airtlab-source-tree.json`. Neither is committed.
The metadata rule was fixed before acquiring videos; no model score or manual
inspection chooses the cohort.

## Evaluation

With both transfer checkpoints and the existing RWF, Hockey, SCFD and Movies
source audits available locally:

```bash
ml/.venv/Scripts/python.exe scripts/evaluate_external.py airtlab120 \
  data/datasets/airtlab120 --inventory data/airtlab-source-tree.json
```

Run only one evaluation per cohort. The runner freezes model/source/protocol
fingerprints, requires all 120 files, verifies publisher blobs, decodes all frames
and screens previous sources before scoring. Completed reports are preserved.
Its grouping uses publisher event identities from one camera; shared actors and
the single room remain limitations. The fixed thresholds are not tuned on this
cohort, and its results do not replace earlier evaluations.

For the laptop, AIRTLab sampling uses one sequential decode pass with a bounded
decoder thread count. It retains the same uniformly spaced frame indices and
official tensor preprocessing. Generated-video regressions cover undersampling
and oversampling; a separate local check confirms exact RGB equality on two
publisher clips (one per class) at 8 and 16 samples. These checks are sampling
equivalence evidence, not a whole-system throughput benchmark.

The final sequential audit also exactly matches the preserved initial seeking
audit across all 120 source records: frame counts, perceptual fingerprints,
publisher event groups and exclusions. Local evidence is recorded in
`data/reports/airtlab-reader-equivalence.json` and
`data/reports/airtlab-audit-equivalence.json`.

After both model evaluations complete, independently recompute metrics, prediction
coverage, source-group confidence intervals and frozen provenance with:

```bash
ml/.venv/Scripts/python.exe scripts/audit_external_results.py airtlab120
```

This is a consistency check of recorded evidence, not another inference run or
a claim of independent filming locations. The same command accepts `scfd` and
`movies`; the latter also verifies the append-only source-admission linkage.

Local output is under `artifacts/reports/external-airtlab120/`. The application
exposes only completed, checkpoint-matched metrics in a separately labelled
external-evaluation section. No pending accuracy or checkpoint is invented.
