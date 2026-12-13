# Confirm R3D on newly recorded video

Use locally held videos with labels assigned before either model scores them.
Choose representative violent and nonviolent scenes and include difficult
nonviolent interactions in the intended camera environment. Group clips from
the same recording session under one `source_group_id`. Keep the confirmation
sessions separate from development and record the collection provenance
alongside the CSV. Avoid counting different views of the same action as
independent recordings.

Start with at least ten clips and two recording groups per class to run the
comparison. This is an admission minimum. A useful estimate needs enough
independent sessions to narrow the confidence intervals.

Place the videos and manifest under ignored `data/`. The manifest columns are
`video_id,relative_path,label,source_group_id`, with label 0 for nonviolent and
1 for violent. Paths are relative to the local video directory. The evaluator
verifies source digests and full decodes, screens for exact and possible
visual overlap with the five prior corpora, and scores with locked v1 and
last-block checkpoints. It stops on a flagged overlap so the cohort can be
reviewed before any scoring. Recording provenance remains essential because
sampled visual screening can miss duplicate scenes.

After the last-block training completes, run from the repository root:

```bash
ml/.venv/Scripts/python.exe scripts/evaluate_fresh_r3d.py data/fresh/clips data/fresh/manifest.csv
```

The local report contains both confusion matrices, fixed-threshold metrics and
paired intervals grouped by recording session. Compare recall and FPR together.
Preserve the report before subsequent trials and collect a fresh test cohort if
these outcomes are used to refine the detector. Videos, labels and results
stay under ignored local directories.
