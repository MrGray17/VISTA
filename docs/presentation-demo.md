# Teacher demonstration

## Prepare

Start the CPU ML stack with `docker compose -f docker-compose.yml -f docker-compose.ml.yml up --build -d`. With Hockey already downloaded, run `python scripts/prepare_demo.py`. This performs no downloads. It selects the first validation example of each class, uploads two clearly named demo videos, and runs CNN–LSTM and C3D. Samples are selected by manifest order, not by detector success. Records remain in the application for the presentation. The local state file is ignored by Git. Rerunning reuses existing recorded uploads. Cleanup: `python scripts/prepare_demo.py --cleanup` deletes only the recorded demo uploads.

## Presentation sequence

RWF models are also trained and registered as `rwf-source-group-baseline-v1`.
Use `python scripts/prepare_demo.py --dataset rwf2000` to prepare the first
validation example of each class, with separate state in `data/rwf-demo-state.json`.
The same optional `--base-url http://127.0.0.1:8080` exercises the frontend proxy.
Cleanup for those uploads: `python scripts/prepare_demo.py --dataset rwf2000 --cleanup`.
Never select demonstration examples based on success and present them as a benchmark.

Explain the RWF leakage finding and clean split before showing results. The RWF
test accuracies are 52.5% for CNN-LSTM and 74.0% for C3D. Their false-positive
rates are 95% and 49%; the CNN-LSTM baseline fails operationally, and C3D still
requires substantial improvement. Show both confusion matrices and uncertainty
intervals from [the actual report](rwf-baseline-results.md). The test thresholds
are frozen; changing the UI's analysis threshold is a user experiment, not a new
held-out benchmark result.

1. **Experiments:** explain MobileNet/LSTM versus 3D convolutions. Show actual training curves, train/validation/test counts, checkpoint and manifest hashes, validation threshold selection, and evidence downloads.
2. **Model comparison:** explain the baseline test confusion matrices and the failed original CNN–LSTM. The BatchNorm-recalibrated CNN–LSTM is a validation-only candidate: its 86.2% accuracy and F1 0.881 are validation figures, not test benchmarks. Original test results remain unchanged.
3. **Video library:** open `demo-hockey-violence.avi` or `demo-hockey-nonviolence.avi`. Show playback, completed analyses and each model's score history. Demonstration labels come from the dataset; successful classification is not guaranteed.
4. **Compare video:** select the same footage and two model versions. Click **Run both analyses**. The backend atomically queues both jobs with identical clip settings and model-specific thresholds. Show progress, separate score charts, measured latency and click-to-seek intervals.
5. **Incident review:** inspect an interval, select Confirm or Reject, enter a reviewer name and note, then save. Open History to show the timestamped transition. Reviewer names are self-reported because this is a local deployment.
6. **Report:** select a completed analysis in the library, open Export report, then use Print / save as PDF. The report includes provenance, configuration, intervals and review history. It explicitly labels synthetic analyses and uncalibrated scores.

The verified preparation run produced one flagged interval on the nonviolent sample and two on the violent sample across the two models. All remain pending. The nonviolent sample is useful for explaining false positives and demonstrating a reasoned rejection. These observations describe this demo run only; do not present two examples as a performance benchmark or dataset labels as temporal annotations.

The RWF preparation and live HTTP checks also completed. Open
`demo-rwf2000-nonviolence.avi` and `demo-rwf2000-violence.avi` on the current
http://127.0.0.1:8082 deployment. Each has completed analyses for both RWF versions,
five persisted clip scores per analysis, and a trained-analysis report. The
nonviolent example has one CNN-LSTM proposal and none from C3D; the violent
example has one proposal per model. All three incident clips were playable over
HTTP. Samples were the first internal-validation row per class, chosen before
examining outcomes. Keep the review decisions for a real human to make.

## Boundaries to explain

For the improved candidates, run:

```bash
ml/.venv/Scripts/python.exe scripts/prepare_demo.py --dataset rwf2000 --experiment transfer --base-url http://127.0.0.1:8082
```

This creates two separately owned `demo-rwf2000-transfer-*` uploads and compares
MobileNet-LSTM with R3D-18 using `rwf-transfer-validation-v1`. Separate state in
`data/transfer-demo-state.json` keeps cleanup independent of the baseline demo.
Use the same command with `--cleanup` only when intentionally removing those
transfer-demo uploads. The Compare page defaults to the two improved candidates
when present; the analysis selector prefers an available real candidate. Synthetic
mode remains explicitly labelled.

Their measured **internal-validation** accuracies are 76.25% and 82.61%; do not
present those figures as new blind test accuracies. Explain threshold selection,
frozen-backbone provenance and remaining errors using [the report](transfer-results.md).
The original 400-video held-out metrics remain a separate baseline experiment.

Hockey is a sports-domain benchmark. RWF supplies surveillance-domain video-level measurements, but source-prefix grouping and exact duplicate removal do not establish independence between all cameras or scenes. Video-level labels do not establish temporal localization accuracy. Neither baseline is deployment-ready. All detections require human verification. Keep source footage and trained artifacts out of Git.
