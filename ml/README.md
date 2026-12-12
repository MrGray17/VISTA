# VISTA learning subsystem

From `ml/`, run `uv sync`, then `uv run pytest -q`. This installs an isolated locked PyTorch environment. The application remains lightweight and does not import PyTorch in mock mode.

## Data

Create UTF-8 CSV columns `video_id,relative_path,label,dataset_source,split,source_group_id`. Labels: 0 nonviolence, 1 violence. Splits: train, validation, test, unassigned. Keep related sources in one split. Dataset files remain outside Git. Run:

```
uv run python -m vista_ml.data manifest.csv D:/datasets audit.json
```

The audit decodes every frame incrementally, hashes file content, detects duplicate split leakage and records metadata/errors. Its exit status is nonzero on invalid videos. `partition()` reproducibly assigns unassigned groups and preserves existing splits; class balance must be inspected before training. Near-duplicate detection is not implemented.

Generate real EDA charts from the audit with `uv run python -m vista_ml.explore audit.json reports/data`. The Colab execution notebook is `notebooks/train_colab.ipynb`; it has no prefilled experimental output.

## Training

```
uv run python -m vista_ml.train cnn_lstm manifest.csv D:/datasets D:/artifacts/lstm --epochs 30 --batch-size 2 --pretrained
uv run python -m vista_ml.train c3d manifest.csv D:/datasets D:/artifacts/c3d --epochs 30 --batch-size 2
```

MobileNet pretrained weights are downloaded only with explicit `--pretrained`. C3D is a compact architecture trained from scratch, chosen for the 4 GiB GPU. Both consume [B,T,3,H,W], but CNN–LSTM uses spatial features and recurrence while C3D uses temporal/spatial convolution. Training samples frames across each video; this is video-level classification, not annotated temporal localization. Augmentation uses the same flip, crop and brightness transform for every frame, only in the train split. Normalization is ImageNet mean/std.

The shared loop uses BCE logits loss, AdamW, validation-loss scheduling/early stopping, clipping, CUDA mixed precision and seeds. CNN freezing runs for two epochs by default, then unfreezes. `--resume-weights best.safetensors` restores weights only: optimizer/scheduler restart, so it is not an exact training resume. `--resume last.pt` restores optimizer, scheduler, scaler, epoch and RNG states with restricted weights-only loading; this path is tested for both architectures. Best weights and provenance are exported with SHA-256. Measured Hockey baselines and their limitations are recorded in ../docs/hockey-baseline-results.md. RWF execution status is tracked in ../PROJECT_STATUS.md.

## Inference and evaluation

`TrainedDetector` implements the structural clip contract and verifies the trusted root, safe tensor format and checksum before loading. Registry entries require model_id, version, architecture, artifact (relative), sha256, training_manifest_sha256, frames, size, threshold, plus evaluation provenance where available. Registry versions are integrated with API submission, worker inference, and UI selection; see docs/operations.md.

Use `vista_ml.evaluate.metrics` on actual held-out labels and scores. The CLI consumes JSON rows with label, score, latency_ms and video_id:

```
uv run python -m vista_ml.evaluate predictions.json report.json --threshold 0.5
```

Select this threshold on validation data, record the manifest hash, and reserve test data for final evaluation. Undefined single-class ROC/PR metrics are null. Tests use generated tensors only to validate gradients and checkpoint round trips; their output is not a violence benchmark.

## RWF laptop protocol

The later [transfer-learning investigation](../docs/transfer-experiment-protocol.md)
uses official ImageNet MobileNet-LSTM and Kinetics R3D-18 with frozen-feature caches.
From the repository root in Git Bash, using the existing ML environment:

```bash
ml/.venv/Scripts/python.exe scripts/fetch_pretrained.py
ml/.venv/Scripts/python.exe -m vista_ml.transfer cnn_lstm
ml/.venv/Scripts/python.exe -m vista_ml.transfer r3d_18
ml/.venv/Scripts/python.exe scripts/accept_transfer_candidates.py
```

The commands refuse to overwrite completed experiment outputs; extraction can
resume using existing content-keyed features after an interrupted unfinished run.
The acceptance check recomputes validation thresholds/metrics and verifies every
frozen tensor against its official pretrained source. It never promotes validation
metrics to the held-out-test field. Refer to the actual [results](../docs/transfer-results.md).

The local archive's official partitions contain exact duplicate leakage. Run
`python scripts/prepare_rwf.py` from the repository root to protect held-out
source groups, exclude linked development clips, and create the reproducible
1,289/299/400 manifest. See [the fixed protocol](../docs/rwf-experiment-protocol.md).
After a complete `vista_ml.data` audit succeeds, execute
`ml/.venv/Scripts/python.exe scripts/run_rwf_experiment.py` from Git Bash.
It trains both architectures, freezes both checkpoints and validation-selected
thresholds before either test inference, records source-group confidence intervals,
failure ledgers, curves, throughput, process peak memory and model sizes, and
registers new versions only after both evaluations succeed. Existing experiment
outputs are protected from silent overwriting. No downloads occur in this command.

`--cache-dir` uses content-keyed sampled RGB frames, with augmentation following
resizing. `--audit-report` reuses a successful decode audit only after validating
the manifest, its rows, and all file hashes. Resume now checks the saved temporal,
spatial, batch, freezing, seed, cache and device configuration; older checkpoints
without that configuration require `--resume-weights` to start a distinct run.

Export actual validation predictions with `python -m vista_ml.predict registry.json MODEL VERSION ARTIFACT_ROOT manifest.csv DATA_ROOT validation.json --split validation`, then choose the threshold with `python -m vista_ml.threshold validation.json threshold.json`. Export held-out test predictions separately using `--split test`; evaluate with the frozen threshold. Generate measured curves with `python -m vista_ml.plots test.json reports/evaluation --threshold THRESHOLD --history TRAINING/history.json`.
