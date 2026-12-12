# Vista integration contracts

## Dataset manifest

CSV columns: `video_id,relative_path,label,dataset,split,group_id`. Labels are 0 for non-violence and 1 for violence. Split is `train`, `validation`, or `test`. Paths must be relative to the dataset root and must not contain `..`. Keep all videos from one source/group in one split. Preserve official splits when present. Never use the held-out test split to tune a threshold.

## Clip and detector

`backend/app/domain.py` defines the executable contract. A clip carries chronological RGB `uint8` frames shaped `[T,H,W,3]` with pixel values 0–255. `start` is inclusive and `end` is exclusive, in seconds relative to the video. Each adapter owns resizing, normalization, and tensor conversion. `ViolenceDetector.load()` is called once per job, outside the clip loop. `predict()` returns a score in [0,1] and latency in milliseconds. Scores are uncalibrated ranking scores unless calibration is demonstrated. Adapters must expose availability via `health()` and must fail explicitly on missing or invalid artifacts. Do not load untrusted pickle checkpoints.

## Evaluation

Compare both adapters on the same held-out videos. Select thresholds on validation data, record them before test evaluation, and report accuracy, precision, recall, F1, confusion matrix, false-positive rate, latency, hardware, memory and runtime. A model is unavailable until a real artifact and this report exist.

## Queue delivery

Database jobs are at-least-once. Each processing attempt has an owner token and lease. Expired leases are reclaimable; stale owners cannot commit incidents. Incidents are replaced atomically at job completion and keyed by `(job_id, ordinal)`. A crash can leave orphaned clip files, which should be cleaned by a maintenance task. There is no exactly-once claim.
