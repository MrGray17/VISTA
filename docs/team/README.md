# Parallel team work

| Owner | Inputs | Deliverables | Acceptance |
|---|---|---|---|
| 1 Data | Hockey Fights and RWF-2000 under their licenses; dataset contract | Validated manifest, deduplication report, leakage-safe splits, shared preprocessing | Manifest validates and groups never cross splits |
| 2 CNN–LSTM | Manifest and clip contract | MobileNet/CNN–LSTM training, trusted artifact, adapter, evaluation | Adapter passes detector contract; metrics use held-out videos |
| 3 3D CNN | Manifest and clip contract | C3D/X3D training, trusted artifact, adapter, evaluation | Same test set and metrics as member 2 |
| 4 Systems | Detector contract and reference fixture | API, worker, database, UI, CI, docs | Mock end-to-end flow works and is clearly synthetic |

For members 2 and 3: implement `ViolenceDetector` in `backend/app/domain.py`, add a model registry entry, artifact loading from a mounted read-only directory, and run the contract tests. Do not commit dataset videos or weights. For member 1: keep paths relative and use the example CSV as a starting point. For member 4: `docker compose up --build`, then upload a short valid video and inspect the completed job, clip, and review action.
