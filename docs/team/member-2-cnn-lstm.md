# Member 2: CNN–LSTM

**Inputs:** Validated manifest and shared RGB clip contract. Train/validation/test split from member 1.

**Outputs:** Reproducible MobileNet/CNN–LSTM training configuration, trusted inference artifact, adapter implementing `ViolenceDetector`, validation-selected threshold, and held-out evaluation report.

**Dependencies:** Coordinate artifact mount path and model registry with member 4. Do not alter domain incident policy to suit model tensor shape; convert clips inside the adapter.

**Acceptance:** Adapter passes the shared prediction and clip contract tests, loads once per job, rejects missing/invalid artifacts, returns finite scores in [0,1], and reports latency. Evaluation uses the shared test IDs and documents accuracy, precision, recall, F1, confusion matrix, false-positive rate, hardware and memory. Test at least one real checkpoint on CPU before integration.
