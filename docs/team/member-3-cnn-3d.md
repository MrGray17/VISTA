# Member 3: 3D CNN

**Inputs:** Validated manifest and shared RGB clip contract. Same held-out test IDs as member 2.

**Outputs:** Reproducible C3D or X3D training configuration, trusted inference artifact, `ViolenceDetector` adapter, validation-selected threshold, and held-out evaluation report.

**Dependencies:** Coordinate model-specific frame count and spatial size with member 1; keep tensor conversion inside this adapter. Coordinate artifact loading and model registry with member 4.

**Acceptance:** Adapter passes the shared contract tests and fails explicitly for absent artifacts. Compare on the same test videos and label semantics as CNN–LSTM; report all required metrics and resource usage. Test real inference with a CPU-compatible fixture and record version and artifact hash.
