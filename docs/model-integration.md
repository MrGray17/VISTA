# Real detector integration

Implement `ViolenceDetector` from `backend/app/domain.py`. `load()` validates a trusted versioned artifact and loads it once before clip prediction. `predict(VideoClip)` owns model-specific resizing, normalization and tensor shape; it returns an uncalibrated violence score in [0,1] and measured latency. `health()` reports availability and version. Avoid arbitrary pickle loading; prefer a trusted TorchScript or `safetensors` artifact plus explicit architecture code.

Register the adapter by model ID in the API and worker, mount its artifact read-only, and add contract tests based on `backend/tests/test_domain.py`. Never fall back to mock after a real model error. Add validation and held-out evaluation reports before exposing comparison metrics. Thresholds belong to model configuration and are selected on validation data.
