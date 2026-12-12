# VISTA implementation plan

Preserve the existing backend/frontend structure rather than moving working modules. VISTA means Violence Identification through Spatio-Temporal Analysis; tagline: Beyond watching. Understanding.

1. Audit and retain the verified recorded-video mock workflow.
2. Implement strict manifests, video audits, hashes and leakage-safe group splitting.
3. Implement MobileNet/LSTM and compact C3D, shared training/evaluation and safe checkpoints.
4. Verify forward/backward passes and artifact loading; do not register smoke weights for production.
5. Integrate trusted model registry and adapters, then extend API/UI selection.
6. Strengthen leases, cancellation, migrations, observability and storage cleanup.
7. Complete analysis workspace, analytics, browser checks and accessibility.
8. Train/evaluate on authorized datasets when available; finish reports and deployment audit.

Each phase must record evidence in PROJECT_STATUS.md. Real training depends on licensed dataset access. AGENTS.md remains local and ignored.
