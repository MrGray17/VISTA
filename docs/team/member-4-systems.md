# Member 4: software and AI systems

**Inputs:** Shared detector contract, dataset reference fixture, and versioned adapters from members 2 and 3.

**Outputs:** FastAPI, PostgreSQL schema and migration, leased worker, file storage, incident policy, human review, frontend, Docker Compose, CI, and operational documentation.

**Dependencies:** Maintain stable contracts for the other three members. Accept adapter integration through a registry and trusted artifact configuration without changing domain business rules.

**Acceptance:** Run `uv run pytest`, Ruff, mypy, frontend lint/tests/build, and `uv run python ../scripts/smoke.py` against Compose. Verify a real upload produces a completed job, playable incident clip, alert, and review state. Exercise cancellation, retries, stale worker fencing, corrupted videos, and deletion. Keep mock mode explicit and keep real model metrics unavailable until measured.
