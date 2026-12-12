# Testing

Run `cd backend && uv sync --extra dev && uv run pytest -q && uv run ruff check app tests && uv run mypy app/domain.py app/detectors.py`. The integration test creates a small synthetic *video fixture* and exercises upload, PostgreSQL or temporary SQLite persistence, worker processing, clip extraction, incident review and deletion. Synthetic video pixels are not model predictions. CI supplies PostgreSQL and applies the migration first.

Run `cd frontend && npm ci && npm run build`. For a manual end-to-end check, run `docker compose up --build`, open the dashboard, upload an MP4, submit an analysis, and verify incident playback and review. Docker must be running. Explicit mock mode is required.
