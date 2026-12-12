# Testing

Run `cd backend && uv sync --extra dev && uv run pytest -q && uv run ruff check app tests && uv run mypy app/domain.py app/detectors.py`. The integration test creates a small synthetic *video fixture* and exercises upload, PostgreSQL or temporary SQLite persistence, worker processing, clip extraction, incident review and deletion. Synthetic video pixels are not model predictions. CI supplies PostgreSQL and applies the migration first.

Run `cd frontend && npm ci && npm run build`. For a manual end-to-end check, run `docker compose up --build`, open the dashboard, upload an MP4, submit an analysis, and verify incident playback and review. Docker must be running. Explicit mock mode is required.


## Rendered browser and short-video regressions

`cd frontend && npm run test:e2e` runs four tests against the prepared local
workspace using installed Edge on Windows. It captures 32 page/theme/viewport
views, audits them with axe, checks root overflow and exercises filtering,
playback and review-dialog Cancel/Escape. See [the browser report](browser-verification.md).
Screenshots and traces remain in ignored data/reports/browser because they can
contain footage previews.

`backend/tests/test_video_sampling.py` reproduces a real short-video boundary
failure: 41 frames at 25 FPS sampled at 8 FPS requested 1.625 seconds, which the
decoder rounded beyond the final frame. Seeks are bounded at the final real frame
while clip intervals remain in seconds. The regression checks both window lengths
and exact final decoded RGB pixels; genuine decode failures still raise errors.
The previously failed live Hockey R3D job completed after retry with two scored
windows. This runtime regression does not change recorded model evaluations.
