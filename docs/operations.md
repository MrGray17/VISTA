# Local operations

Start: `docker compose up --build -d`. Open http://localhost:8080 and http://localhost:8000/docs. Ports bind only to loopback. Mock mode is explicit in Compose and UI. Health: `docker compose ps`, `/ready`, `/api/v1/system`.

The current laptop uses **http://127.0.0.1:8082**: other applications occupy
8080 and 8081. The ignored local `.env` sets `VISTA_FRONTEND_PORT=8082`.
Compose still defaults to 8080 on a clean checkout. Host binding was checked
before selecting 8082; the other applications were left running. Pass
`--base-url http://127.0.0.1:8082` to the proxy upload check or demo preparation
script on this laptop.

## Local presentation update

The current presentation stack uses `vista-api:teacher-demo` for API and worker, plus the normal frontend image. It was built by copying the updated application onto the already verified local CPU ML runtime, without reinstalling dependencies. The source build is `backend/Dockerfile.ml-update` and its override is `docker-compose.teacher.yml`.

For an incremental update after a verified full ML build, tag that runtime as `vista-ml-runtime:verified`, then run:

```
docker build -f backend/Dockerfile.ml-update -t vista-api:teacher-demo .
docker compose -f docker-compose.yml -f docker-compose.ml.yml -f docker-compose.teacher.yml up -d --no-build
```

A clean machine still starts with the full `backend/Dockerfile.ml` build via the ML Compose configuration. The incremental Dockerfile intentionally requires the verified local runtime image; it is not a standalone fresh dependency build.

## Real models

Install ML runtime locally with `cd ml && uv sync`, or build the optional CPU image with `docker compose -f docker-compose.yml -f docker-compose.ml.yml up --build -d`. This optional image installs CPU PyTorch; CUDA execution needs a separate compatible runtime and has not been verified. Keep artifacts under ignored `artifacts/` and mount `/models` read-only.

After real training, copy the trusted safe tensor artifact under that root. Register from `ml/`:

```
uv run python -m vista_ml.register ../artifacts D:/training/metadata.json --model-id cnn_lstm --version v1 --artifact lstm-v1.safetensors --threshold 0.7 --evaluation D:/evaluation/report.json
```

The registration command checks that the architecture loads and prevents overwriting a version. Registry configuration is snapshotted at submission; changing an entry invalidates queued analyses rather than silently changing their model. Scores are uncalibrated. The UI reads availability and metrics from the registry. Use real dataset/training provenance only; generated test artifacts must not be registered in the running app.

## Validation

`cd backend && uv run pytest -q && uv run ruff check app tests migrations && uv run mypy app/domain.py app/detectors.py`

`cd ml && uv run pytest -q && uv run ruff check vista_ml tests`

`cd frontend && npm run lint && npm test && npm run build`

Compose smoke: `cd backend && uv run python ../scripts/smoke.py`. The script uploads and deletes its own generated fixture. Queue concurrency verification uses an isolated disposable PostgreSQL schema: copy `scripts/check_postgres_queue.py` into `/tmp/` in the API container, then run `docker compose exec -T -e PYTHONPATH=/srv api python /tmp/check_postgres_queue.py`.

## Storage and retention

No automatic footage retention period is imposed. Users explicitly delete footage through the library, which deletes database associations and referenced files. Files left by crashes/retries can be removed by maintenance. Drain jobs, stop API and workers, then run the maintenance command in a one-off container: `docker compose run --rm --no-deps api python -m app.maintenance`. This lists unreferenced files older than 24 hours. Add `--apply` after reviewing the list. Restart API and worker afterward. Back up PostgreSQL and the video volume together to retain consistency; use `pg_dump -U vista -d vista -Fc` inside the DB container and copy the resulting file to approved private storage. Restore using `pg_restore` against an empty database. Never commit these backups.

## Guarantees and limitations

Jobs are at-least-once. Claims use PostgreSQL SKIP LOCKED; leases renew during inference and extraction. Every attempt has a distinct ownership token. Expired owners cannot heartbeat or commit incidents. Incident persistence and completion happen atomically. Cancelled attempts cannot publish results. Failed attempts may leave orphaned files for maintenance. Progress polling is the initial UI update mechanism. A worker heartbeat is recent activity evidence, not a guarantee of future availability.

Browser screenshots and interactive visual verification require an available browser session. Authentication is required before exposing the application beyond this local deployment.

## Frontend upload proxy

Nginx allows a 210 MiB multipart request envelope; the API still enforces the
configured 200 MiB file limit. If that API setting is raised, update the proxy
limit too. Proxy read/send timeouts are 300 seconds to allow video normalization.
The previous implicit 1 MiB Nginx limit was reproduced as HTTP 413 before fixing
it. `scripts/check_upload_proxy.py` sends a generated video larger than 1 MiB
through port 8080, checks byte-range playback and deletes its upload. Run the
complete workflow through the same proxy with
`backend/.venv/Scripts/python.exe scripts/smoke.py http://127.0.0.1:8080`.
