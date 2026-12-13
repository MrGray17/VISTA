# Vista

[Local release and demonstration checklist](docs/local-release.md).

Frozen transfer-model evaluation is documented in [the exploratory test report](docs/transfer-test-results.md).
Small external datasets and Git Bash acquisition/evaluation commands are in
[the external guide](docs/external-datasets.md). The [completed SCFD external evaluation](docs/scfd-external-results.md) reaches
78.60% accuracy for R3D-18 on 229 clips after heuristic overlap screening. The separate
[Movies mirror evaluation](docs/movies-external-results.md) is also complete: R3D-18
accuracy 73.74% on 198 audited clips. The [AIRTLab cam2 subset test](docs/airtlab-external-results.md)
is complete on 120 clips (345.5 MB): both models reach only 51.67% accuracy,
revealing a substantial generalization failure. No threshold or model is retuned.
Violent-Flows still requires author-provided access.

**Violence Identification through Spatio-Temporal Analysis** — Beyond watching. Understanding.

The expanded implementation is tracked in [PROJECT_STATUS.md](PROJECT_STATUS.md) and [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md). Data validation, architectures, training and evaluation commands are documented in [ml/README.md](ml/README.md).

The updated interface uses a bespoke Vista mark, an ivory/forest/orange/ink palette,
self-hosted Manrope/Space Grotesk typography, real footage previews and light/dark
themes. Transfer-learning progress and validation-only improvements are documented
in [the investigation report](docs/transfer-results.md); these do not replace the
original held-out test results.

For the current French presentation sequence, see [the six-minute walkthrough](docs/soutenance-fr.md). The rejected regularization experiments are recorded in [the ablation report](docs/regularization-results.md).

For the academic presentation, see [the demonstration guide](docs/presentation-demo.md). The application includes same-video model comparison, actual experiment evidence, reviewer notes/history, and printable analysis reports. Prepare local validation examples with `python scripts/prepare_demo.py` after starting the ML Compose configuration; this script performs no downloads.

Vista flags **potentially violent video sequences** for human review. It supports explicitly synthetic demonstrations and registered experimental CNN–LSTM/C3D checkpoints. Actual initial Hockey results are documented in [the baseline report](docs/hockey-baseline-results.md); the improved CNN–LSTM [validation candidate](docs/cnn-lstm-investigation.md) has no new held-out test result. Trained weights and videos remain local, outside Git. These experiments do not establish CCTV deployment readiness.

## Run locally

On the current laptop, Vista uses **http://127.0.0.1:8082** because Java
applications occupy 8080 and 8081. The ignored `.env` sets
`VISTA_FRONTEND_PORT=8082`; a clean checkout defaults to 8080.

RWF-2000 training and held-out evaluation are complete. The cleaned protocol
uses 1,289 train / 299 validation / 400 test videos after removing exact-copy
leakage from development. Test accuracy is 52.5% for CNN-LSTM and 74.0% for C3D;
false-positive rates are 95% and 49%, so these remain experimental baselines.
See [the measured RWF report](docs/rwf-baseline-results.md). Both new versions
are registered locally as `rwf-source-group-baseline-v1`; source footage and
checkpoints remain excluded from Git. Prepare RWF validation examples with
`python scripts/prepare_demo.py --dataset rwf2000` once the ML stack is running.

Install Docker Desktop, then run `docker compose up --build` from the repository root. Open <http://localhost:8080> for the dashboard and <http://localhost:8000/docs> for OpenAPI. Upload an MP4, submit an analysis, wait for the worker, view the incident clip, and confirm or reject the incident. The default mock scenario is `sustained`; change `VISTA_MOCK_SCENARIO` in `docker-compose.yml` to `none`, `isolated`, `intermittent`, `failure`, or `slow` for deterministic tests. Videos and database records persist in Docker volumes. Run `cd backend && uv run python ../scripts/smoke.py` to verify a running stack with a generated video that the script deletes afterward.

## Development

Backend: `cd backend && uv sync --extra dev && uv run alembic upgrade head && uv run uvicorn app.api:app --reload`. Provide PostgreSQL through `VISTA_DATABASE_URL`. Worker: `cd backend && uv run python -m app.worker`. Frontend: `cd frontend && npm ci && npm run dev`. Run backend tests with `uv run pytest` and frontend checks with `npm run lint && npm test && npm run build`. Python runtime dependencies are pinned in `backend/requirements.txt`, generated from `uv.lock`.

## Boundaries and privacy

Use only in a controlled local environment; authentication is not implemented. Uploaded surveillance footage can be sensitive. The system does not recognize individuals or infer criminal intent. Detection scores are uncalibrated and require human review. See `docs/architecture.md`, `contracts/README.md`, and `docs/team/README.md` for architecture, integration, and team work.
