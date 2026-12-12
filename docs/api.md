# API

Interactive OpenAPI is served at `/docs`; all application resources are under `/api/v1`. Upload a video with multipart field `file` to `POST /api/v1/videos`, then submit `POST /api/v1/analyses` with JSON `{ "video_id": "...", "model_id": "mock" }`. The response is HTTP 202 and includes a job ID. Poll `GET /api/v1/analyses/{id}` until `COMPLETED` or `FAILED`. Read incidents from `GET /api/v1/incidents`, stream a clip from `GET /api/v1/incidents/{id}/clip`, and review with `PATCH /api/v1/incidents/{id}/review` and `{ "status": "CONFIRMED" }` or `REJECTED`.

`GET /health` checks the process; `GET /ready` checks the database. Lists use `limit` and `offset` where available. Mock mode must be enabled and is exposed by `GET /api/v1/models` and `GET /api/v1/statistics`. Video files are only served through the API. `GET /api/v1/videos/{id}/content` supports HTTP range requests through Starlette's file response.

Videos, analyses and incidents return `{ "items": [...], "total": N }`. The total counts all records matching the filters before pagination. Video search uses `search`; analyses can filter by `video_id`; incidents can filter by `video_id`, `job_id` and `review_status` (`PENDING`, `CONFIRMED`, `REJECTED`). Limits are capped at 100. Analysis/incident ordering includes an ID tie-breaker so equal creation times do not reorder pages arbitrarily.

The frontend queries each video's analysis history separately from the overview feed. Selecting an older incident fetches its job directly, so it remains reachable even when absent from the first history page. Completed analysis timelines fetch that job's full incident list through paginated requests.
