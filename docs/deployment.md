# Deployment

This configuration is intended for a controlled local machine. Run `docker compose up --build -d`, inspect `docker compose ps`, and test `/ready`. PostgreSQL and video storage use named Docker volumes. The API applies Alembic migrations before starting; the worker waits for API readiness. Change default database credentials before any shared deployment. Set `VISTA_MOCK_ENABLED=false` when real adapters are installed; unavailable models must fail explicitly.

For a public service, add authentication and authorization to video, clip, review and administration endpoints, TLS, a retention policy, backups, secret management, and access logging before exposure. Mount model artifacts read-only from a trusted source. GPU support is outside this CPU mock deployment.
