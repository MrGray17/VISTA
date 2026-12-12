# ADR 0001: Modular monolith and database queue

Accepted. Use one Python application package for API and worker with PostgreSQL for jobs. This keeps a four-person university project deployable with Docker Compose and permits clear detector contracts. Atomic claims use `FOR UPDATE SKIP LOCKED`; per-job owner tokens fence stale workers. We accept at-least-once processing and periodic API polling. Revisit only if measured throughput or latency requires another queue.
