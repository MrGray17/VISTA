# Vista architecture

Vista is a modular monolith. FastAPI and the worker share domain code and PostgreSQL while running as separate processes. The UI polls the API. Files live on a persistent volume. No real model is bundled.

```mermaid
flowchart LR
  Operator --> React
  React --> FastAPI
  FastAPI --> PostgreSQL
  FastAPI --> Storage
  Worker --> PostgreSQL
  Worker --> Storage
  Worker --> Detector[Detector adapter]
```

```mermaid
sequenceDiagram
  participant U as Operator
  participant A as API
  participant D as PostgreSQL
  participant W as Worker
  U->>A: Upload video
  A->>D: Save metadata
  U->>A: Submit analysis
  A->>D: Insert PENDING job
  A-->>U: 202 Accepted
  W->>D: Claim with SKIP LOCKED
  W->>W: Decode clips and predict
  W->>D: Renew lease and progress
  W->>D: Commit incidents and COMPLETED
  U->>A: Poll job and incidents
```

```mermaid
erDiagram
  VIDEO ||--o{ ANALYSIS_JOB : has
  VIDEO ||--o{ INCIDENT : contains
  ANALYSIS_JOB ||--o{ INCIDENT : produces
  INCIDENT ||--o| ALERT : triggers
```

```mermaid
stateDiagram-v2
  [*] --> PENDING
  PENDING --> PROCESSING
  PROCESSING --> COMPLETED
  PROCESSING --> PENDING: transient retry or expired lease
  PROCESSING --> FAILED
  PENDING --> CANCELLED
  PROCESSING --> CANCELLED
  FAILED --> PENDING: manual retry under attempt limit
```

All persisted timestamps are UTC. Clip timestamps use video-relative seconds. Jobs use short transactions and do not hold a lock during inference. This MVP is for controlled local use without user authentication.
