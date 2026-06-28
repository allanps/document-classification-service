# Infrastructure

Visual map of the Trellis **demo** deployment on Google Cloud. Every box maps to a resource in
[`deploy/main.tf`](../deploy/main.tf). Runbook: [`deploy.md`](deploy.md). System reasoning:
[`architecture.md`](architecture.md).

One container image runs a single Cloud Run service: FastAPI serves the REST API, the baked
`model.joblib`, and the static React bundle at `/` when `CLASSIFIER_SERVE_FRONTEND=true`.

## 1. Topology

```mermaid
flowchart LR
  browser([Browser]) -->|HTTPS| run

  subgraph run[Cloud Run trellis-api]
    ui["Static UI\n/"]
    api["FastAPI\n/v1/* /auth/* /docs"]
    model["model.joblib\n(in image)"]
  end

  api --> model

  sm["Secret Manager\ntrellis-jwt-secret\ntrellis-demo-password"] -. env mount .-> run
  ar["Artifact Registry\ntrellis (DOCKER)"] -. image .-> run
  sa["Service account\ntrellis-runtime"] -. identity .-> run
```

The service is public (`allUsers` invoker). JWT protects classification routes inside the app;
`/health` and `/ready` stay open for Cloud Run probes.

## 2. Request lifecycle (authenticated classify)

```mermaid
sequenceDiagram
  participant B as Browser
  participant A as trellis-api
  participant M as TF-IDF model

  B->>A: POST /auth/token (demo credentials)
  A-->>B: JWT access_token
  B->>A: POST /v1/classify_document + Bearer
  A->>A: Pydantic validate, size guard
  A->>M: predict(text)
  M-->>A: label, scores, OOD decision
  A-->>B: 200 ClassifyResponse
```

Explain follows the same path via `POST /v1/explain_classification`, reusing `Backend.predict`
and the shared `build_explanation` helper used by the MCP tool.

## 3. Identity and secrets

```mermaid
flowchart TB
  sa["trellis-runtime"]

  sa --> r1["roles/secretmanager.secretAccessor"]
  sa --> run["Cloud Run trellis-api"]

  sm_jwt["trellis-jwt-secret"] --> run
  sm_pw["trellis-demo-password"] --> run

  allusers([allUsers]) -->|run.invoker| run
```

Application auth is HS256 JWT signed with `CLASSIFIER_JWT_SECRET` (from Secret Manager in cloud,
env var locally). Demo login uses `CLASSIFIER_DEMO_USERNAME` / `CLASSIFIER_DEMO_PASSWORD`.

## 4. What is intentionally not here

Unlike a multi-service pipeline, this demo does not provision Cloud SQL, Cloud Tasks, or a
separate worker. The model is stateless and CPU-bound; horizontal scale is "more Cloud Run
replicas" with the same image. Rate limiting and WAF belong at the ingress in production.

## 5. Local parity

`make demo-serve` runs the same single-process shape: API + frontend + model on port 8000, auth
enabled with demo credentials. See [`deploy.md`](deploy.md) for the cloud path.
