# Trellis Demo Console

Minimal React UI for the `demo` branch: JWT login, single-document classification, and an
**Agent view** that mirrors the MCP `explain_classification` tool (top-k scores + OOD signals).

Stack: Vite + React 18 + TypeScript + Tailwind.

## Screenshots

In-domain classification (Space example, validated against the shipped model):

![Classify space document](docs/demo-classify-space.png)

Out-of-distribution rejection (`other`, `is_ood=true`):

![Classify OOD document](docs/demo-classify-ood.png)

Explain panel (same OOD text: probability vector + OOD signals):

![Explain classification agent view](docs/demo-explain-ood.png)

## Run

Against the API locally (Vite proxies to port 8000):

```bash
# terminal 1
make demo-serve

# terminal 2
cd frontend && npm install && npm run dev
```

Or open the built bundle served by FastAPI: `make demo-serve` then http://localhost:8000 .

Default demo credentials when `CLASSIFIER_AUTH_ENABLED=true`: **demo** / **demo**.

## API calls

The UI uses the same routes as external clients:

| Action | Route |
|--------|-------|
| Login | `POST /auth/token` |
| Classify | `POST /v1/classify_document` + Bearer |
| Explain | `POST /v1/explain_classification` + Bearer |
| Categories | `GET /v1/categories` (public) |
| Readiness | `GET /ready` (public) |

## Demo chips

The three quick-fill chips use texts **verified** against the production model. Short hand-typed
sentences often abstain as `other`; use the chips or full dataset articles for demos.

## Regenerate screenshots

With `make demo-serve` running:

```bash
python scripts/capture_demo_screenshots.py
```

Copies land in `../../presentation/walk-assets/` and `frontend/docs/`.
