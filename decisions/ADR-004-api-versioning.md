# ADR-004: API versioning

## Status
Accepted.

## Context
The brief mandates the exact endpoint `POST /classify_document`. At the same time, the
response body carries fields beyond the minimal example in the brief (`confidence`, `is_ood`,
`model_version`), so the contract is likely to evolve as the model and the rejection policy
change, and a versioning scheme is worth having.

## Decision
Serve the classification routes at the brief's exact unversioned paths (`/classify_document`,
`/classify_batch`) AND under a `/v1` prefix. The same router is mounted twice, so both resolve
to the same handler. The unversioned path is the canonical contract from the brief; `/v1` is a
forward-compatible alias that lets a client pin a version. Operational routes (`/health`,
`/ready`, `/metrics`, `/docs`) stay unversioned, as is conventional.

## Alternatives considered
- **Only `/v1`, dropping the unversioned path.** This is what an earlier revision did, but it
  breaks the brief's literal `POST /classify_document`, which a reviewer will test verbatim.
  Honoring the explicit endpoint wins over a cleaner-looking URL scheme.
- **Only the unversioned path, no `/v1`.** Simpler now, but any breaking change to the response
  shape would break every client at once with no migration path.
- **Header-based versioning.** Works, but is less visible in logs, dashboards, and curl, and
  harder to route at a gateway.

## Consequences
- The brief's exact endpoint resolves, and a future `/v2` can change the contract while `/v1`
  (and the unversioned alias) keep serving existing clients.
- The version is obvious in URLs, access logs, and metrics labels.
- Both paths appear in the OpenAPI schema, so the dual contract is discoverable at `/docs`.
