# ADR-004: API versioning

## Status
Accepted.

## Context
The response body carries fields beyond the minimal example in the brief (`confidence`,
`is_ood`, `model_version`). The contract is likely to evolve as the model and the rejection
policy change.

## Decision
Prefix classification routes with `/v1`. Operational routes (`/health`, `/ready`,
`/metrics`, `/docs`) stay unversioned, as is conventional.

## Alternatives considered
- **No versioning.** Simpler now, but any breaking change to the response shape would break
  every client at once with no migration path.
- **Header-based versioning.** Works, but is less visible in logs, dashboards, and curl, and
  harder to route at a gateway.

## Consequences
- A future `/v2` can change the contract while `/v1` keeps serving existing clients.
- The version is obvious in URLs, access logs, and metrics labels.
