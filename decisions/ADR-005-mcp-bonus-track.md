# ADR-005: MCP as an optional bonus surface

## Status
Accepted.

## Context
The brief asks for a RESTful API. Separately, a second surface for agent and assistant
integration is valuable in a legal-AI setting, where a document-review agent might want to
call the classifier directly as a tool.

## Decision
Expose the same classifier through a Model Context Protocol (MCP) server in `mcp/`, as an
optional, isolated bonus. It reuses `Backend.predict`, runs independently of the REST API,
and lives behind the `mcp` optional dependency so the default install does not pull it in.

## Alternatives considered
- **MCP as the core deliverable.** The brief asks for REST; making MCP central would trade a
  requested surface for an unrequested one and add surface area to defend. Rejected.
- **No MCP at all.** Misses a low-cost way to demonstrate how the classifier fits an agentic
  workflow, which is directly relevant to the domain.

## Consequences
- One inference implementation backs both surfaces, so there is no logic to keep in sync.
- The MCP server can be demonstrated and changed independently without touching the REST
  path.
- It is strictly additive: removing it has no effect on the core service.
