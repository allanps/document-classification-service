# ADR-001: API framework

## Status
Accepted.

## Context
The brief requires a RESTful API in Python and leaves the framework open, naming Django,
Flask, and FastAPI as examples. It also asks for production-grade validation and error
handling.

## Decision
Use FastAPI with Pydantic v2, served by uvicorn.

## Alternatives considered
- **Flask.** Mature and minimal, but request validation and OpenAPI are manual or require
  extensions. More glue code for the same contract.
- **Django / DRF.** Powerful for large applications with an ORM and admin, but heavyweight
  for a single stateless inference endpoint. The migrations, settings, and app layout would
  be overhead with no payoff here.

## Consequences
- Request and response schemas are declared once as Pydantic models and drive both
  validation and the OpenAPI document at `/docs`.
- Validation failures become structured 422 responses with no extra code.
- Async routes leave room to add I/O-bound work (a remote fallback, a cache) later without
  restructuring.
- The team needs uvicorn or gunicorn with uvicorn workers to serve; this is standard and
  documented in the Makefile and Dockerfile.
