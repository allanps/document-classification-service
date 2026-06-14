# ADR-006: Scaling to millions of documents

## Status
Accepted.

## Context
The brief asks to consider computational cost and inference time when classifying millions
of documents. This is a primary design axis, not an afterthought.

## Decision
Ship a single fast CPU model, add a batch endpoint, and scale horizontally. Do not add a
tiered model with an LLM fallback.

## Alternatives considered
- **Tiered model: fast classifier with an LLM fallback on low confidence.** A common senior
  pattern, and tempting given the OOD work already computes a confidence signal. Rejected
  here because the fast model already reaches macro F1 around 0.99 on this data, so a
  fallback would add cost, latency, and a second failure mode to the large majority of the
  small fraction of low-confidence cases, for no measurable accuracy gain. The low-confidence
  cases are mostly genuine `other` documents that should be rejected, not escalated. The
  hook is documented as a future option rather than built speculatively.
- **GPU batch inference with a transformer.** Justified only if accuracy demanded it. It does
  not here, and it raises the cost floor.

## Consequences
- Inference is a sparse transform plus a dot product: well under a millisecond per document
  on one core, no GPU, no network call. One million documents is minutes of single-threaded
  CPU and a fraction of a cent of compute.
- `POST /v1/classify_batch` amortizes per-request overhead for bulk callers.
- The service is stateless, so replicas scale linearly behind a load balancer. The artifact
  is a few megabytes, so cold start is a couple of seconds.
- If a future class set becomes genuinely ambiguous, the confidence signal and the async
  routes leave room to add a fallback without restructuring. Detail in
  docs/scaling-analysis.md.
