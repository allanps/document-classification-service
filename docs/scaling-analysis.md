# Scaling analysis

The brief asks to consider computational cost and inference time when classifying millions
of documents. This note quantifies it. The numbers below were measured on a single core of an
Intel Core i7-10700K (3.8 GHz) with the default word-only model; no GPU is involved. Absolute
figures depend on the CPU and on load, and vary run to run, so they are rounded and given as
ranges where it matters. Reproduce them on your own hardware against a trained artifact with
`make bench` (`scripts/benchmark.py`).

## Measured inference cost

| Metric | Value (default word-only model) |
|---|---|
| Single-document latency, median | ~0.9 ms |
| Single-document latency, p95 | ~2 ms |
| Throughput, one document at a time | ~1,000 to 1,200 documents / second / core |
| Throughput, batched | ~2,000 to 2,500 documents / second / core |
| One million documents, single core (batched) | ~7 to 8 minutes |
| Model artifact size | ~4.7 MB |
| Container resident memory | ~135 MB |

Inference is a sparse TF-IDF transform followed by a logistic-regression dot product. There
is no GPU, no model server, and no network call on the hot path. Throughput depends on batch
size: classifying one document per call is bound by per-call overhead (~1,000 docs/sec/core),
while classifying in batches amortizes that overhead and roughly doubles it (~2,000 to 2,500
docs/sec/core).

## Cost at one million documents

Classifying in batches at roughly 2,000 to 2,500 documents per second per core, one million
documents take about seven to eight minutes on a single core, or about a minute across a
handful of cores (roughly twice as long if classified one at a time). The marginal compute
cost is the price of a few CPU-core-minutes, a fraction of a cent on commodity cloud
instances. Storage and transfer dominate over compute at this size.

For contrast, classifying the same million documents with a per-document call to a hosted
large language model would cost on the order of thousands of dollars and many hours of
wall-clock time, bounded by rate limits, for no measurable accuracy gain on this corpus.
That comparison is the core of [ADR-006](../decisions/ADR-006-scaling-strategy.md): the
right model here is the cheap one.

## The accuracy/cost lever

Adding character n-grams (`--use-char-ngrams`) was measured to raise macro F1 from about
0.98 to about 0.99, at several times the latency (about 3 to 4 ms median), three times the
artifact size (about 13 MB), and no improvement in OOD separation. The default keeps the
cheaper model because the brief de-emphasizes the last point of accuracy and emphasizes cost
at scale. The flag exists so the trade-off can be flipped deliberately when accuracy is
worth the cost.

## Scaling the service

- **Statelessness.** The API holds only an immutable model in memory, so replicas scale
  linearly behind a load balancer. No shared state, no coordination.
- **Batch endpoint.** `POST /classify_batch` runs one vectorized pass over the whole list
  rather than a per-document loop, so bulk callers get the batched throughput above instead of
  the per-request rate.
- **Cold start.** A 4.7 MB artifact loads in well under a second, so autoscaling and
  spot/preemptible replicas are practical.
- **Backpressure and limits.** A request body-size guard rejects oversized payloads early,
  and the latency histogram and per-class counters at `/metrics` give the signals an
  autoscaler and an on-call engineer need.
- **Drift and retraining.** At millions of documents the risk is not throughput but silent
  distribution shift. The per-class prediction counters and the OOD rejection rate at
  `/metrics` are the early-warning signals: a drifting class mix or a climbing rejection
  rate means the corpus has moved. Retraining is cheap by design (seconds of CPU via
  `make train`) and the artifact carries its own version, so a refresh is a retrain plus a
  rolling redeploy, with the `model_version` field in every response making the rollout
  observable.

## When this design would change

If a future label set became genuinely ambiguous, so that the fast model produced many
borderline cases that were not simply out-of-distribution, the confidence signal already
computed for OOD detection is the natural trigger for a second-tier model on just those
cases. Adding that call would be an isolated change to the endpoint, not a restructuring.
It is deliberately not built now, because on this data the borderline cases are mostly
genuine `other` documents that should be rejected, not escalated.
