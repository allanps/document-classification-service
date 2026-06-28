# Document Classification Service

Classifies a text document into one of ten topical categories, and rejects documents that
belong to none of them as `other`. The model is exposed over a production-shaped REST API.

This README is written to be read top to bottom. It explains not just what the code does
but why each decision was made and which alternatives were rejected, because the brief
states plainly that the thought process matters more than the raw metric.

## 30 second tour

Requires Python 3.11+ (see [Running it](#running-it) for why); use a fresh virtualenv.

```bash
make install      # editable install with dev extras (use a venv)
make data         # download and unpack the dataset into data/raw/
make inventory     # profile the dataset -> eval/dataset_inventory.md
make train        # train + calibrate -> artifacts/model.joblib
make eval         # held-out metrics + OOD analysis -> eval/eval_report.md
make test         # up to 52 tests, ~96% coverage
make serve        # run the API on http://localhost:8000  (/docs for OpenAPI)
make smoke        # curl a positive case and an out-of-distribution case
```

Or with Docker:

```bash
make train && make docker && make docker-run
```

## The problem, and how I read the brief

The task is multi-class document classification over 11 labels, with `other` treated
specially. Four signals in the brief shaped every decision that follows:

1. **"The process is what matters; performance is not being directly evaluated."** This is
   an invitation to show judgment, not to chase a leaderboard. So the model is the simplest
   thing that fits the data well, and the effort goes into the reasoning, the API, the
   evaluation, and the scaling story.
2. **"Develop the API in a manner similar to a production environment."** Validation,
   structured errors, logging, metrics, health and readiness probes, containerization, and
   tests are all in scope. This is not a notebook.
3. **"Consider computational cost and inference time when scaling to millions of
   documents."** This pushes hard toward a cheap, fast model and away from large neural
   networks or per-document LLM calls. See [scaling analysis](docs/scaling-analysis.md).
4. **"The `other` folder must not be used for training; it tests whether the model can flag
   unrecognized documents."** This is the key technical subtlety: `other` is an
   out-of-distribution (OOD) detection problem, not an eleventh class. See below.

## What the data told me

`make inventory` produces [eval/dataset_inventory.md](eval/dataset_inventory.md). The
headline facts that drove the design:

- **1,000 training documents, 10 classes, exactly 100 each.** Perfectly balanced, small,
  and clean UTF-8 English news-style prose.
- **8 exact-duplicate groups** within classes. Left unchecked, a duplicate split across
  train and validation would leak and inflate metrics, so duplicates are collapsed before
  splitting. The label folder `technologie` is normalized to `technology`. After dedup the
  corpus is split 80/20 into **793 training and 199 validation** documents.
- **Only 6 `other` documents.** They are near-distribution English prose (folklore tales,
  local human-interest stories), not gibberish. Two are explicit markers ("this text has
  nothing to do with the common topics"). This rules out naive garbage detection and means
  six samples are far too few to calibrate a threshold against without overfitting.

A small, balanced, clean, topically distinct corpus is the textbook case where a linear
model over TF-IDF features is strong, fast, and entirely defensible.

## Design decisions

Each decision has a short Architecture Decision Record under [decisions/](decisions/).

| Decision | Choice | Rejected alternative | Why |
|---|---|---|---|
| Model ([ADR-002](decisions/ADR-002-model-choice.md)) | TF-IDF word n-grams + logistic regression (char n-grams optional behind a flag) | Fine-tuned transformer; per-document LLM | Sub-millisecond CPU inference, near-zero cost at scale, trivial to ship as one file. The data does not need more. |
| OOD ([ADR-003](decisions/ADR-003-ood-strategy.md)) | Two-signal rule: low max-probability OR low top-two margin | Single max-probability threshold; a trained `other` class | On the 6 OOD samples a single proba cut suffices; the margin is a deliberate robustness hedge for OOD the samples do not represent. Training on `other` is explicitly forbidden. |
| API framework ([ADR-001](decisions/ADR-001-framework-choice.md)) | FastAPI | Flask, Django | Native async, Pydantic validation, automatic OpenAPI. |
| Versioning ([ADR-004](decisions/ADR-004-api-versioning.md)) | `/v1` path prefix | Unversioned | Lets the response contract evolve without breaking clients. |
| Scaling ([ADR-006](decisions/ADR-006-scaling-strategy.md)) | Single fast model + batch endpoint + horizontal scale | Tiered model with LLM fallback | The fast model is accurate enough that a fallback adds cost and latency for no measurable gain here. |
| MCP ([ADR-005](decisions/ADR-005-mcp-bonus-track.md)) | Optional, isolated bonus surface in `mcp/` | MCP as the core | The brief asks for REST. MCP is offered as a second surface for agent integration, not a replacement. |

## Architecture

![Request pipeline: a POST to /classify_document passes through the RequestContext and body-size middlewares, then Pydantic validation, the Backend protocol, the TF-IDF pipeline, and the OOD rule, returning a ClassifyResponse with label, confidence, is_ood, and model_version](docs/diagrams/00-architecture.png)

A request passes through two middlewares (a correlation id with access logging, then an
early body-size guard), Pydantic validation, and a `Backend` protocol before it reaches the
model. The route layer depends only on that protocol, so swapping the TF-IDF model for an
embedding model is a configuration change (`CLASSIFIER_MODEL_BACKEND`), not a code change.
Full detail in [docs/architecture.md](docs/architecture.md).

## The interesting part: detecting `other`

The model is trained on ten classes only. A document that fits none of them must be flagged
`other`, with no negative examples to learn from. The decision has to come from the shape of
the probability vector.

![The two-signal OOD decision: from the probability vector compute the top-class probability and the margin to the runner-up, reject as other when either falls below its threshold, otherwise keep the predicted class](docs/diagrams/01-ood-decision.png)

The decision uses two signals from that vector. A **low top-class probability** flags a
diffuse distribution with no confident class. A **small margin between the top two classes**
flags a model split between two classes with no decisive winner, even when the top probability
is not low. The rule rejects when **either** signal is weak:

```
out-of-distribution  <=>  max_proba < proba_threshold  OR  margin < margin_threshold
```

On the six `other` documents the dataset ships, the top-probability signal alone catches every
one (all six score below 0.20). So why include the margin? Because six samples cannot tell me
that all out-of-distribution text will look diffuse. The failure mode the sample does not
contain is off-topic text that lands moderately confident on one class while splitting its
mass: a normal-looking top probability with no clear winner. The margin is a cheap second
signal for exactly that case. I treat the rule as a deliberate robustness hedge rather than a
fitted classifier, and the cost is a small rise in in-domain documents flagged: about **3.5%**
at this operating point, against about **1%** for the top-probability signal alone. Both
thresholds are calibrated from low percentiles of the correctly-classified in-domain validation
signals (1st percentile for probability, 2nd for margin), **not** fitted to the six OOD
samples, and both are tunable, so an operator who trusts that their OOD looks diffuse can dial
toward the single signal. All six OOD probes are caught. Full reasoning in
[ADR-003](decisions/ADR-003-ood-strategy.md); the measured numbers and the small-sample caveat
are in [eval/eval_report.md](eval/eval_report.md).

The plot below is the rule on real data: each blue dot is a validation document, each red
cross is one of the six OOD probes. The probes collapse into the bottom-left reject region
(low probability, low margin) while the in-domain documents sit on the high-confidence
diagonal. Only three in-domain documents fall left of the probability threshold.

![OOD decision space: a scatter of top-class probability against margin, with in-domain validation documents on the high-confidence diagonal and the six out-of-distribution probes clustered in the low-probability low-margin reject region](eval/ood_decision_space.png)

A useful side effect: when the model is genuinely unsure (for example a one-line fragment),
it abstains with `other` rather than guessing. In a legal context, abstaining on a document
you cannot confidently place is the safer behavior.

## Results

Measured on a held-out, stratified 20% split the model never saw (`make eval`), with the
default word-only model:

- Macro F1 **0.98**, accuracy **0.98** across the ten classes. The classifier never saw these
  documents in training, so this is an out-of-sample figure.
- OOD probes rejected: **6 of 6**, with about **3.5%** of in-domain documents falsely flagged.
  The OOD thresholds are calibrated on this same validation split, so the 3.5% is an in-sample
  figure (a lower bound on the true false-OOD rate), not an out-of-sample estimate like the
  F1 above.
- Single-signal separability ROC-AUC around **0.99** for max-probability, margin, and
  entropy.
- Enabling character n-grams (`make train` with `--use-char-ngrams`) raises macro F1 to about
  **0.99** at roughly three times the inference cost; see the scaling analysis.

![Confusion matrix of the ten classes on the held-out validation split, near-diagonal with only a few off-diagonal errors between topically adjacent classes](eval/confusion_matrix.png)

The confusion matrix shows the ten classes cleanly separated, with the few errors falling
between topically adjacent classes. The operating curve below traces the OOD tradeoff as the
probability threshold moves: recall of the six probes saturates by about 0.20 while in-domain
retention stays near 100%, so the chosen operating point keeps essentially all in-domain text
and still catches every probe.

![OOD operating curve: as the max-probability threshold increases, OOD recall reaches one by about 0.20 and stays there while in-domain retention only starts dropping past 0.3, with the operating point marked at 0.274](eval/ood_operating_curve.png)

These numbers are strong because the corpus is clean and the classes are distinct. Per the
brief, they are reported for completeness, not offered as the point of the exercise. The
six-sample OOD figure is a sanity check, not a robust estimate, and the report says so.

## Scaling to millions of documents

Short version (full version in [docs/scaling-analysis.md](docs/scaling-analysis.md)):

- Inference is a sparse vector transform and a dot product: about 0.9 ms median per document
  on one CPU core, no GPU, no network call. That is roughly 1,000 documents per second per
  core one at a time.
- Classifying in batches amortizes the per-call overhead and reaches about 2,000 to 2,500
  documents per second per core, so one million documents take about seven to eight minutes
  on a single core and the marginal compute cost is a fraction of a cent. The `POST
  /classify_batch` endpoint and stateless horizontal scaling cover higher volumes.
- The model is a single ~4.7 MB file that loads in well under a second, so replicas are
  cheap to spin up.

The contrast with a per-document LLM call is stark: that path would cost thousands of
dollars and hours of latency for the same million documents, for no accuracy gain on this
data. Knowing when not to reach for a large model is the core of the brief's scaling question.

## API reference

### POST /classify_document

This is the exact endpoint from the brief. The same handler is also served under `POST
/v1/classify_document` as a forward-compatible alias, so a client can pin a version while the
unversioned path keeps matching the brief (see [ADR-004](decisions/ADR-004-api-versioning.md)).

Request:

```json
{ "document_text": "string, required" }
```

Success (200):

```json
{
  "message": "Classification successful",
  "label": "space",
  "confidence": 0.92,
  "is_ood": false,
  "model_version": "tfidf-logreg-45501feat-793docs"
}
```

`label` is one of the ten classes, or `other` when the document is rejected. `is_ood` makes
that rejection explicit so a client can branch on it.

### Status codes

| Code | When | Body |
|---|---|---|
| 200 | Classified, including `other` | `ClassifyResponse` |
| 422 | Missing field, wrong type, empty or whitespace-only text | error envelope, code `VALIDATION_ERROR` |
| 413 | Body or document exceeds the size limit | error envelope, code `PAYLOAD_TOO_LARGE` |
| 503 | Model not loaded | error envelope, code `MODEL_NOT_LOADED` |
| 500 | Unexpected error | error envelope, code `INTERNAL_ERROR` |
| 404 / 405 | Unknown path or wrong method | FastAPI default `{ "detail": ... }` (these are framework responses, not part of the designed contract) |

Every designed error shares one envelope, so clients branch on a stable code and can quote
the request id when reporting a problem:

```json
{ "error": { "code": "VALIDATION_ERROR", "message": "document_text: ...", "request_id": "..." } }
```

### Other endpoints

- `POST /classify_batch` (also `POST /v1/classify_batch`) classifies a list of documents in
  one call.
- `GET /health` liveness; `GET /ready` readiness (is the model loaded).
- `GET /metrics` Prometheus counters and a latency histogram.
- `GET /docs` interactive OpenAPI.

## Running it

Local, in a virtualenv. The project requires **Python 3.11+**: the current scikit-learn,
scipy, and numpy releases it depends on dropped 3.10, so `pyproject.toml` pins the floor at
3.11 and `make install` fails fast with a clear message on anything older. Use a 3.11
interpreter explicitly if your default `python3` is older:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
make install && make data && make train && make serve
```

`make data` downloads the dataset from the link in the brief. On an offline or firewalled
machine the download will fail; in that case place the per-class folders (`business/`,
`sport/`, ... and `other/`) directly under `data/raw/` by hand and skip `make data`. The
training and evaluation scripts only read from `data/raw/`, so the source of the files does
not matter.

Docker:

```bash
make train          # produce artifacts/model.joblib first
make docker
make docker-run     # serves on :8000, mounting artifacts/
```

Configuration is environment-driven; see [.env.example](.env.example). The most useful
knobs are `CLASSIFIER_MODEL_BACKEND`, `CLASSIFIER_OOD_PROBA_THRESHOLD`, and
`CLASSIFIER_OOD_MARGIN_THRESHOLD`.

## Testing

`make test` runs up to 52 tests at about 96% coverage. The unit and API tests are hermetic:
they train a tiny synthetic model in a fixture, so they pass on a fresh clone without the
dataset. A separate integration suite asserts validation accuracy and OOD rejection against
the real corpus and skips cleanly when the model has not been trained yet; the bonus MCP
surface has its own hermetic tests that skip when the optional `mcp` extra is not installed.
A bare clone after `make install` therefore runs the hermetic subset and reports 52 once the
model is trained and the `mcp` extra is present.

## Repository layout

```
src/classifier/
  config.py            labels, paths, label normalization
  data.py              loading, dedup, stratified split
  ood.py               two-signal OOD detection and threshold calibration
  pipeline.py          model construction, training, persistence
  registry.py          backend selection
  backends/            Backend protocol + tfidf implementation
  api/                 FastAPI app, routes, schemas, errors, middleware, metrics
scripts/               inventory_dataset.py, train.py, evaluate.py, benchmark.py, plot_ood.py
tests/                 unit, api, integration
eval/                  generated reports, tables, and figures (committed)
decisions/             Architecture Decision Records
docs/                  architecture, scaling analysis, and rendered diagrams
mcp/                   optional Model Context Protocol server (bonus)
```

## Scope and non-goals

A few production concerns are deliberately left out, because for this exercise they would add
surface without showing more judgment:

- **Authentication, authorization, CORS, and rate limiting.** In a real deployment these sit
  at the gateway or ingress in front of the service, not inside the classifier. They are a
  configuration concern, kept out so the code stays focused on the classification contract.
- **In-process metrics aggregation across workers.** The documented scaling model is stateless
  horizontal replicas, each scraped independently and summed at query time, so a per-process
  Prometheus registry is correct. Multi-worker-per-container aggregation is intentionally not
  wired up.

## Limitations and next steps

- Six OOD samples cannot robustly characterize the rejection boundary. With more, I would
  estimate a full ROC and pick the operating point against a target false-OOD rate.
- The model is trained on news-style prose. Very short fragments and out-of-genre text get
  lower confidence and lean toward `other`; that is the intended abstain behavior but worth
  stating.
- An embedding backend is wired behind `CLASSIFIER_MODEL_BACKEND=embedding` for cases where
  semantic similarity would help (short or paraphrased text). It is opt-in so the default
  install stays light.

## Bonus: MCP server

`mcp/` exposes the same classifier as a Model Context Protocol tool, so an agent or an IDE
assistant can call it directly. It reuses `Backend.predict`, runs independently of the REST
API, and is entirely optional. See [mcp/README.md](mcp/README.md).

## Demo branch (`demo`)

The approved case study lives on `main`. Branch `demo` adds JWT auth, a React demo console,
an MCP-compatible explain endpoint, and Terraform for a single Cloud Run service on GCP.

```bash
make install && make train && make demo-serve
# http://localhost:8000 , sign in with demo / demo
```

Deploy runbook: [docs/deploy.md](docs/deploy.md). Infrastructure map: [docs/infrastructure.md](docs/infrastructure.md).
Evidence captures: [evidence/](evidence/README.md). Full-stack walkthrough (PT, screenshots, **local only**):
see `../presentation/trellis-walkthrough-demo-pt.pdf` in the parent folder (not in this git repo).

### Demo console

One page: paste or pick a sample, classify, then explain. The **Agent view** panel mirrors the MCP
`explain_classification` tool (top-k scores and OOD signals). Sample chips use texts verified against
the shipped model so live demos do not false-flag as `other`.

![Classify an in-domain space document](frontend/docs/demo-classify-space.png)

![Reject an out-of-distribution document as other](frontend/docs/demo-classify-ood.png)

![Explain panel with OOD signals](frontend/docs/demo-explain-ood.png)

Frontend details: [frontend/README.md](frontend/README.md).
