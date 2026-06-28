# Evidence

Captured outputs that prove the demo stack behaves as documented. Fill the **cloud** section
after the first real `terraform apply`; the **local** section records a reproducible baseline.

## Local demo (captured)

| | |
|---|---|
| Branch | `demo` |
| Command | `make demo-serve` (auth + frontend + model) |
| Date | 2026-06-28 |
| Tests | 56 passed, 1 skipped, 97% coverage (`make test`) |

### Flows exercised

See `01-smoke-auth-local.txt` for raw curl output:

| Step | Expected |
|------|----------|
| `GET /health` | 200, `status=ok` |
| `GET /ready` | 200, `model_loaded=true` |
| `POST /auth/token` | 200, bearer token |
| Classify without token | 401 `UNAUTHORIZED` |
| Space chip text + classify | `label=space`, `is_ood=false` |
| OOD chip text + classify | `label=other`, `is_ood=true` |
| `POST /v1/explain_classification` | top-k + OOD signals |

Screenshots: `../../presentation/walk-assets/` (outside this git repo).

## Cloud deploy (fill after apply)

| | |
|---|---|
| Commit | |
| Image | |
| Region | |
| Service URL | |
| Date | |

Add `02-smoke-auth-cloud.txt` with the same curl sequence against the Cloud Run URL.

## Reproducing locally

```bash
make install && make train && make demo-serve
make test
make smoke-auth
bash scripts/capture_evidence.sh   # rewrites 01-smoke-auth-local.txt
```

## Teardown

```bash
cd deploy && terraform destroy ...
```
