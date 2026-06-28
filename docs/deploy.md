# Demo deployment on Google Cloud (branch: demo)

The case-study submission stays on `main`. This branch adds JWT auth, a React demo UI,
an MCP-compatible explain endpoint, and Terraform for a single Cloud Run service.

## What gets deployed

```
Browser ──▶ Cloud Run (trellis-api)
                 ├── /              React demo UI
                 ├── /auth/token    demo JWT
                 ├── /v1/classify_document
                 ├── /v1/explain_classification
                 ├── /health /ready /metrics
                 └── model artifact baked into the image
```

Secrets (`CLASSIFIER_JWT_SECRET`, `CLASSIFIER_DEMO_PASSWORD`) are mounted from Secret Manager.

## Prerequisites

- GCP project with billing enabled
- `gcloud` authenticated
- Terraform >= 1.5
- Trained model at `artifacts/model.joblib` (`make train`)
- Node 20+ for local frontend builds

## Build and push

```bash
REGION=us-central1
PROJECT=<your-project>
cd deploy && terraform init && \
  terraform apply -var project_id=$PROJECT -var image=placeholder \
    -var jwt_secret=placeholder -var demo_password=placeholder \
    -target=google_artifact_registry_repository.trellis && cd ..
IMAGE=$REGION-docker.pkg.dev/$PROJECT/trellis/trellis:$(git rev-parse --short HEAD)
gcloud auth configure-docker $REGION-docker.pkg.dev
docker build -t "$IMAGE" .
docker push "$IMAGE"
```

## Provision

```bash
cd deploy
export TF_VAR_jwt_secret=$(openssl rand -hex 32)
export TF_VAR_demo_password='choose-a-demo-password'
terraform apply \
  -var project_id=$PROJECT \
  -var image="$IMAGE" \
  -var region=$REGION
terraform output service_url
```

Open the `service_url` in a browser. Sign in with `demo` and the password you passed above.

See also [infrastructure.md](infrastructure.md) and [evidence/README.md](../evidence/README.md).

## Local demo stack

Terminal 1 — API with auth + built frontend:

```bash
make install
make frontend
CLASSIFIER_AUTH_ENABLED=true CLASSIFIER_SERVE_FRONTEND=true make serve
```

Terminal 2 — MCP (stdio, for Cursor / Claude Desktop):

```bash
pip install -e '.[mcp]'
python mcp/server.py
```

Cursor config: copy `mcp/cursor.example.json` to your local MCP settings (not committed).

## Tear down

```bash
cd deploy
terraform destroy -var project_id=$PROJECT -var image="$IMAGE" \
  -var jwt_secret=dummy -var demo_password=dummy
```
