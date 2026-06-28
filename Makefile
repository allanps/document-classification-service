.PHONY: help install data inventory train eval bench plots test lint fmt serve docker docker-run smoke clean frontend frontend-dev demo-serve

PY ?= python
PORT ?= 8000
IMAGE ?= document-classification-service:latest
DATASET_URL ?= https://www.dropbox.com/scl/fo/bsx6t0y86eicr15xm2haa/AJvvER3VtuXJ090Bcvnh1mI?rlkey=mf7s184ymqlw7pdz64n1eymc0&st=z99aunov&dl=1

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Create venv deps (editable, with dev extras)
	$(PY) -m pip install -e ".[dev]"

data: ## Download and unpack the dataset into data/raw/
	mkdir -p data/raw
	curl -sL -o data/dataset.zip "$(DATASET_URL)"
	# The Dropbox archive carries a benign leading-slash entry that makes unzip exit
	# non-zero while still extracting, so tolerate the warning but fail if extraction
	# genuinely did not produce the class folders.
	cd data && unzip -q -o dataset.zip -d raw || [ -d raw/sport ]
	rm -f data/dataset.zip
	@echo "Dataset ready under data/raw/"

inventory: ## Profile the dataset (counts, lengths, dupes) -> eval/dataset_inventory.md
	$(PY) scripts/inventory_dataset.py

train: ## Train the default backend and persist artifacts/model.joblib
	$(PY) scripts/train.py

eval: ## Evaluate the trained model + sweep the OOD threshold -> eval/eval_report.md
	$(PY) scripts/evaluate.py

bench: ## Measure single-doc and batched inference latency on the trained model
	$(PY) scripts/benchmark.py

plots: ## Render the OOD figures used in the README -> eval/ood_*.png
	$(PY) scripts/plot_ood.py

test: ## Run the test suite with coverage
	$(PY) -m pytest --cov --cov-report=term-missing

lint: ## Lint with ruff
	ruff check src scripts tests
	ruff format --check src scripts tests

fmt: ## Auto-format with ruff
	ruff format src scripts tests
	ruff check --fix src scripts tests

serve: ## Run the API locally (reload off, one worker)
	uvicorn classifier.api.app:app --host 0.0.0.0 --port $(PORT)

frontend: ## Build the React demo UI
	cd frontend && npm install && npm run build

frontend-dev: ## Run the React demo UI with Vite dev server
	cd frontend && npm install && npm run dev

demo-serve: frontend ## Run API with auth + built frontend for local demo
	CLASSIFIER_AUTH_ENABLED=true CLASSIFIER_SERVE_FRONTEND=true \
	  uvicorn classifier.api.app:app --host 0.0.0.0 --port $(PORT)

docker: ## Build the container image
	docker build -t $(IMAGE) .

docker-run: ## Run the container, mounting artifacts
	docker run --rm -p $(PORT):8000 -v $(PWD)/artifacts:/app/artifacts $(IMAGE)

smoke: ## Curl the running API with a positive and an OOD case
	@curl -sS -X POST http://localhost:$(PORT)/classify_document \
	  -H 'Content-Type: application/json' \
	  -d '{"document_text":"NASA launched a new probe toward the outer solar system this week."}' ; echo
	@curl -sS -X POST http://localhost:$(PORT)/classify_document \
	  -H 'Content-Type: application/json' \
	  -d '{"document_text":"This is a text with nothing to do with any common topic at all."}' ; echo

smoke-auth: ## Curl the demo API using a JWT (requires CLASSIFIER_AUTH_ENABLED=true)
	@TOKEN=$$(curl -sS -X POST http://localhost:$(PORT)/auth/token \
	  -H 'Content-Type: application/json' \
	  -d '{"username":"demo","password":"demo"}' | python -c "import sys,json; print(json.load(sys.stdin)['access_token'])") && \
	curl -sS -X POST http://localhost:$(PORT)/v1/classify_document \
	  -H "Authorization: Bearer $$TOKEN" \
	  -H 'Content-Type: application/json' \
	  -d '{"document_text":"NASA launched a new probe toward the outer solar system this week."}' ; echo

screenshots: ## Capture demo UI screenshots (requires demo-serve running)
	$(PY) scripts/capture_demo_screenshots.py

evidence: ## Capture local smoke transcript -> evidence/01-smoke-auth-local.txt
	bash scripts/capture_evidence.sh

clean: ## Remove caches and build artifacts (keeps data/ and model)
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage **/__pycache__ src/*.egg-info
