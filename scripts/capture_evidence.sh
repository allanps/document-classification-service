#!/usr/bin/env bash
# Capture local smoke evidence for evidence/01-smoke-auth-local.txt
set -euo pipefail
PORT="${PORT:-8000}"
BASE="http://localhost:${PORT}"
OUT="$(dirname "$0")/../evidence/01-smoke-auth-local.txt"

exec > >(tee "$OUT") 2>&1

echo "# Local smoke capture — $(date -Iseconds)"
echo "# Requires: make demo-serve on port $PORT"
echo

echo "## GET /health"
curl -sS "$BASE/health"
echo

echo "## GET /ready"
curl -sS "$BASE/ready"
echo

echo "## POST /auth/token"
TOKEN=$(curl -sS -X POST "$BASE/auth/token" \
  -H 'Content-Type: application/json' \
  -d '{"username":"demo","password":"demo"}' | python3 -c "import sys,json; print(json.load(sys.stdin)['access_token'])")
curl -sS -X POST "$BASE/auth/token" \
  -H 'Content-Type: application/json' \
  -d '{"username":"demo","password":"demo"}'
echo

echo "## POST /v1/classify_document (no token) — expect 401"
curl -sS -X POST "$BASE/v1/classify_document" \
  -H 'Content-Type: application/json' \
  -d '{"document_text":"NASA launched a probe."}' || true
echo

echo "## POST /v1/classify_document — space"
curl -sS -X POST "$BASE/v1/classify_document" \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"document_text":"NASA launched a new probe toward the outer solar system this week."}'
echo

echo "## POST /v1/classify_document — OOD"
curl -sS -X POST "$BASE/v1/classify_document" \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"document_text":"This is a text with nothing to do with any common topic at all."}'
echo

echo "## POST /v1/explain_classification — OOD"
curl -sS -X POST "$BASE/v1/explain_classification" \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"document_text":"This is a text with nothing to do with any common topic at all.","top_k":3}'
echo

echo "# done"
