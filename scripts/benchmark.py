"""Measure inference latency and throughput on the trained model (`make bench`).

Reproduces the numbers quoted in docs/scaling-analysis.md: single-document median and p95
latency, per-call throughput, and batched throughput. Runs against real corpus documents
so the text lengths match what the measurements claim.
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

from classifier.config import DEFAULT_MODEL_PATH
from classifier.data import load_training_corpus
from classifier.registry import load_backend


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the trained classifier.")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--backend", choices=("tfidf", "embedding"), default="tfidf")
    parser.add_argument("--singles", type=int, default=500, help="single-document calls to time")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--batches", type=int, default=10, help="batched calls to time")
    args = parser.parse_args()

    if not Path(args.model_path).exists():
        raise SystemExit(f"No model at {args.model_path}; run `make train` first.")
    backend = load_backend(args.backend, args.model_path)
    texts = load_training_corpus().texts
    if not texts:
        raise SystemExit("No documents under data/raw/; run `make data` first.")

    backend.predict(texts[0])  # warm-up so one-time lazy costs stay out of the numbers

    latencies_ms = []
    for i in range(args.singles):
        text = texts[i % len(texts)]
        start = time.perf_counter()
        backend.predict(text)
        latencies_ms.append((time.perf_counter() - start) * 1000)

    batch = [texts[i % len(texts)] for i in range(args.batch_size)]
    start = time.perf_counter()
    for _ in range(args.batches):
        backend.predict_many(batch)
    batched_elapsed = time.perf_counter() - start
    batched_docs_per_sec = (args.batches * args.batch_size) / batched_elapsed

    median_ms = statistics.median(latencies_ms)
    p95_ms = statistics.quantiles(latencies_ms, n=20)[18]
    single_docs_per_sec = 1000 / median_ms

    million_min = 1_000_000 / batched_docs_per_sec / 60
    timed = f"{args.singles} single + {args.batches}x{args.batch_size} batched"

    print(f"Model:                        {backend.version}")
    print(f"Documents timed:              {timed}")
    print(f"Single-doc latency, median:   {median_ms:.2f} ms")
    print(f"Single-doc latency, p95:      {p95_ms:.2f} ms")
    print(f"Throughput, one at a time:    {single_docs_per_sec:,.0f} docs/sec/core")
    print(f"Throughput, batched:          {batched_docs_per_sec:,.0f} docs/sec/core")
    print(f"One million documents:        ~{million_min:.1f} min single-core, batched")


if __name__ == "__main__":
    main()
