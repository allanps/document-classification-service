"""Train the default backend and persist artifacts/model.joblib (`make train`)."""

from __future__ import annotations

import argparse

from classifier.config import DEFAULT_MODEL_PATH
from classifier.pipeline import TrainConfig, train


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the document classifier.")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--backend", choices=("tfidf", "embedding"), default="tfidf")
    parser.add_argument("--C", type=float, default=TrainConfig.C, dest="c")
    parser.add_argument("--test-size", type=float, default=TrainConfig.test_size)
    parser.add_argument(
        "--use-char-ngrams",
        action="store_true",
        help="add character n-gram features (higher accuracy, ~3x cost)",
    )
    args = parser.parse_args()

    if args.backend == "embedding":
        from classifier.backends.embedding import train_embedding_model

        artifact = train_embedding_model(args.model_path, test_size=args.test_size)
        meta = artifact["metadata"]
        print(f"Model:               {artifact['model_version']}")
        print(f"Saved to:            {args.model_path}")
        print(f"Train docs:          {meta['n_train']}")
        print(f"Validation macro F1: {meta['macro_f1']:.4f}")
        print(f"Validation accuracy: {meta['accuracy']:.4f}")
        print(f"OOD proba threshold:  {artifact['ood']['proba_threshold']:.4f}")
        print(f"OOD margin threshold: {artifact['ood']['margin_threshold']:.4f}")
        print("Note: set CLASSIFIER_MODEL_BACKEND=embedding to serve this model.")
        return

    config = TrainConfig(C=args.c, test_size=args.test_size, use_char_ngrams=args.use_char_ngrams)
    result = train(config=config, model_path=args.model_path)

    print(f"Model:               {result.model_version}")
    print(f"Saved to:            {result.model_path}")
    print(f"Train / val docs:    {result.n_train} / {result.n_val}")
    print(f"Features:            {result.n_features}")
    print(f"Validation macro F1: {result.macro_f1:.4f}")
    print(f"Validation accuracy: {result.accuracy:.4f}")
    print(f"OOD proba threshold:  {result.ood_config.proba_threshold:.4f}")
    print(f"OOD margin threshold: {result.ood_config.margin_threshold:.4f}")


if __name__ == "__main__":
    main()
