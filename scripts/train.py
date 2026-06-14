"""Train the default backend and persist artifacts/model.joblib (`make train`)."""

from __future__ import annotations

import argparse

from classifier.config import DEFAULT_MODEL_PATH
from classifier.pipeline import TrainConfig, train


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the document classifier.")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--C", type=float, default=TrainConfig.C, dest="c")
    parser.add_argument("--test-size", type=float, default=TrainConfig.test_size)
    args = parser.parse_args()

    config = TrainConfig(C=args.c, test_size=args.test_size)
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
