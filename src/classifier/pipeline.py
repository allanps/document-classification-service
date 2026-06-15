"""Model construction, training, and persistence for the TF-IDF backend.

The default estimator is word n-gram TF-IDF features feeding a linear classifier; a union
with character n-grams is available behind a flag. Word n-grams capture topical vocabulary;
character n-grams add robustness to short documents, rare spellings, and morphology, at a
latency and artifact-size cost (see ADR-002). A linear model over sparse TF-IDF is fast to
train, sub-millisecond at inference, and trivial to ship as a single file, which is what
the scaling requirement in the brief calls for.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib

from . import __version__, ood
from .config import DEFAULT_MODEL_PATH, RANDOM_SEED
from .data import Dataset, load_training_corpus, stratified_split


@dataclass(frozen=True)
class TrainConfig:
    word_ngram_max: int = 2
    # Character n-grams add about one F1 point but triple inference latency and artifact
    # size for no OOD benefit on this corpus, so they are off by default. See ADR-002 and
    # docs/scaling-analysis.md. Enable with --use-char-ngrams when accuracy outweighs cost.
    use_char_ngrams: bool = False
    char_ngram_min: int = 3
    char_ngram_max: int = 5
    min_df: int = 2
    C: float = 10.0
    max_iter: int = 2000
    test_size: float = 0.2
    ood_proba_percentile: float = 1.0
    ood_margin_percentile: float = 2.0
    seed: int = RANDOM_SEED


@dataclass(frozen=True)
class TrainResult:
    model_path: Path
    model_version: str
    ood_config: ood.OODConfig
    n_train: int
    n_val: int
    macro_f1: float
    accuracy: float
    n_features: int
    config: TrainConfig


def build_pipeline(config: TrainConfig):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline

    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, config.word_ngram_max),
        min_df=config.min_df,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
    )
    if config.use_char_ngrams:
        char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(config.char_ngram_min, config.char_ngram_max),
            min_df=config.min_df,
            sublinear_tf=True,
            lowercase=True,
        )
        features = FeatureUnion([("word", word_vec), ("char", char_vec)])
    else:
        features = word_vec
    classifier = LogisticRegression(
        C=config.C,
        max_iter=config.max_iter,
        class_weight="balanced",
        random_state=config.seed,
    )
    return Pipeline([("features", features), ("clf", classifier)])


def train(
    config: TrainConfig | None = None,
    dataset: Dataset | None = None,
    model_path: Path | None = None,
) -> TrainResult:
    """Fit on the training split, calibrate the OOD threshold on the held-out split,
    and persist the artifact. Evaluation reproduces the same split for honest metrics."""
    from sklearn.metrics import accuracy_score, f1_score

    config = config or TrainConfig()
    dataset = dataset or load_training_corpus()
    model_path = Path(model_path or DEFAULT_MODEL_PATH)

    x_train, x_val, y_train, y_val = stratified_split(
        dataset, test_size=config.test_size, seed=config.seed
    )

    pipeline = build_pipeline(config)
    pipeline.fit(x_train, y_train)

    labels = list(pipeline.named_steps["clf"].classes_)
    val_probs = pipeline.predict_proba(x_val)
    val_pred = [labels[i] for i in val_probs.argmax(axis=1)]
    macro_f1 = float(f1_score(y_val, val_pred, average="macro"))
    accuracy = float(accuracy_score(y_val, val_pred))

    # Calibrate the OOD thresholds against the signals of correctly classified validation
    # documents, the population whose predictions we want to keep above the line.
    correct_max, correct_margin = [], []
    for i, (pred, gold) in enumerate(zip(val_pred, y_val, strict=True)):
        if pred == gold:
            row = sorted(val_probs[i], reverse=True)
            correct_max.append(float(row[0]))
            correct_margin.append(float(row[0] - row[1]))
    ood_config = ood.calibrate(
        correct_max,
        correct_margin,
        proba_percentile=config.ood_proba_percentile,
        margin_percentile=config.ood_margin_percentile,
    )

    n_features = len(pipeline.named_steps["features"].get_feature_names_out())
    model_version = f"tfidf-logreg-{n_features}feat-{len(x_train)}docs"

    artifact: dict[str, Any] = {
        "pipeline": pipeline,
        "labels": labels,
        "ood": {
            "proba_threshold": ood_config.proba_threshold,
            "margin_threshold": ood_config.margin_threshold,
        },
        "model_version": model_version,
        "metadata": {
            "library_version": __version__,
            "config": asdict(config),
            "n_train": len(x_train),
            "n_val": len(x_val),
            "n_features": n_features,
            "macro_f1": macro_f1,
            "accuracy": accuracy,
            "duplicates_removed": dataset.duplicates_removed,
            "cross_label_conflicts": dataset.cross_label_conflicts,
        },
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)

    return TrainResult(
        model_path=model_path,
        model_version=model_version,
        ood_config=ood_config,
        n_train=len(x_train),
        n_val=len(x_val),
        macro_f1=macro_f1,
        accuracy=accuracy,
        n_features=n_features,
        config=config,
    )
