# ADR-002: Model choice

## Status
Accepted.

## Context
Ten balanced classes, 100 documents each, clean English news-style prose, distinct topics.
The brief de-emphasizes raw performance and emphasizes thought process and cost at scale
(millions of documents).

## Decision
A scikit-learn pipeline: word n-gram (1 to 2) TF-IDF feeding a logistic regression with
balanced class weights, persisted as a single joblib file. Character n-grams are available
behind a flag but off by default (see below).

## Alternatives considered
- **Fine-tuned transformer (BERT family).** Higher ceiling on ambiguous text, but for ten
  clean, distinct topics the linear model already reaches macro F1 around 0.98 on held-out
  data. A transformer adds GPU dependency, larger artifacts, slower inference, and far
  higher cost per million documents, with no measurable gain on this corpus.
- **Per-document LLM classification (zero or few shot).** Flexible and label-free, but cost
  and latency are prohibitive at the stated scale and it is the wrong tool for a fixed,
  known label set. See ADR-006.
- **Word embeddings averaged into a vector.** Reasonable, but loses the discriminative rare
  terms that TF-IDF weights highly, which matter for topic separation.

## Why word-only by default, with character n-grams optional
Word n-grams capture topical vocabulary, which is what separates these classes. Character
n-grams add robustness to short documents, rare spellings, and morphology. Measured on the
held-out split, adding character n-grams raised macro F1 from about 0.98 to about 0.99 but
tripled inference latency (about 0.9 ms to about 3 ms per document) and artifact size (about
4.7 MB to about 13 MB), with no improvement in OOD separation. Since the brief de-emphasizes
the last point of accuracy and emphasizes cost at scale, the default is word-only and the
character features are a deliberate, documented flag (`--use-char-ngrams`).

## Hyperparameters
The non-default values are deliberate. `min_df=2` drops terms that appear in only one
document; with 100 documents per class such terms are noise to a linear model and only
inflate the vocabulary and the artifact. `C=10` (weaker regularization than sklearn's
default of 1) suits sparse TF-IDF features, where the rare discriminative terms that
separate topics are exactly what heavier regularization shrinks away first; held-out F1
confirmed it does not overfit here. `class_weight="balanced"` is cheap insurance: the
corpus is balanced today, but the setting keeps retrains honest if future data is not.
A formal grid search was skipped on purpose; at macro F1 0.98 on clean, well-separated
topics, tuning past the defaults buys noise, not signal.

## Consequences
- Inference is sub-millisecond on CPU; training is seconds; the artifact is about 4.7 MB.
- `predict_proba` gives the probability vector the OOD rule needs (ADR-003).
- An embedding backend is provided behind a feature flag for cases where semantic similarity
  would help, without making it the default.
