"""Out-of-distribution detection.

The model is trained on ten classes only. A document belonging to none of them must be
labelled "other". With no negative class to learn from, the decision rests on the shape
of the probability vector.

A single max-probability threshold turns out to be a weak signal for this corpus: an
off-topic narrative and a short in-domain fragment both yield a diffuse, low-confidence
distribution, so the two overlap. The margin between the top two classes separates them
far better, because a genuine in-domain document has a decisive winner while off-topic
text splits probability across several classes with no clear leader.

The runtime rule therefore rejects a document when either signal is weak:

    out-of-distribution  <=>  max_proba < proba_threshold  OR  margin < margin_threshold

Both thresholds are calibrated from low percentiles of the in-distribution validation
distribution, not fitted to the handful of OOD samples. See decisions/ADR-003.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .config import OOD_LABEL


@dataclass(frozen=True, slots=True)
class OODConfig:
    proba_threshold: float
    margin_threshold: float


def max_probability(probs: Sequence[float]) -> float:
    return max(probs) if len(probs) else 0.0


def margin(probs: Sequence[float]) -> float:
    """Gap between the top two probabilities. A wide gap signals a confident decision."""
    if len(probs) < 2:
        return float(probs[0]) if probs else 0.0
    top_two = sorted(probs, reverse=True)[:2]
    return top_two[0] - top_two[1]


def normalized_entropy(probs: Sequence[float]) -> float:
    """Shannon entropy scaled to [0, 1]. High entropy means a spread-out, unsure prediction."""
    n = len(probs)
    if n <= 1:
        return 0.0
    entropy = -sum(p * math.log(p) for p in probs if p > 0.0)
    return entropy / math.log(n)


def is_out_of_distribution(max_proba: float, top_margin: float, config: OODConfig) -> bool:
    return max_proba < config.proba_threshold or top_margin < config.margin_threshold


def apply(
    in_domain_label: str, max_proba: float, top_margin: float, config: OODConfig
) -> tuple[str, bool]:
    """Return (final_label, is_ood). Replaces the label with "other" when weak."""
    if is_out_of_distribution(max_proba, top_margin, config):
        return OOD_LABEL, True
    return in_domain_label, False


def _percentile(values: Sequence[float], pct: float) -> float:
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, round(pct / 100.0 * (len(ordered) - 1))))
    return float(ordered[rank])


def calibrate(
    max_probas: Sequence[float],
    margins: Sequence[float],
    proba_percentile: float = 1.0,
    margin_percentile: float = 2.0,
) -> OODConfig:
    """Set each threshold at a low percentile of the in-distribution validation signals.

    A small, bounded fraction of genuine documents is allowed to fall below the line.
    This deliberately does not fit the thresholds to the OOD samples, which are far too
    few to calibrate against. OOD recall at the resulting operating point is reported,
    not optimized.
    """
    if not max_probas or not margins:
        return OODConfig(proba_threshold=0.5, margin_threshold=0.0)
    return OODConfig(
        proba_threshold=_percentile(max_probas, proba_percentile),
        margin_threshold=_percentile(margins, margin_percentile),
    )
