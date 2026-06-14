from __future__ import annotations

import pytest

from classifier import ood
from classifier.config import OOD_LABEL


def test_max_probability():
    assert ood.max_probability([0.1, 0.7, 0.2]) == 0.7
    assert ood.max_probability([]) == 0.0


def test_margin():
    assert ood.margin([0.7, 0.2, 0.1]) == pytest.approx(0.5)
    assert ood.margin([0.5]) == 0.5


def test_normalized_entropy_bounds():
    assert ood.normalized_entropy([1.0, 0.0, 0.0]) == 0.0
    assert ood.normalized_entropy([1 / 4] * 4) == pytest.approx(1.0)


def test_in_domain_when_both_signals_strong():
    cfg = ood.OODConfig(proba_threshold=0.25, margin_threshold=0.10)
    assert ood.is_out_of_distribution(0.9, 0.5, cfg) is False
    label, is_ood = ood.apply("space", 0.9, 0.5, cfg)
    assert (label, is_ood) == ("space", False)


def test_ood_when_probability_weak():
    cfg = ood.OODConfig(proba_threshold=0.25, margin_threshold=0.10)
    assert ood.is_out_of_distribution(0.2, 0.5, cfg) is True
    label, is_ood = ood.apply("space", 0.2, 0.5, cfg)
    assert (label, is_ood) == (OOD_LABEL, True)


def test_ood_when_margin_weak():
    cfg = ood.OODConfig(proba_threshold=0.25, margin_threshold=0.10)
    # Confident-looking top class but a near-tie with the runner-up.
    assert ood.is_out_of_distribution(0.30, 0.05, cfg) is True
    label, is_ood = ood.apply("space", 0.30, 0.05, cfg)
    assert (label, is_ood) == (OOD_LABEL, True)


def test_calibrate_uses_percentiles():
    max_probas = [i / 100 for i in range(50, 100)]  # 0.50 .. 0.99
    margins = [i / 100 for i in range(10, 60)]  # 0.10 .. 0.59
    cfg = ood.calibrate(max_probas, margins, proba_percentile=1.0, margin_percentile=2.0)
    assert 0.50 <= cfg.proba_threshold <= 0.55
    assert 0.10 <= cfg.margin_threshold <= 0.15


def test_calibrate_empty_falls_back():
    cfg = ood.calibrate([], [])
    assert cfg.proba_threshold == 0.5
    assert cfg.margin_threshold == 0.0
