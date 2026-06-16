"""Render the OOD figures used in the README (`make plots`).

Reproduces the exact validation split from the artifact metadata and computes the same two
signals the OOD rule uses, so the figures and the reported numbers come from one source.
Writes two files into eval/:
  eval/ood_decision_space.png   top-class probability vs margin, in-domain vs the OOD probes
  eval/ood_operating_curve.png  in-domain retention and OOD recall across the proba threshold
"""

from __future__ import annotations

import csv

import joblib
import numpy as np

from classifier.config import DEFAULT_MODEL_PATH, EVAL_DIR
from classifier.data import load_ood_documents, load_training_corpus, stratified_split

INK = "#1b2733"
BLUE = "#2563eb"
RED = "#dc2626"
TEAL = "#0d9488"
GREY = "#94a3b8"


def _max_and_margin(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ordered = np.sort(probs, axis=1)
    return ordered[:, -1], ordered[:, -1] - ordered[:, -2]


def main() -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        msg = "matplotlib is required for `make plots`; install the dev extras."
        raise SystemExit(msg) from None

    if not DEFAULT_MODEL_PATH.exists():
        raise SystemExit(f"No model at {DEFAULT_MODEL_PATH}; run `make train` first.")
    artifact = joblib.load(DEFAULT_MODEL_PATH)
    pipeline = artifact["pipeline"]
    t_proba = float(artifact["ood"]["proba_threshold"])
    t_margin = float(artifact["ood"]["margin_threshold"])

    cfg = artifact["metadata"]["config"]
    dataset = load_training_corpus()
    _, x_val, _, _ = stratified_split(dataset, test_size=cfg["test_size"], seed=cfg["seed"])
    v_max, v_margin = _max_and_margin(pipeline.predict_proba(x_val))

    ood_docs = load_ood_documents()
    o_max, o_margin = _max_and_margin(pipeline.predict_proba([d.text for d in ood_docs]))

    _decision_space(plt, v_max, v_margin, o_max, o_margin, t_proba, t_margin)
    _operating_curve(plt, t_proba)
    caught = int(np.sum((o_max < t_proba) | (o_margin < t_margin)))
    print(
        f"Wrote eval/ood_decision_space.png and eval/ood_operating_curve.png "
        f"(OOD caught {caught}/{len(o_max)})"
    )


def _decision_space(plt, v_max, v_margin, o_max, o_margin, t_proba, t_margin) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=150)
    ax.axvspan(0, t_proba, color=RED, alpha=0.05, zorder=0)
    ax.axhspan(0, t_margin, color=RED, alpha=0.05, zorder=0)
    ax.scatter(v_max, v_margin, s=22, c=BLUE, alpha=0.55, edgecolors="none",
               label=f"in-domain validation (n={len(v_max)})", zorder=3)
    ax.scatter(o_max, o_margin, s=130, c=RED, marker="X", edgecolors="white", linewidths=1.0,
               label=f"out-of-distribution probes (n={len(o_max)})", zorder=4)
    ax.axvline(t_proba, color=INK, ls="--", lw=1.3, zorder=2)
    ax.axhline(t_margin, color=INK, ls="--", lw=1.3, zorder=2)
    ax.text(t_proba + 0.01, 0.95, f"proba threshold = {t_proba:.3f}", rotation=90,
            va="top", ha="left", fontsize=8.5, color=INK)
    ax.text(0.97, t_margin + 0.012, f"margin threshold = {t_margin:.3f}",
            va="bottom", ha="right", fontsize=8.5, color=INK)
    ax.text(0.985, 0.985, "keep\n(in-domain)", va="top", ha="right", fontsize=9.5,
            color=TEAL, fontweight="bold")
    ax.text(0.03, 0.52, "reject as  other", va="center", ha="left", fontsize=10.5,
            color=RED, fontweight="bold")
    ax.set_xlabel("top-class probability  (max softmax)")
    ax.set_ylabel("margin  (top probability minus runner-up)")
    ax.set_title("OOD decision space: two signals separate the six probes from in-domain text",
                 fontsize=10.5, color=INK)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.legend(loc="center right", fontsize=8.5, framealpha=0.9)
    ax.grid(True, color=GREY, alpha=0.25, lw=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "ood_decision_space.png", bbox_inches="tight")
    plt.close(fig)


def _operating_curve(plt, t_proba: float) -> None:
    with open(EVAL_DIR / "threshold_sweep.csv") as fh:
        rows = list(csv.DictReader(fh))
    thresholds = [float(r["proba_threshold"]) for r in rows]
    retention = [float(r["in_domain_retention"]) for r in rows]
    recall = [float(r["ood_recall"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    ax.plot(thresholds, retention, "-o", color=BLUE, lw=1.8, ms=4,
            label="in-domain retention (kept, not flagged)")
    ax.plot(thresholds, recall, "-s", color=RED, lw=1.8, ms=4, label="OOD recall (probes caught)")
    ax.axvline(t_proba, color=TEAL, ls="--", lw=1.4)
    ax.text(t_proba + 0.008, 0.45, f"operating point\nproba < {t_proba:.3f}", color=TEAL,
            fontsize=8.5, va="center")
    ax.set_xlabel("max-probability threshold")
    ax.set_ylabel("rate")
    ax.set_title("OOD operating curve: the single proba signal already separates cleanly",
                 fontsize=10.5, color=INK)
    ax.set_ylim(-0.03, 1.05)
    ax.legend(loc="center right", fontsize=8.5, framealpha=0.9)
    ax.grid(True, color=GREY, alpha=0.25, lw=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "ood_operating_curve.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
