"""Evaluate the trained model and analyse the OOD rule (`make eval`).

Reproduces the exact training split from the artifact metadata, so reported numbers are
measured on documents the model never saw. Writes:
  eval/eval_report.md, eval/per_class_metrics.csv, eval/threshold_sweep.csv,
  eval/confusion_matrix.png (when matplotlib is available).
"""

from __future__ import annotations

import csv

import joblib
import numpy as np

from classifier.config import CLASS_LABELS, DEFAULT_MODEL_PATH, EVAL_DIR
from classifier.data import load_ood_documents, load_training_corpus, stratified_split


def _signals(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ordered = np.sort(probs, axis=1)
    max_proba = ordered[:, -1]
    margin = ordered[:, -1] - ordered[:, -2]
    entropy = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1) / np.log(probs.shape[1])
    return max_proba, margin, entropy


def _reproduce_val(artifact):
    cfg = artifact["metadata"]["config"]
    dataset = load_training_corpus()
    _, x_val, _, y_val = stratified_split(dataset, test_size=cfg["test_size"], seed=cfg["seed"])
    return x_val, y_val


def main() -> None:
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        f1_score,
        roc_auc_score,
    )

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    if not DEFAULT_MODEL_PATH.exists():
        raise SystemExit(f"No model at {DEFAULT_MODEL_PATH}; run `make train` first.")
    artifact = joblib.load(DEFAULT_MODEL_PATH)
    pipeline = artifact["pipeline"]
    labels = list(artifact["labels"])
    t_proba = float(artifact["ood"]["proba_threshold"])
    t_margin = float(artifact["ood"]["margin_threshold"])

    x_val, y_val = _reproduce_val(artifact)
    val_probs = pipeline.predict_proba(x_val)
    val_pred = [labels[i] for i in val_probs.argmax(axis=1)]
    v_max, v_margin, v_entropy = _signals(val_probs)

    macro_f1 = f1_score(y_val, val_pred, average="macro")
    accuracy = accuracy_score(y_val, val_pred)
    report_dict = classification_report(
        y_val, val_pred, labels=list(CLASS_LABELS), output_dict=True, zero_division=0
    )

    ood_docs = load_ood_documents()
    o_max = o_margin = o_entropy = np.array([])
    aucs: dict[str, float] = {}
    combined_ood_recall = 0.0
    val_false_ood = float(np.mean((v_max < t_proba) | (v_margin < t_margin)))
    if ood_docs:
        ood_probs = pipeline.predict_proba([d.text for d in ood_docs])
        o_max, o_margin, o_entropy = _signals(ood_probs)
        y_true = np.r_[np.zeros(len(v_max)), np.ones(len(o_max))]
        aucs = {
            "1 - max_proba": float(roc_auc_score(y_true, np.r_[1 - v_max, 1 - o_max])),
            "1 - margin": float(roc_auc_score(y_true, np.r_[1 - v_margin, 1 - o_margin])),
            "entropy": float(roc_auc_score(y_true, np.r_[v_entropy, o_entropy])),
        }
        combined_ood_recall = float(np.mean((o_max < t_proba) | (o_margin < t_margin)))

    sweep = _proba_sweep(v_max, o_max)
    _write_csvs(report_dict, sweep)
    _confusion_plot(y_val, val_pred, labels)
    _write_report(
        artifact,
        macro_f1,
        accuracy,
        report_dict,
        t_proba,
        t_margin,
        ood_docs,
        o_max,
        o_margin,
        val_false_ood,
        combined_ood_recall,
        aucs,
        sweep,
    )

    print(
        f"macro F1: {macro_f1:.4f}  accuracy: {accuracy:.4f}  "
        f"OOD rule: proba<{t_proba:.3f} or margin<{t_margin:.3f}  "
        f"val false-OOD: {val_false_ood:.3f}  OOD recall: "
        f"{combined_ood_recall:.3f} ({int(combined_ood_recall * len(ood_docs))}/{len(ood_docs)})"
    )


def _proba_sweep(v_max, o_max):
    rows = []
    for t in np.linspace(0.05, 0.95, 19):
        rows.append(
            {
                "proba_threshold": round(float(t), 2),
                "in_domain_retention": round(float(np.mean(v_max >= t)), 4),
                "ood_recall": round(float(np.mean(o_max < t)) if len(o_max) else 0.0, 4),
            }
        )
    return rows


def _write_csvs(report_dict, sweep) -> None:
    with (EVAL_DIR / "per_class_metrics.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "precision", "recall", "f1", "support"])
        for label in CLASS_LABELS:
            m = report_dict[label]
            w.writerow(
                [
                    label,
                    round(m["precision"], 4),
                    round(m["recall"], 4),
                    round(m["f1-score"], 4),
                    int(m["support"]),
                ]
            )
    with (EVAL_DIR / "threshold_sweep.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["proba_threshold", "in_domain_retention", "ood_recall"])
        w.writeheader()
        w.writerows(sweep)


def _confusion_plot(y_val, val_pred, labels) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(
        y_val, val_pred, labels=list(CLASS_LABELS), ax=ax, xticks_rotation=45, colorbar=False
    )
    ax.set_title("Validation confusion matrix")
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "confusion_matrix.png", dpi=120)
    plt.close(fig)


def _write_report(
    artifact,
    macro_f1,
    accuracy,
    report_dict,
    t_proba,
    t_margin,
    ood_docs,
    o_max,
    o_margin,
    val_false_ood,
    ood_recall,
    aucs,
    sweep,
) -> None:
    meta = artifact["metadata"]
    lines: list[str] = []
    lines.append("# Evaluation report\n")
    lines.append(
        "Generated by `scripts/evaluate.py` (`make eval`). Metrics are measured on a "
        "held-out, stratified 20% validation split that the model never saw.\n"
    )
    lines.append(f"- Model: `{artifact['model_version']}`")
    lines.append(f"- Train / validation documents: {meta['n_train']} / {meta['n_val']}")
    lines.append(f"- Features: {meta['n_features']}")
    lines.append(
        f"- Duplicates removed before split: {meta['duplicates_removed']} "
        f"intra-class, {meta['cross_label_conflicts']} cross-class conflicts\n"
    )

    lines.append("## In-distribution performance (10 classes)\n")
    lines.append(f"- Macro F1: **{macro_f1:.4f}**")
    lines.append(f"- Accuracy: **{accuracy:.4f}**\n")
    lines.append("| label | precision | recall | f1 | support |")
    lines.append("|---|---:|---:|---:|---:|")
    for label in CLASS_LABELS:
        m = report_dict[label]
        lines.append(
            f"| {label} | {m['precision']:.3f} | {m['recall']:.3f} | "
            f"{m['f1-score']:.3f} | {int(m['support'])} |"
        )
    lines.append("")

    lines.append("## Out-of-distribution rejection\n")
    lines.append(
        "A document is labelled `other` when the top-class probability is below the "
        "proba threshold **or** the margin to the runner-up is below the margin "
        "threshold. On the six OOD documents below, the max-probability signal alone "
        "catches all of them (all score below 0.20). The margin is a second signal kept "
        "as a robustness hedge against OOD that the six samples do not represent: text "
        "that lands moderately confident on one class while splitting its mass.\n"
    )
    lines.append(
        f"- Operating point: proba < **{t_proba:.3f}** or margin < **{t_margin:.3f}** "
        "(calibrated at the 1st and 2nd percentiles of in-domain validation signals)"
    )
    lines.append(
        f"- In-domain documents wrongly flagged as `other`: **{val_false_ood:.1%}** "
        "(in-sample: the thresholds are calibrated on this same validation split, so this is a "
        "lower bound on the true false-OOD rate, not an out-of-sample estimate like the F1 above)"
    )
    if len(o_max):
        lines.append(
            f"- `other` documents correctly rejected: "
            f"**{int(ood_recall * len(ood_docs))}/{len(ood_docs)}**\n"
        )
        lines.append("Single-signal separability (ROC-AUC, in-domain vs the OOD probes):\n")
        lines.append("| signal | ROC-AUC |")
        lines.append("|---|---:|")
        for name, auc in aucs.items():
            lines.append(f"| {name} | {auc:.3f} |")
        lines.append("")
        lines.append("Per-document OOD probe signals (max_proba / margin):\n")
        for d, mp, mg in zip(ood_docs, o_max, o_margin, strict=True):
            lines.append(f"  - {d.source}: {mp:.3f} / {mg:.3f}")
        lines.append("")
        lines.append(
            "> Caveat: the dataset ships only 6 `other` documents. These figures are a "
            "sanity check, not a robustly estimated metric. The thresholds are calibrated "
            "on the in-domain distribution, not fitted to these 6 points.\n"
        )

    lines.append("## Max-probability threshold sweep\n")
    lines.append(
        "How a single max-probability cut trades in-domain retention against OOD recall. On "
        "this data a cut near 0.20 already catches all six OOD probes at about 99% retention, "
        "so the single signal is strong here; the margin is the robustness hedge described "
        "above, not a fix for a failing proba cut.\n"
    )
    lines.append("| proba threshold | in-domain retention | OOD recall |")
    lines.append("|---:|---:|---:|")
    for r in sweep:
        lines.append(
            f"| {r['proba_threshold']:.2f} | {r['in_domain_retention']:.3f} | "
            f"{r['ood_recall']:.3f} |"
        )
    lines.append("")
    lines.append(
        "Confusion matrix: `eval/confusion_matrix.png`. Raw tables: "
        "`eval/per_class_metrics.csv`, `eval/threshold_sweep.csv`.\n"
    )
    (EVAL_DIR / "eval_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
