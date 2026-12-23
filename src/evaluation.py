"""Métriques, rapport et matrice de confusion."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, precision_recall_fscore_support)


def evaluate(model, X, y, labels, out_dir):
    out = Path(out_dir)
    pred = model.predict(X, verbose=0).argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    metrics = {"accuracy": float(accuracy_score(y, pred)), "precision": float(p),
               "recall": float(r), "f1": float(f)}
    ids = list(range(len(labels)))
    report = classification_report(y, pred, labels=ids, target_names=labels, zero_division=0)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "classification_report.txt").write_text(report, encoding="utf-8")
    _, ax = plt.subplots(figsize=(10, 9))
    ConfusionMatrixDisplay.from_predictions(y, pred, labels=ids, display_labels=labels,
                                            xticks_rotation=90, ax=ax, cmap="Blues")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=120)
    plt.close()
    return metrics, report
