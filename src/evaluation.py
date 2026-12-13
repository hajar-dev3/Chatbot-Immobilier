"""Metriques : accuracy, precision, recall, F1 + matrice de confusion."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support


def evaluate(model, X, y, labels, cm_path=None):
    y_pred = np.argmax(model.predict(X, verbose=0), axis=1)
    p, r, f1, _ = precision_recall_fscore_support(y, y_pred, average="weighted", zero_division=0)
    res = {"accuracy": accuracy_score(y, y_pred), "precision": p, "recall": r, "f1": f1}
    print(classification_report(y, y_pred, target_names=labels, zero_division=0))
    if cm_path:
        cm = confusion_matrix(y, y_pred)
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=90)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
        ax.set_xlabel("Predit"); ax.set_ylabel("Reel"); plt.tight_layout()
        fig.savefig(cm_path, dpi=120); plt.close(fig)
    return res
