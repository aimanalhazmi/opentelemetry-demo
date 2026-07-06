"""Metrics, classification reports, and figures for model evaluation.

evaluate returns a full metric row per model. The save* helpers write the
figures that train.py logs to MLflow. Labels are 1=fraud, 0=legit.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)

classNames = ["legit", "fraud"]


def evaluate(name: str, yTrue, prob, threshold: float = 0.5) -> dict:
    pred = (prob >= threshold).astype(int)
    report = classification_report(yTrue, pred, output_dict=True, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(yTrue, pred, labels=[0, 1]).ravel()
    return {
        "model": name,
        "pr_auc": float(average_precision_score(yTrue, prob)),
        "roc_auc": float(roc_auc_score(yTrue, prob)),
        "precision": report["1"]["precision"],
        "recall": report["1"]["recall"],
        "f1": report["1"]["f1-score"],
        "accuracy": report["accuracy"],
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def classificationText(yTrue, prob, threshold: float = 0.5) -> str:
    pred = (prob >= threshold).astype(int)
    return classification_report(yTrue, pred, target_names=classNames,
                                 zero_division=0, digits=3)


def saveRoc(curves: dict, yTrue, path: Path) -> Path:
    plt.figure(figsize=(8, 6))
    for name, prob in curves.items():
        fpr, tpr, _ = roc_curve(yTrue, prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(yTrue, prob):.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC curves"); plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()
    return path


def savePr(curves: dict, yTrue, path: Path) -> Path:
    plt.figure(figsize=(8, 6))
    for name, prob in curves.items():
        precision, recall, _ = precision_recall_curve(yTrue, prob)
        plt.plot(recall, precision,
                 label=f"{name} (PR-AUC={average_precision_score(yTrue, prob):.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision-Recall curves"); plt.legend(loc="lower left")
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()
    return path


def saveConfusion(name: str, yTrue, prob, path: Path, threshold: float = 0.5) -> Path:
    pred = (prob >= threshold).astype(int)
    matrix = confusion_matrix(yTrue, pred, labels=[0, 1])
    plt.figure(figsize=(5, 4))
    plt.imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            colour = "white" if matrix[i, j] > matrix.max() / 2 else "black"
            plt.text(j, i, str(matrix[i, j]), ha="center", va="center", color=colour)
    plt.xticks([0, 1], classNames); plt.yticks([0, 1], classNames)
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title(f"Confusion matrix ({name})")
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()
    return path
