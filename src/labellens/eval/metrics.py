"""Metrics shared by every evaluation.

Class lists are fixed, so a class a model never predicts still counts (as F1 = 0)
in macro-F1 instead of silently dropping out of the average.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

NOVA_CLASSES = [1, 2, 3, 4]
NUTRISCORE_CLASSES = ["a", "b", "c", "d", "e"]


def classification_metrics(y_true, y_pred, classes: list) -> dict:
    per_class = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(np.mean(per_class)),
        "per_class_f1": {str(c): float(f) for c, f in zip(classes, per_class)},
        "support": {str(c): int(np.sum(np.asarray(y_true) == c)) for c in classes},
        # rows = true class, columns = predicted class, both in `classes` order
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
    }


def ordinal_metrics(y_true, y_pred, classes: list) -> dict:
    """Extra metrics for Nutri-Score, where the classes are ordered (a < b < ... < e)
    and predicting 'b' for a true 'a' is a smaller error than predicting 'e'."""
    index = {c: i for i, c in enumerate(classes)}
    t = np.array([index[c] for c in y_true])
    p = np.array([index[c] for c in y_pred])
    return {
        # Quadratic-weighted kappa: agreement beyond chance, penalising errors by
        # the squared distance between grades. 0 = chance, 1 = perfect.
        "quadratic_weighted_kappa": float(
            cohen_kappa_score(t, p, weights="quadratic", labels=list(range(len(classes))))
        ),
        "within_one_grade_accuracy": float(np.mean(np.abs(t - p) <= 1)),
        "mean_absolute_grade_error": float(np.mean(np.abs(t - p))),
    }


def expected_calibration_error(confidence, correct, n_bins: int = 10) -> float:
    """ECE: average gap between confidence and accuracy over equal-width
    confidence bins, weighted by bin size. 0 = perfectly calibrated."""
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > lo) & (confidence <= hi)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)
