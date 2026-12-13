"""Metrics and plot data from actual binary scores. Approved is always positive."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def metrics(y, scores, threshold=0.5):
    predicted = scores >= threshold
    return dict(
        accuracy=accuracy_score(y, predicted),
        precision=precision_score(y, predicted, zero_division=0),
        recall=recall_score(y, predicted, zero_division=0),
        f1=f1_score(y, predicted, zero_division=0),
        roc_auc=roc_auc_score(y, scores),
        ap=average_precision_score(y, scores),
        brier=brier_score_loss(y, scores),
        matrix=confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
    )


def curves(y, scores):
    fpr, tpr, _ = roc_curve(y, scores)
    precision, recall, _ = precision_recall_curve(y, scores)
    return (fpr, tpr), (recall, precision)


def reliability(y, scores):
    """Equal-width bins with counts. Keep 1.0 in the last bin."""
    y, scores = np.asarray(y), np.asarray(scores)
    bins = np.minimum((scores * 10).astype(int), 9)
    return [
        (
            float(scores[bins == i].mean()),
            float(y[bins == i].mean()),
            int((bins == i).sum()),
        )
        for i in np.unique(bins)
    ]
