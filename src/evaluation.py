"""
evaluation.py - Shared scoring for every model in the project.

Predictions: 1 = positive, 0 = negative, -1 = invalid answer.
Invalid answers are counted as wrong (protocol rule).

Usage on any predictions CSV with columns review_id, label, prediction:
    python src/evaluation.py results/deepseek_final_nothink_cpu_n2000_predictions.csv
"""
import sys

import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)


def compute_metrics(labels, preds) -> dict:
    labels = list(labels)
    preds = list(preds)
    # replace invalid (-1) by the wrong class, so it always counts as a mistake
    scored = [p if p in (0, 1) else 1 - y for y, p in zip(labels, preds)]
    return {
        "n": len(labels),
        "accuracy": accuracy_score(labels, scored),
        "precision": precision_score(labels, scored, pos_label=1, zero_division=0),
        "recall": recall_score(labels, scored, pos_label=1, zero_division=0),
        "f1": f1_score(labels, scored, pos_label=1, zero_division=0),
        "invalid_rate": sum(p not in (0, 1) for p in preds) / len(preds),
        "confusion": confusion_matrix(labels, scored, labels=[0, 1]).tolist(),
    }


if __name__ == "__main__":
    df = pd.read_csv(sys.argv[1])
    m = compute_metrics(df["label"], df["prediction"])
    for k, v in m.items():
        print(f"{k:<13} {v:.4f}" if isinstance(v, float) else f"{k:<13} {v}")