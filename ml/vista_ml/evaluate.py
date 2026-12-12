"""Evaluate genuine labeled predictions; never invent experimental results."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


def metrics(labels, scores, threshold=0.5, latencies=None):
    y, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if len(y) == 0 or y.shape != scores.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid labels or prediction shape")
    if (
        not np.isfinite(scores).all()
        or ((scores < 0) | (scores > 1)).any()
        or not 0 <= threshold <= 1
    ):
        raise ValueError("Invalid scores or threshold")
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predicted, average="binary", zero_division=0
    )

    def ratio(a, b):
        return float(a / b) if b else None

    report = {
        "threshold": threshold,
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "specificity": ratio(tn, tn + fp),
        "false_positive_rate": ratio(fp, tn + fp),
        "false_negative_rate": ratio(fn, tp + fn),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "roc_auc": float(roc_auc_score(y, scores)) if len(set(y)) == 2 else None,
        "pr_auc": float(average_precision_score(y, scores))
        if len(set(y)) == 2
        else None,
    }
    if latencies is not None:
        latency = np.asarray(latencies, dtype=float)
        if (
            latency.shape != y.shape
            or not np.isfinite(latency).all()
            or (latency < 0).any()
        ):
            raise ValueError("Invalid latency measurements")
        report["latency_ms"] = {
            "mean": float(latency.mean()),
            "median": float(np.median(latency)),
            "p95": float(np.percentile(latency, 95)),
        }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "predictions", type=Path, help="JSON list: label, score, latency_ms, video_id"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--threshold", type=float, required=True, help="Chosen on validation data only"
    )
    args = parser.parse_args()
    rows = json.loads(args.predictions.read_text())
    report = metrics(
        [r["label"] for r in rows],
        [r["score"] for r in rows],
        args.threshold,
        [r["latency_ms"] for r in rows],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
