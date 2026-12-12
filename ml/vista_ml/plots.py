"""Standalone figures derived from measured predictions and training history."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threshold", required=True, type=float)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--label", help="Explicit figure context, e.g. internal validation only")
    args = parser.parse_args()
    rows = json.loads(args.predictions.read_text())
    if not rows:
        raise ValueError("No predictions")
    labels, scores = [r["label"] for r in rows], [r["score"] for r in rows]
    args.output.mkdir(parents=True, exist_ok=True)
    ConfusionMatrixDisplay.from_predictions(
        labels, [int(s >= args.threshold) for s in scores], labels=[0, 1]
    )
    if args.label:
        plt.gcf().suptitle(args.label, fontsize=10)
        plt.tight_layout(rect=(0, 0, 1, .94))
    plt.savefig(args.output / "confusion.png", dpi=150)
    plt.close()
    if len(set(labels)) == 2:
        fpr, tpr, _ = roc_curve(labels, scores)
        precision, recall, _ = precision_recall_curve(labels, scores)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        if args.label:
            fig.suptitle(args.label, fontsize=10)
        axes[0].plot(fpr, tpr)
        axes[0].set(
            xlabel="False-positive rate", ylabel="True-positive rate", title="ROC"
        )
        axes[1].plot(recall, precision)
        axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall")
        fig.tight_layout(rect=(0, 0, 1, .92) if args.label else None)
        fig.savefig(args.output / "curves.png", dpi=150)
        plt.close(fig)
    failures = [r for r in rows if int(r["score"] >= args.threshold) != r["label"]]
    (args.output / "misclassifications.json").write_text(json.dumps(failures, indent=2))
    if args.history:
        history = json.loads(args.history.read_text())
        fig, axis = plt.subplots()
        if args.label:
            fig.suptitle(args.label, fontsize=10)
        for key in ["train_loss", "validation_loss"]:
            axis.plot(
                [r["epoch"] for r in history], [r[key] for r in history], label=key
            )
        axis.set(xlabel="Epoch", ylabel="BCE loss")
        axis.legend()
        fig.tight_layout(rect=(0, 0, 1, .94) if args.label else None)
        fig.savefig(args.output / "training.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
