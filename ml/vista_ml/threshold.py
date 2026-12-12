"""Select a threshold only from explicitly marked validation predictions."""

import argparse
import json
from pathlib import Path

from vista_ml.data import checksum
from vista_ml.evaluate import metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.predictions.read_text())
    if not rows or any(r.get("split") != "validation" for r in rows):
        raise ValueError("Threshold selection requires validation predictions only")
    labels, scores = [r["label"] for r in rows], [r["score"] for r in rows]
    candidates = [metrics(labels, scores, index / 100) for index in range(1, 100)]
    best = max(candidates, key=lambda m: (m["f1"], m["threshold"]))
    args.output.write_text(
        json.dumps(
            {
                "threshold": best["threshold"],
                "selection": "validation F1; highest threshold on ties",
                "validation_predictions_sha256": checksum(args.predictions),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
