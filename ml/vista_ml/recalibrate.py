"""Investigate BatchNorm statistics using training data only; evaluate validation only."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from vista_ml.data import checksum
from vista_ml.dataset import ManifestDataset
from vista_ml.evaluate import metrics
from vista_ml.models import build_model, seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    seed_everything(42)
    torch.set_num_threads(2)
    model = build_model("cnn_lstm").eval()
    model.load_state_dict(load_file(str(args.checkpoint)))
    training = ManifestDataset(args.manifest, args.root, "train", frames=4, size=64)
    training.augment = False
    count = 0
    for layer in model.modules():
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
            layer.reset_running_stats()
            layer.momentum = None
            layer.train()
            count += 1
    with torch.inference_mode():
        for x, _ in DataLoader(training, batch_size=8, shuffle=False):
            model(x)
    model.eval()
    validation = ManifestDataset(
        args.manifest, args.root, "validation", frames=4, size=64
    )
    labels, scores = [], []
    with torch.inference_mode():
        for x, y in DataLoader(validation, batch_size=8, shuffle=False):
            labels.extend(y.tolist())
            scores.extend(torch.sigmoid(model(x)).tolist())
    candidates = [metrics(labels, scores, index / 100) for index in range(1, 100)]
    selected = max(candidates, key=lambda m: (m["f1"], m["threshold"]))
    args.output.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.contiguous() for k, v in model.state_dict().items()},
        str(args.output / "best.safetensors"),
    )
    report = {
        "architecture": "cnn_lstm",
        "frames": 4,
        "size": 64,
        "device": "cpu",
        "manifest_sha256": checksum(args.manifest),
        "artifact_sha256": checksum(args.output / "best.safetensors"),
        "parent_artifact_sha256": checksum(args.checkpoint),
        "selection": "Train-only BatchNorm recalibration; threshold selected on validation F1",
        "batchnorm_layers": count,
        "validation_metrics": selected,
        "test_evaluated": False,
        "benchmark_metrics": None,
        "limitations": "Validation-only candidate. Original held-out results unchanged. No test video was decoded by this investigation.",
    }
    (args.output / "metadata.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
