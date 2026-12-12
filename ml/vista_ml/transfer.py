"""CPU transfer learning on cached frozen features; internal validation only."""

import argparse
import copy
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import save_file
from torch.utils.data import DataLoader, TensorDataset

from vista_ml.data import checksum, load_manifest, safe_path
from vista_ml.evaluate import metrics
from vista_ml.models import build_model, seed_everything
from vista_ml.preprocessing import prepare_for_model


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    # Windows indexers/antivirus can briefly hold an existing history file open.
    for attempt in range(15):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 14:
                raise
            time.sleep(0.02 * (attempt + 1))


def load_rgb(path, count):
    capture = cv2.VideoCapture(str(path))
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            raise ValueError("Unreadable video")
        frames = []
        for position in np.linspace(0, total - 1, count).astype(int):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(position))
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Decode failed: {path}")
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return np.stack(frames)
    finally:
        capture.release()


def selected_threshold(labels, scores):
    candidates = [metrics(labels, scores, i / 100) for i in range(1, 100)]
    for m in candidates:
        m["balanced_accuracy"] = (m["recall"] + m["specificity"]) / 2
    return max(
        candidates,
        key=lambda m: (
            m["balanced_accuracy"],
            -m["false_positive_rate"],
            m["threshold"],
        ),
    )


def initialize(architecture, pretrained):
    seed_everything(42)
    model = build_model(architecture).eval()
    state = torch.load(pretrained, map_location="cpu", weights_only=True)
    if architecture == "cnn_lstm":
        model.features.load_state_dict(
            {
                k.removeprefix("features."): v
                for k, v in state.items()
                if k.startswith("features.")
            }
        )
        model.freeze_backbone(True)
    else:
        model.backbone.load_state_dict(
            {k: v for k, v in state.items() if not k.startswith("fc.")}
        )
        for parameter in model.backbone.parameters():
            parameter.requires_grad_(False)
    return model


def extract(model, rows, root, cache, entry, weight_hash, audit):
    cache.mkdir(parents=True, exist_ok=True)
    features, labels = [], []
    for index, row in enumerate(rows, 1):
        if row["split"] not in {"train", "validation"}:
            raise ValueError("Transfer investigation must never access test videos")
        path = safe_path(root, row["relative_path"])
        source_hash = checksum(path)
        if source_hash != audit[row["video_id"]]["sha256"]:
            raise ValueError("Video differs from decode audit")
        key = f"{source_hash}-{weight_hash[:16]}-{entry['preprocessing']}-{entry['frames']}.npy"
        cached = cache / key
        if cached.exists():
            feature = np.load(cached, allow_pickle=False)
        else:
            x = prepare_for_model(load_rgb(path, entry["frames"]), entry).unsqueeze(0)
            with torch.inference_mode():
                feature = model.extract_features(x).squeeze(0).numpy().copy()
            tmp = cached.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.save(stream, feature, allow_pickle=False)
            tmp.replace(cached)
        expected = (
            (entry["frames"], 576) if entry["architecture"] == "cnn_lstm" else (512,)
        )
        if (
            feature.shape != expected
            or feature.dtype != np.float32
            or not np.isfinite(feature).all()
        ):
            raise ValueError("Invalid cached feature")
        features.append(feature)
        labels.append(float(row["label"]))
        if index % 50 == 0 or index == len(rows):
            print(
                json.dumps(
                    dict(
                        phase="features",
                        architecture=entry["architecture"],
                        completed=index,
                        total=len(rows),
                    )
                ),
                flush=True,
            )
    return torch.from_numpy(np.stack(features)), torch.tensor(labels)


def fit(model, train, validation, lr, output):
    seed_everything(42)
    model = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    loader = DataLoader(TensorDataset(*train), batch_size=32, shuffle=True)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best, stale, best_state, history = float("inf"), 0, None, []
    for epoch in range(80):
        # Only the trainable temporal/classification head enters train mode.
        model.eval()
        model.head.train()
        if hasattr(model, "temporal"):
            model.temporal.train()
        total = 0.0
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model.forward_features(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
            total += loss.item() * len(y)
        model.eval()
        with torch.inference_mode():
            logits = torch.cat(
                [model.forward_features(x) for x in validation[0].split(64)]
            )
            val_loss = loss_fn(logits, validation[1]).item()
            measured = metrics(validation[1].tolist(), torch.sigmoid(logits).tolist())
        record = dict(
            epoch=epoch + 1,
            train_loss=total / len(train[1]),
            validation_loss=val_loss,
            validation_accuracy=measured["accuracy"],
            validation_f1=measured["f1"],
        )
        history.append(record)
        if val_loss < best:
            best, stale = val_loss, 0
            best_state = {
                k: v.detach().clone()
                for k, v in model.state_dict().items()
                if k.startswith(("head.", "temporal."))
            }
        else:
            stale += 1
        write(output / "history.json", history)
        print(
            json.dumps(
                dict(
                    phase="head-training",
                    architecture=type(model).__name__,
                    learning_rate=lr,
                    **record,
                )
            ),
            flush=True,
        )
        if stale >= 10:
            break
    model.load_state_dict(best_state, strict=False)
    return model, best, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("architecture", choices=["cnn_lstm", "r3d_18"])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    root = args.root.resolve()
    artifacts = root / "artifacts"
    output = artifacts / f"rwf-{args.architecture}-transfer-candidate"
    if (output / "metadata.json").exists():
        raise ValueError("Existing finished experiment; do not overwrite provenance")
    manifest = root / "data/rwf-manifest.csv"
    rows = [r for r in load_manifest(manifest) if r["split"] in {"train", "validation"}]
    audit = json.loads((root / "data/rwf-audit.json").read_text())
    if audit["errors"] or audit["manifest_sha256"] != checksum(manifest):
        raise ValueError("Successful matching decode audit is required")
    audited = {r["video_id"]: r for r in audit["videos"]}
    from torchvision.models import MobileNet_V3_Small_Weights
    from torchvision.models.video import R3D_18_Weights

    weights = (
        MobileNet_V3_Small_Weights.IMAGENET1K_V1
        if args.architecture == "cnn_lstm"
        else R3D_18_Weights.KINETICS400_V1
    )
    pretrained = artifacts / "pretrained" / weights.url.rsplit("/", 1)[1]
    digest = checksum(pretrained)
    if not digest.startswith(pretrained.stem.rsplit("-", 1)[1]):
        raise ValueError("Official pretrained hash-prefix mismatch")
    entry = dict(
        model_id=args.architecture,
        architecture=args.architecture,
        version="rwf-transfer-validation-v1",
        frames=8 if args.architecture == "cnn_lstm" else 16,
        size=224 if args.architecture == "cnn_lstm" else 112,
        preprocessing="mobilenet_imagenet1k_v1"
        if args.architecture == "cnn_lstm"
        else "r3d18_kinetics400_v1",
    )
    model = initialize(args.architecture, pretrained)
    started = time.perf_counter()
    features, labels = extract(
        model,
        rows,
        root / "data/datasets/rwf2000/RWF-2000",
        root / "data/cache/transfer-features",
        entry,
        digest,
        audited,
    )
    indices = {
        s: torch.tensor([i for i, r in enumerate(rows) if r["split"] == s])
        for s in ["train", "validation"]
    }
    train = (features[indices["train"]], labels[indices["train"]])
    validation = (features[indices["validation"]], labels[indices["validation"]])
    trials = []
    for lr in [0.001, 0.0003]:
        fitted, loss, history = fit(model, train, validation, lr, output / f"lr-{lr}")
        trials.append((loss, lr, fitted, history))
    loss, lr, selected, history = min(trials, key=lambda t: t[0])
    selected.eval()
    with torch.inference_mode():
        scores = torch.sigmoid(
            torch.cat([selected.forward_features(x) for x in validation[0].split(64)])
        ).tolist()
    measured = selected_threshold(validation[1].tolist(), scores)
    predictions = [
        dict(
            video_id=r["video_id"],
            label=int(r["label"]),
            score=score,
            split="validation",
        )
        for r, score in zip(
            [r for r in rows if r["split"] == "validation"], scores, strict=True
        )
    ]
    output.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.contiguous() for k, v in selected.state_dict().items()},
        str(output / "best.safetensors"),
    )
    write(output / "history.json", history)
    write(output / "validation.json", predictions)
    write(output / "data-audit.json", audit)
    # Confirm saved full video model reproduces cached-head output on a validation video.
    sample = next(r for r in rows if r["split"] == "validation")
    x = prepare_for_model(
        load_rgb(
            safe_path(root / "data/datasets/rwf2000/RWF-2000", sample["relative_path"]),
            entry["frames"],
        ),
        entry,
    ).unsqueeze(0)
    with torch.inference_mode():
        direct = torch.sigmoid(selected(x)).item()
    if abs(direct - scores[0]) > 1e-5:
        raise ValueError("Cached features and full video inference disagree")
    metadata = dict(
        **entry,
        device="cpu",
        seed=42,
        pretrained_source=weights.url,
        pretrained_sha256=digest,
        manifest_sha256=checksum(manifest),
        protocol_sha256=checksum(root / "docs/transfer-experiment-protocol.md"),
        artifact_sha256=checksum(output / "best.safetensors"),
        selection="Lowest internal validation BCE across two fixed learning rates; frozen pretrained backbone",
        selected_learning_rate=lr,
        epochs_completed=len(history),
        trials=[
            dict(learning_rate=t[1], best_validation_loss=t[0], epochs=len(t[3]))
            for t in trials
        ],
        validation_metrics=measured,
        test_evaluated=False,
        benchmark_metrics=None,
        total_wall_seconds=time.perf_counter() - started,
        full_vs_cached_agreement=True,
        limitations="Validation-only transfer candidate; no new blind test. Frozen pretrained backbone, no end-to-end fine-tuning. Pretraining-source overlap cannot be ruled out.",
    )
    baseline_name = "cnn_lstm" if args.architecture == "cnn_lstm" else "c3d"
    baseline = json.loads(
        (artifacts / "reports/rwf" / baseline_name / "validation.json").read_text()
    )
    baseline_threshold = json.loads(
        (artifacts / "reports/rwf" / baseline_name / "threshold.json").read_text()
    )["threshold"]
    baseline_metrics = metrics(
        [p["label"] for p in baseline],
        [p["score"] for p in baseline],
        baseline_threshold,
    )
    baseline_balanced = (
        baseline_metrics["recall"] + baseline_metrics["specificity"]
    ) / 2
    metadata["baseline_validation_balanced_accuracy"] = baseline_balanced
    write(output / "metadata.json", metadata)
    entry.update(
        artifact=(output / "best.safetensors").relative_to(artifacts).as_posix(),
        sha256=metadata["artifact_sha256"],
        training_manifest_sha256=checksum(manifest),
        threshold=measured["threshold"],
        sample_fps=8,
        hardware="CPU, 2 Torch threads",
        validation_candidate=True,
        metrics=None,
        validation_metrics=measured,
        dataset_version="rwf2000-deduplicated-source-groups-seed42-v1",
        limitations=metadata["limitations"],
    )
    write(output / "candidate-entry.json", entry)
    write(
        output / "acceptance.json",
        dict(
            eligible=measured["balanced_accuracy"] >= baseline_balanced + 0.02,
            baseline_balanced_accuracy=baseline_balanced,
            candidate_balanced_accuracy=measured["balanced_accuracy"],
        ),
    )
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
