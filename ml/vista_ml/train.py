"""Validation-selected training with safe inference checkpoints."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from vista_ml.data import audit, checksum, load_manifest
from vista_ml.dataset import ManifestDataset
from vista_ml.models import build_model, seed_everything
from vista_ml.evaluate import metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("architecture", choices=["cnn_lstm", "c3d"])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--size", type=int, default=112)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--freeze-epochs", type=int, default=2)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--resume-weights", type=Path)
    parser.add_argument(
        "--resume",
        type=Path,
        help="Local training state; loaded with weights_only=True",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="Content-keyed sampled RGB cache; crop augmentation follows resizing",
    )
    parser.add_argument(
        "--audit-report",
        type=Path,
        help="Reuse full decode audit after verifying manifest and every file hash",
    )
    args = parser.parse_args()
    if (
        min(args.epochs, args.batch_size, args.patience, args.size) <= 0
        or args.frames < 4
    ):
        parser.error("Invalid training dimensions")
    seed_everything(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = load_manifest(args.manifest)
    if args.audit_report:
        from vista_ml.data import safe_path

        data_report = json.loads(args.audit_report.read_text(encoding="utf-8"))
        if (
            data_report.get("manifest_sha256") != checksum(args.manifest)
            or data_report["errors"]
        ):
            raise ValueError("Audit does not match manifest or contains errors")
        if len(data_report["videos"]) != len(rows):
            raise ValueError("Audit video count differs")
        for row, video in zip(rows, data_report["videos"], strict=True):
            if any(row[key] != video.get(key) for key in row):
                raise ValueError("Audit row differs from manifest")
            if checksum(safe_path(args.root, row["relative_path"])) != video["sha256"]:
                raise ValueError("Dataset changed since decode audit")
    else:
        data_report = audit(args.root, rows)
        data_report["manifest_sha256"] = checksum(args.manifest)
    (args.output / "data-audit.json").write_text(json.dumps(data_report, indent=2))
    if data_report["errors"]:
        raise ValueError("Dataset audit failed; inspect data-audit.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kwargs = {"pretrained": args.pretrained} if args.architecture == "cnn_lstm" else {}
    model = build_model(args.architecture, **kwargs).to(device)
    if args.resume_weights:
        model.load_state_dict(
            load_file(str(args.resume_weights), device=str(device)), strict=True
        )
    loaders = {
        split: DataLoader(
            ManifestDataset(
                args.manifest, args.root, split, args.frames, args.size, args.cache_dir
            ),
            batch_size=args.batch_size,
            shuffle=split == "train",
            num_workers=0,
        )
        for split in ["train", "validation"]
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best, stale, history = float("inf"), 0, []
    first_epoch = 0
    resume_config = {
        "frames": args.frames,
        "size": args.size,
        "batch_size": args.batch_size,
        "freeze_epochs": args.freeze_epochs,
        "seed": args.seed,
        "frame_cache": args.cache_dir is not None,
        "device": str(device),
    }
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        if state.get("training_config") != resume_config:
            raise ValueError(
                "Resume configuration differs or is absent; use --resume-weights for a new run"
            )
        if state["architecture"] != args.architecture or state[
            "manifest_sha256"
        ] != checksum(args.manifest):
            raise ValueError("Resume architecture or dataset differs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        first_epoch, best, stale, history = (
            state["epoch"],
            state["best"],
            state["stale"],
            state["history"],
        )
        torch.set_rng_state(state["torch_rng"].cpu())
        random.setstate(state["python_rng"])
        numpy_rng = state["numpy_rng"]
        np.random.set_state(
            (numpy_rng[0], np.array(numpy_rng[1], dtype=np.uint32), *numpy_rng[2:])
        )
        if device.type == "cuda" and state.get("cuda_rng"):
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        save_file(state["best_model"], str(args.output / "best.safetensors"))
    args.output.mkdir(parents=True, exist_ok=True)
    for epoch in range(first_epoch, args.epochs):
        if args.architecture == "cnn_lstm":
            model.freeze_backbone(epoch < args.freeze_epochs)
        record = {"epoch": epoch + 1}
        for split, loader in loaders.items():
            training = split == "train"
            model.train(training)
            if (
                training
                and args.architecture == "cnn_lstm"
                and epoch < args.freeze_epochs
            ):
                model.features.eval()
            total, correct, count = 0.0, 0, 0
            labels, scores = [], []
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                with (
                    torch.set_grad_enabled(training),
                    torch.autocast(
                        device_type=device.type, enabled=device.type == "cuda"
                    ),
                ):
                    logits = model(x)
                    loss = loss_fn(logits, y)
                if training:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                total += loss.item() * len(y)
                correct += ((logits.detach() >= 0) == y.bool()).sum().item()
                count += len(y)
                labels.extend(y.detach().cpu().tolist())
                scores.extend(torch.sigmoid(logits.detach()).cpu().tolist())
            record[f"{split}_loss"] = total / count
            record[f"{split}_accuracy"] = correct / count
            measured = metrics(labels, scores)
            for name in ["precision", "recall", "f1"]:
                record[f"{split}_{name}"] = measured[name]
        history.append(record)
        print(json.dumps(record), flush=True)
        scheduler.step(record["validation_loss"])
        if record["validation_loss"] < best:
            best, stale = record["validation_loss"], 0
            save_file(
                {
                    k: v.detach().cpu().contiguous()
                    for k, v in model.state_dict().items()
                },
                str(args.output / "best.safetensors"),
            )
        else:
            stale += 1
        (args.output / "history.json").write_text(json.dumps(history, indent=2))
        torch.save(
            {
                "architecture": args.architecture,
                "training_config": resume_config,
                "manifest_sha256": checksum(args.manifest),
                "epoch": epoch + 1,
                "best": best,
                "stale": stale,
                "history": history,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "python_rng": random.getstate(),
                "numpy_rng": (
                    np.random.get_state()[0],
                    np.random.get_state()[1].tolist(),
                    *np.random.get_state()[2:],
                ),
                "cuda_rng": torch.cuda.get_rng_state_all()
                if device.type == "cuda"
                else [],
                "best_model": {
                    key: value.clone()
                    for key, value in load_file(
                        str(args.output / "best.safetensors")
                    ).items()
                },
            },
            args.output / "last.pt",
        )
        if stale >= args.patience:
            break
    metadata = {
        "architecture": args.architecture,
        "frames": args.frames,
        "size": args.size,
        "seed": args.seed,
        "epochs_requested": args.epochs,
        "epochs_completed": len(history),
        "batch_size": args.batch_size,
        "freeze_epochs": args.freeze_epochs,
        "pretrained": args.pretrained,
        "frame_cache": args.cache_dir is not None,
        "augmentation_order": "resize then coherent crop/flip/brightness"
        if args.cache_dir
        else "coherent crop/flip/brightness then resize",
        "manifest_sha256": checksum(args.manifest),
        "selection": "minimum validation loss",
        "device": str(device),
        "artifact_sha256": checksum(args.output / "best.safetensors"),
        "resume_semantics": "--resume restores model, optimizer, scheduler, scaler, epoch and RNG states; same configuration and device required for reproducibility",
        "benchmark_metrics": None,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
