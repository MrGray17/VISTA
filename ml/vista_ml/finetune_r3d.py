"""Fine-tune R3D layer4 with a cached frozen prefix on a laptop CPU."""

import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from sklearn.metrics import roc_curve
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from vista_ml.data import checksum, safe_path
from vista_ml.hard_negative import measure, paired_intervals, recall_threshold
from vista_ml.inference import TrainedDetector, read_registry
from vista_ml.models import seed_everything
from vista_ml.preprocessing import prepare_for_model
from vista_ml.regularize import cache_data
from vista_ml.scene_audit import sample_video_frames
from vista_ml.transfer import write

SEED = 42
ARMS = {"layer4_control": 1.0, "layer4_hard_negatives": 1.5}


def select_fit(rows, scores, fit_ids):
    eligible = [i for i, row in enumerate(rows) if row["video_id"] in fit_ids]
    negatives = [i for i in eligible if rows[i]["label"] == "0"]
    positives = [i for i in eligible if rows[i]["label"] == "1"]
    negatives.sort(key=lambda i: (-scores[i], rows[i]["video_id"]))
    hard = negatives[:48]
    rng = np.random.default_rng(SEED)
    selected = sorted(
        hard
        + rng.choice(negatives[48:], 112, replace=False).tolist()
        + rng.choice(positives, 160, replace=False).tolist()
    )
    return [rows[i] for i in selected], {rows[i]["video_id"] for i in hard}


def read_input(root, row, entry, source_hash):
    path = safe_path(root, row["relative_path"])
    if checksum(path) != source_hash:
        raise ValueError(f"Source changed: {row['video_id']}")
    frames, _ = sample_video_frames(path, entry["frames"])
    return prepare_for_model(frames, entry)


@torch.inference_mode()
def activations(rows, folder, root, entry, audit, prefix):
    folder.mkdir(parents=True, exist_ok=True)
    features = []
    for i, row in enumerate(rows, 1):
        digest = audit[row["video_id"]]["sha256"]
        path = folder / f"{digest}.npy"
        if path.exists():
            feature = np.load(path, allow_pickle=False)
        else:
            x = read_input(root, row, entry, digest)
            feature = prefix(x.unsqueeze(0).transpose(1, 2))[0].cpu().numpy()
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.save(stream, feature, allow_pickle=False)
            temporary.replace(path)
        if (
            feature.shape != (256, 4, 14, 14)
            or feature.dtype != np.float32
            or not np.isfinite(feature).all()
        ):
            raise ValueError(f"Invalid layer3 cache: {path}")
        features.append(feature)
        if i % 50 == 0 or i == len(rows):
            print(f"Layer3 features {i}/{len(rows)}", flush=True)
    return torch.from_numpy(np.stack(features))


def make_tail(model):
    return nn.Sequential(
        model.backbone.layer4,
        model.backbone.avgpool,
        nn.Flatten(),
        model.head,
        nn.Flatten(0),
    )


@torch.inference_mode()
def predict(tail, x):
    tail.eval()
    return torch.cat([tail(batch) for batch in x.split(8)])


def train_tail(template, x, y, cx, cy, weights, directory):
    seed_everything(SEED)
    tail = copy.deepcopy(template)
    for module in tail.modules():
        if isinstance(module, nn.BatchNorm3d):
            module.requires_grad_(False)
    trainable = [p for p in tail.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for p in tail[0].parameters() if p.requires_grad],
                "lr": 3e-5,
            },
            {"params": tail[3].parameters(), "lr": 1e-4},
        ],
        weight_decay=0.01,
    )
    best, state, history = float("inf"), None, []
    for epoch in range(1, 5):
        tail.train()
        for module in tail.modules():
            if isinstance(module, nn.BatchNorm3d):
                module.eval()
        total = 0.0
        for batch in torch.randperm(len(y)).split(8):
            losses = bce(tail(x[batch]), y[batch], reduction="none") * weights[batch]
            optimizer.zero_grad(set_to_none=True)
            (losses.sum() / weights[batch].sum()).backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            total += losses.detach().sum().item()
        loss = bce(predict(tail, cx), cy).item()
        record = dict(
            epoch=epoch, train_loss=total / weights.sum().item(), validation_loss=loss
        )
        history.append(record)
        write(directory / "history.json", history)
        print(directory.name, record, flush=True)
        if loss < best:
            best, state = loss, copy.deepcopy(tail.state_dict())
    if state is None:
        raise ValueError("No finite calibration loss")
    tail.load_state_dict(state)
    return tail.eval()


def labels(rows):
    return torch.tensor([float(r["label"]) for r in rows])


def main():
    torch.set_num_threads(4)
    root = Path.cwd()
    artifacts = root / "artifacts"
    output = artifacts / "rwf-r3d-last-block-v1"
    output.mkdir()
    protocol = root / "docs/r3d-last-block-protocol.md"
    parent = next(
        e
        for e in read_registry(artifacts / "registry.json")
        if (e["model_id"], e["version"]) == ("r3d_18", "rwf-transfer-validation-v1")
    )
    previous = artifacts / "rwf-r3d-hard-negative-v3/frozen-selection.json"
    split = json.loads(previous.read_text())
    assert split["manifest_sha256"] == checksum(root / "data/rwf-manifest.csv")
    assert split["parent_sha256"] == parent["sha256"]
    detector = TrainedDetector(parent, artifacts)
    detector.load()
    model = detector.model
    rows, (pooled, _), _, fingerprint = cache_data(root, parent)
    train = [r for r in rows if r["split"] == "train"]
    fit, hard = select_fit(
        train,
        predict(model.head, pooled).sigmoid().flatten().tolist(),
        set(split["fit_ids"]),
    )
    calibration = [r for r in train if r["video_id"] in set(split["calibration_ids"])]
    validation = [r for r in rows if r["split"] == "validation"]
    assert list(map(len, (fit, calibration, validation))) == [320, 215, 299]
    group_sets = [
        {r["source_group_id"] for r in partition}
        for partition in (fit, calibration, validation)
    ]
    assert sum(map(len, group_sets)) == len(set.union(*group_sets))
    prefix = nn.Sequential(
        model.backbone.stem,
        model.backbone.layer1,
        model.backbone.layer2,
        model.backbone.layer3,
    ).eval()
    data = root / "data/datasets/rwf2000/RWF-2000"
    audit = {
        r["video_id"]: r
        for r in json.loads((root / "data/rwf-audit.json").read_text())["videos"]
    }
    cache = root / "data/cache" / f"layer3-sequential-v1-{parent['sha256']}"
    x = activations(fit, cache, data, parent, audit, prefix)
    cx = activations(calibration, cache, data, parent, audit, prefix)
    y, cy = labels(fit), labels(calibration)
    original = make_tail(model)
    records, tails = {}, {}
    for arm, hard_weight in ARMS.items():
        weights = torch.tensor(
            [hard_weight if r["video_id"] in hard else 1.0 for r in fit]
        )
        tail = train_tail(original, x, y, cx, cy, weights, output / arm)
        path = output / arm / "tail.safetensors"
        save_file(tail.state_dict(), str(path))
        tails[arm] = tail
        records[arm] = dict(
            sha256=checksum(path),
            threshold=recall_threshold(cy, predict(tail, cx).sigmoid().numpy()),
        )
    write(
        output / "frozen-selection.json",
        dict(
            frozen_at_utc=datetime.now(timezone.utc).isoformat(),
            protocol_sha256=checksum(protocol),
            previous_split_sha256=checksum(previous),
            parent_sha256=parent["sha256"],
            pooled_feature_sha256=fingerprint,
            arms=records,
            fit_ids=[r["video_id"] for r in fit],
            hard_negative_ids=sorted(hard),
            calibration_ids=[r["video_id"] for r in calibration],
        ),
    )
    del x, cx
    vx = activations(validation, cache, data, parent, audit, prefix)
    vy = labels(validation).numpy()
    all_scores = {
        arm: predict(tail, vx).sigmoid().numpy() for arm, tail in tails.items()
    }
    all_scores["v1"] = predict(original, vx).sigmoid().numpy()
    comparison, flags = {}, {}
    for arm, scores in all_scores.items():
        threshold = records[arm]["threshold"] if arm in records else parent["threshold"]
        comparison[arm] = measure(vy, scores, threshold)
        fpr, recall, _ = roc_curve(vy, scores, drop_intermediate=False)
        comparison[arm]["observed_fpr_at_recall_85"] = float(fpr[recall >= 0.85].min())
        flags[arm] = scores >= threshold
        write(
            output / arm / "validation.json",
            [
                dict(
                    video_id=r["video_id"],
                    label=int(r["label"]),
                    score=float(score),
                    split="validation",
                )
                for r, score in zip(validation, scores, strict=True)
            ],
        )
    primary = "layer4_hard_negatives"
    model.backbone.layer4 = tails[primary][0]
    model.head = tails[primary][3]
    original_state = load_file(str(artifacts / parent["artifact"]))
    for key, value in model.state_dict().items():
        if not key.startswith(("backbone.layer4.", "head.")):
            assert torch.equal(value, original_state[key]), key
    for name, module in model.backbone.layer4.named_modules():
        if isinstance(module, nn.BatchNorm3d):
            assert all(
                torch.equal(value, original_state[f"backbone.layer4.{name}.{key}"])
                for key, value in module.state_dict().items()
            )
    artifact = output / "best.safetensors"
    save_file(model.state_dict(), str(artifact))
    entry = dict(
        parent,
        version="rwf-last-block-validation-v1",
        artifact=artifact.relative_to(artifacts).as_posix(),
        sha256=checksum(artifact),
        threshold=records[primary]["threshold"],
        metrics=None,
        validation_metrics=comparison[primary],
        hardware="CPU, 4 Torch threads",
        limitations=(
            "RWF development validation. Last residual block and head fine-tuned; "
            "batch normalization fixed. Recording and pretraining independence unverified."
        ),
    )
    restored = TrainedDetector(entry, artifacts)
    restored.load()
    for label in ("0", "1"):
        i, row = next((i, r) for i, r in enumerate(validation) if r["label"] == label)
        prepared = read_input(data, row, entry, audit[row["video_id"]]["sha256"])
        with torch.inference_mode():
            restored_score = restored.model(prepared.unsqueeze(0)).sigmoid().item()
        assert abs(restored_score - all_scores[primary][i]) < 1e-5
    p, v1 = comparison[primary], comparison["v1"]
    result = dict(
        comparison=comparison,
        entry=entry,
        paired_group_intervals=paired_intervals(
            vy, flags[primary], flags["v1"], [r["source_group_id"] for r in validation]
        ),
        target_met=(
            p["false_positive_rate"] <= v1["false_positive_rate"] - 0.05
            and p["recall"] >= v1["recall"] - 0.03
            and p["balanced_accuracy"] >= v1["balanced_accuracy"]
        ),
        test_evaluated=False,
        full_vs_cached_agreement=True,
    )
    write(output / "results.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
