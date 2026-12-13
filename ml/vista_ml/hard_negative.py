"""Train and compare R3D heads on group-separated RWF development data."""

import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from sklearn.model_selection import StratifiedGroupKFold
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from vista_ml.data import checksum, safe_path
from vista_ml.evaluate import metrics
from vista_ml.inference import TrainedDetector, read_registry
from vista_ml.models import seed_everything
from vista_ml.preprocessing import prepare_for_model
from vista_ml.regularize import cache_data
from vista_ml.transfer import load_rgb, write

SEED = 42
ARMS = ("control", "mixup", "hard_negative_mixup")


@torch.inference_mode()
def logits(head, x):
    return head.eval()(x).flatten()


def fit(template, x, y, cx, cy, weight, mixup):
    seed_everything(SEED)
    rng = np.random.default_rng(SEED)
    head = copy.deepcopy(template)
    for layer in head:
        if isinstance(layer, torch.nn.Linear):
            layer.reset_parameters()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    history, best_loss, best_state = [], float("inf"), None
    for epoch in range(1, 31):
        head.train()
        total_loss, total_weight = 0.0, 0.0
        for batch in torch.randperm(len(y)).split(64):
            a, ya, wa = x[batch], y[batch], weight[batch]
            if mixup:
                perm = torch.randperm(len(batch))
                alpha = float(rng.beta(0.2, 0.2))
                z = head(alpha * a + (1 - alpha) * a[perm]).flatten()
                losses = alpha * wa * bce(z, ya, reduction="none")
                losses += (1 - alpha) * wa[perm] * bce(z, ya[perm], reduction="none")
            else:
                losses = wa * bce(head(a).flatten(), ya, reduction="none")
            count = wa.sum()
            optimizer.zero_grad(set_to_none=True)
            (losses.sum() / count).backward()
            optimizer.step()
            total_loss += losses.detach().sum().item()
            total_weight += count.item()
        loss = bce(logits(head, cx), cy).item()
        history.append(
            dict(
                epoch=epoch, train_loss=total_loss / total_weight, validation_loss=loss
            )
        )
        if loss < best_loss:
            best_loss = loss
            best_state = copy.deepcopy(head.state_dict())
    head.load_state_dict(best_state)
    return head.eval(), history


def recall_threshold(labels, scores):
    positives = np.sort(scores[np.asarray(labels) == 1])
    required = int(np.ceil(0.85 * len(positives)))
    return float(positives[-required])


def measure(labels, scores, threshold):
    result = metrics(labels, scores, threshold)
    result["balanced_accuracy"] = (result["recall"] + result["specificity"]) / 2
    return result


def paired_intervals(labels, first, second, groups):
    y = np.asarray(labels, dtype=bool)
    group_ids, inverse = np.unique(groups, return_inverse=True)
    counts = np.zeros((len(group_ids), 6), dtype=np.int64)
    np.add.at(
        counts,
        inverse,
        np.stack([y, ~y, y & first, ~y & first, y & second, ~y & second], axis=1),
    )
    draws = np.random.default_rng(SEED).integers(
        len(group_ids), size=(1000, len(group_ids))
    )
    pos, neg, tp_a, fp_a, tp_b, fp_b = counts[draws].sum(axis=1).T
    usable = (pos > 0) & (neg > 0)
    recall_diff = (tp_a[usable] - tp_b[usable]) / pos[usable]
    fpr_diff = (fp_a[usable] - fp_b[usable]) / neg[usable]
    return {
        key: np.percentile(values, [2.5, 97.5]).tolist()
        for key, values in {
            "recall": recall_diff,
            "false_positive_rate": fpr_diff,
            "balanced_accuracy": (recall_diff - fpr_diff) / 2,
        }.items()
    }


def main():
    torch.set_num_threads(2)
    root = Path.cwd()
    artifacts = root / "artifacts"
    output = artifacts / "rwf-r3d-hard-negative-v3"
    protocol = root / "docs/r3d-hard-negative-protocol.md"
    output.mkdir()
    parent = next(
        row
        for row in read_registry(artifacts / "registry.json")
        if row["model_id"] == "r3d_18"
        and row["version"] == "rwf-transfer-validation-v1"
    )
    rows, (train_x, train_y), (evaluation_x, evaluation_y), feature_hash = cache_data(
        root, parent
    )
    train = [r for r in rows if r["split"] == "train"]
    evaluation = [r for r in rows if r["split"] == "validation"]
    groups = [r["source_group_id"] for r in train]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fit_ids, cal_ids = next(splitter.split(train_x, train_y, groups))
    fit_groups = {groups[i] for i in fit_ids}
    cal_groups = {groups[i] for i in cal_ids}
    evaluation_groups = {r["source_group_id"] for r in evaluation}
    assert not (
        fit_groups & cal_groups or (fit_groups | cal_groups) & evaluation_groups
    )
    x, y, cx, cy = (
        train_x[fit_ids],
        train_y[fit_ids],
        train_x[cal_ids],
        train_y[cal_ids],
    )
    assert all(len(labels.unique()) == 2 for labels in (y, cy, evaluation_y))
    detector = TrainedDetector(parent, artifacts)
    detector.load()
    model = detector.model
    heads = {"v1_original": model.head, "v1_recalibrated": model.head}
    thresholds = {"v1_original": parent["threshold"]}
    thresholds["v1_recalibrated"] = recall_threshold(
        cy, logits(model.head, cx).sigmoid().numpy()
    )
    weights = torch.ones_like(y)
    mined = []
    for arm in ARMS:
        if arm == "hard_negative_mixup":
            negatives = torch.where(y == 0)[0]
            order = logits(heads["control"], x[negatives]).argsort(
                descending=True, stable=True
            )
            hard = negatives[order[: len(negatives) // 4]]
            weights[hard] = 2
            mined = [train[fit_ids[i]]["video_id"] for i in hard.tolist()]
        head, history = fit(model.head, x, y, cx, cy, weights, arm != "control")
        heads[arm] = head
        thresholds[arm] = recall_threshold(cy, logits(head, cx).sigmoid().numpy())
        write(output / arm / "history.json", history)
        save_file(head.state_dict(), str(output / arm / "head.safetensors"))
        print(
            arm,
            "best calibration epoch",
            min(history, key=lambda row: row["validation_loss"])["epoch"],
            flush=True,
        )
    candidate = heads["hard_negative_mixup"]
    model.head = candidate
    checkpoint = output / "best.safetensors"
    save_file(model.state_dict(), str(checkpoint))
    entry = dict(
        parent,
        version="rwf-hard-negative-validation-v3",
        metrics=None,
        validation_metrics=None,
        threshold=thresholds["hard_negative_mixup"],
        sha256=checksum(checkpoint),
        artifact=checkpoint.relative_to(artifacts).as_posix(),
    )
    write(
        output / "frozen-selection.json",
        dict(
            protocol_sha256=checksum(protocol),
            features_sha256=feature_hash,
            manifest_sha256=checksum(root / "data/rwf-manifest.csv"),
            parent_sha256=parent["sha256"],
            frozen_at_utc=datetime.now(timezone.utc).isoformat(),
            thresholds=thresholds,
            head_hashes={
                arm: checksum(output / arm / "head.safetensors") for arm in ARMS
            },
            fit_ids=[train[i]["video_id"] for i in fit_ids],
            calibration_ids=[train[i]["video_id"] for i in cal_ids],
            mined_negative_ids=mined,
            entry=entry,
        ),
    )
    all_scores = {
        arm: logits(head, evaluation_x).sigmoid().numpy() for arm, head in heads.items()
    }
    labels = evaluation_y.tolist()
    comparison = {
        arm: measure(labels, values, thresholds[arm])
        for arm, values in all_scores.items()
    }
    expected = parent["validation_metrics"]
    for key in ("confusion_matrix", "roc_auc"):
        assert comparison["v1_original"][key] == expected[key], (
            f"V1 replay mismatch: {key}"
        )
    restored = TrainedDetector(entry, artifacts)
    restored.load()
    audit = {
        v["video_id"]: v
        for v in json.loads((root / "data/rwf-audit.json").read_text())["videos"]
    }
    data = root / "data/datasets/rwf2000/RWF-2000"
    for label in ("0", "1"):
        i, row = next((i, r) for i, r in enumerate(evaluation) if r["label"] == label)
        source = safe_path(data, row["relative_path"])
        assert checksum(source) == audit[row["video_id"]]["sha256"]
        prepared = prepare_for_model(
            load_rgb(source, entry["frames"]), entry
        ).unsqueeze(0)
        with torch.inference_mode():
            score = restored.model(prepared).sigmoid().item()
        assert abs(score - all_scores["hard_negative_mixup"][i]) < 1e-5
    first, second = comparison["hard_negative_mixup"], comparison["v1_recalibrated"]
    intervals = paired_intervals(
        labels,
        all_scores["hard_negative_mixup"] >= first["threshold"],
        all_scores["v1_recalibrated"] >= second["threshold"],
        [r["source_group_id"] for r in evaluation],
    )
    target = (
        first["false_positive_rate"] <= second["false_positive_rate"] - 0.05
        and first["recall"] >= second["recall"] - 0.03
        and first["balanced_accuracy"] >= second["balanced_accuracy"]
    )
    for arm, scores in all_scores.items():
        write(
            output / arm / "validation.json",
            [
                dict(
                    video_id=r["video_id"],
                    label=int(r["label"]),
                    score=float(score),
                    split="validation",
                )
                for r, score in zip(evaluation, scores, strict=True)
            ],
        )
    result = dict(
        fit=len(y),
        calibration=len(cy),
        validation=len(labels),
        mined_negatives=len(mined),
        comparison=comparison,
        paired_group_intervals=intervals,
        target_met=target,
        test_evaluated=False,
        full_vs_cached_agreement=True,
    )
    write(output / "results.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
