"""Evaluate complementary frozen video features on protected RWF splits."""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from vista_ml.data import checksum
from vista_ml.hard_negative import measure, paired_intervals, recall_threshold
from vista_ml.inference import read_registry
from vista_ml.regularize import cache_data
from vista_ml.transfer import write


def appearance_and_change(sequence):
    return (
        sequence.mean(axis=1),
        np.abs(np.diff(sequence, axis=1)).mean(axis=1),
    )


def main():
    root = Path.cwd()
    artifacts = root / "artifacts"
    previous = artifacts / "rwf-r3d-hard-negative-v3"
    output = artifacts / "rwf-feature-fusion-v1"
    output.mkdir()
    split_path = previous / "frozen-selection.json"
    split = json.loads(split_path.read_text())
    assert split["manifest_sha256"] == checksum(root / "data/rwf-manifest.csv")
    registry = {
        entry["model_id"]: entry
        for entry in read_registry(artifacts / "registry.json")
        if entry["version"] == "rwf-transfer-validation-v1"
    }
    for entry in registry.values():
        assert checksum(artifacts / entry["artifact"]) == entry["sha256"]
    assert registry["r3d_18"]["sha256"] == split["parent_sha256"]
    rows, (rx, y), (rv, vy), r_hash = cache_data(root, registry["r3d_18"])
    other, (mx, my), (mv, mvy), m_hash = cache_data(root, registry["cnn_lstm"])
    assert rows == other and y.equal(my) and vy.equal(mvy)
    train = [r for r in rows if r["split"] == "train"]
    validation = [r for r in rows if r["split"] == "validation"]
    index = {r["video_id"]: i for i, r in enumerate(train)}
    fit = [index[v] for v in split["fit_ids"]]
    cal = [index[v] for v in split["calibration_ids"]]
    assert len(fit) + len(cal) == len(set(fit + cal)) == len(train)
    assert not (
        {train[i]["source_group_id"] for i in fit}
        & {train[i]["source_group_id"] for i in cal}
    )
    train_blocks = (rx.numpy(), *appearance_and_change(mx.numpy()))
    final_blocks = (rv.numpy(), *appearance_and_change(mv.numpy()))
    results, models = {}, {}
    with threadpool_limits(limits=2):
        for arm, count in (("r3d_probe", 1), ("fusion_probe", 3)):
            scalers, matrices = [], []
            for block in train_blocks[:count]:
                scaler = StandardScaler().fit(block[fit])
                scale = np.sqrt(512 / block.shape[1])
                matrices.append(scaler.transform(block) * scale)
                scalers.append((scaler, scale))
            x = np.concatenate(matrices, axis=1)
            model = LogisticRegression(C=0.01, max_iter=2000).fit(x[fit], y[fit])
            assert model.n_iter_[0] < model.max_iter
            threshold = recall_threshold(y[cal], model.predict_proba(x[cal])[:, 1])
            models[arm] = (model, scalers, threshold)
            write(
                output / f"{arm}-parameters.json",
                dict(
                    coefficients=model.coef_[0].tolist(),
                    intercept=model.intercept_[0],
                    threshold=threshold,
                    blocks=[
                        dict(
                            mean=scaler.mean_.tolist(),
                            std=scaler.scale_.tolist(),
                            multiplier=scale,
                        )
                        for scaler, scale in scalers
                    ],
                ),
            )
        write(
            output / "frozen-selection.json",
            dict(
                protocol_sha256=checksum(root / "docs/rwf-feature-fusion-protocol.md"),
                split_sha256=checksum(split_path),
                r3d_features_sha256=r_hash,
                mobilenet_features_sha256=m_hash,
                models={
                    arm: checksum(output / f"{arm}-parameters.json") for arm in models
                },
                frozen_at_utc=datetime.now(timezone.utc).isoformat(),
            ),
        )
        flags = {}
        for arm, (model, scalers, threshold) in models.items():
            x = np.concatenate(
                [
                    scaler.transform(block) * scale
                    for (scaler, scale), block in zip(scalers, final_blocks)
                ],
                axis=1,
            )
            scores = model.predict_proba(x)[:, 1]
            results[arm] = measure(vy, scores, threshold)
            flags[arm] = scores >= threshold
            write(
                output / f"{arm}-validation.json",
                [
                    dict(
                        video_id=row["video_id"],
                        label=int(row["label"]),
                        score=float(score),
                        split="validation",
                    )
                    for row, score in zip(validation, scores, strict=True)
                ],
            )
    results["v1_original"] = registry["r3d_18"]["validation_metrics"]
    fusion, probe, v1 = (
        results[arm] for arm in ("fusion_probe", "r3d_probe", "v1_original")
    )
    report = dict(
        comparison=results,
        paired_group_intervals=paired_intervals(
            vy,
            flags["fusion_probe"],
            flags["r3d_probe"],
            [r["source_group_id"] for r in validation],
        ),
        target_met=(
            fusion["roc_auc"] > max(probe["roc_auc"], v1["roc_auc"])
            and fusion["recall"] >= v1["recall"] - 0.03
        ),
        test_evaluated=False,
    )
    write(output / "results.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
