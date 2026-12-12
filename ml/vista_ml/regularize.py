"""Additional fixed, validation-only experiments reusing frozen feature caches."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, TensorDataset

from vista_ml.data import checksum, load_manifest
from vista_ml.models import build_model, seed_everything
from vista_ml.transfer import load_rgb, selected_threshold, write
from vista_ml.preprocessing import prepare_for_model


def cache_data(root, parent):
    rows = [
        r
        for r in load_manifest(root / "data/rwf-manifest.csv")
        if r["split"] in {"train", "validation"}
    ]
    audit = json.loads((root / "data/rwf-audit.json").read_text())
    assert not audit["errors"] and audit["manifest_sha256"] == checksum(
        root / "data/rwf-manifest.csv"
    )
    audited = {r["video_id"]: r for r in audit["videos"]}
    metadata = json.loads(
        (
            root / "artifacts" / Path(parent["artifact"]).parent / "metadata.json"
        ).read_text()
    )
    fingerprint = hashlib.sha256()
    features = []
    for row in rows:
        key = f"{audited[row['video_id']]['sha256']}-{metadata['pretrained_sha256'][:16]}-{parent['preprocessing']}-{parent['frames']}.npy"
        path = root / "data/cache/transfer-features" / key
        feature = np.load(path, allow_pickle=False)
        expected = (8, 576) if parent["model_id"] == "cnn_lstm" else (512,)
        if (
            feature.shape != expected
            or feature.dtype != np.float32
            or not np.isfinite(feature).all()
        ):
            raise ValueError("Invalid frozen feature cache")
        fingerprint.update(key.encode())
        fingerprint.update(bytes.fromhex(checksum(path)))
        features.append(feature)
    groups = {}
    for row in rows:
        groups.setdefault(row["source_group_id"], set()).add(row["split"])
    assert all(len(value) == 1 for value in groups.values())
    x = torch.from_numpy(np.stack(features))
    y = torch.tensor([float(r["label"]) for r in rows])
    indices = {
        s: torch.tensor([i for i, r in enumerate(rows) if r["split"] == s])
        for s in ["train", "validation"]
    }
    return (
        rows,
        (x[indices["train"]], y[indices["train"]]),
        (x[indices["validation"]], y[indices["validation"]]),
        fingerprint.hexdigest(),
    )


def recurrent_fit(initial, train, validation, lr, output):
    seed_everything(42)
    model = copy.deepcopy(initial)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.1
    )
    loader = DataLoader(TensorDataset(*train), batch_size=32, shuffle=True)
    best, stale, best_state, history = float("inf"), 0, None, []
    for epoch in range(60):
        model.eval()
        model.temporal.train()
        model.head.train()
        total = 0.0
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model.forward_features(x), y
            )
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
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, validation[1]
            ).item()
        history.append(
            dict(
                epoch=epoch + 1, train_loss=total / len(train[1]), validation_loss=loss
            )
        )
        if loss < best:
            best, stale = loss, 0
            best_state = {
                k: v.clone()
                for k, v in model.state_dict().items()
                if k.startswith(("temporal.", "head."))
            }
        else:
            stale += 1
        write(output / "history.json", history)
        print(
            json.dumps(
                dict(model="cnn_lstm_regularized", learning_rate=lr, **history[-1])
            ),
            flush=True,
        )
        if stale >= 8:
            break
    model.load_state_dict(best_state, strict=False)
    return model, best, history


def main():
    torch.set_num_threads(2)
    root = Path.cwd()
    artifacts = root / "artifacts"
    registry = json.loads((artifacts / "registry.json").read_text())
    summary = []
    for family, architecture in [
        ("cnn_lstm", "cnn_lstm_regularized"),
        ("r3d_18", "r3d_linear"),
    ]:
        output = artifacts / f"rwf-{family}-regularized-v2"
        if (output / "metadata.json").exists():
            raise ValueError("Refusing to overwrite a completed experiment")
        parent = next(
            e
            for e in registry
            if e["model_id"] == family and e["version"] == "rwf-transfer-validation-v1"
        )
        assert checksum(artifacts / parent["artifact"]) == parent["sha256"]
        rows, train, validation, fingerprint = cache_data(root, parent)
        seed_everything(42)
        model = build_model(architecture).eval()
        state = load_file(str(artifacts / parent["artifact"]))
        prefix = "features." if family == "cnn_lstm" else "backbone."
        model.load_state_dict(
            {k: v for k, v in state.items() if k.startswith(prefix)}, strict=False
        )
        for name, p in model.named_parameters():
            if name.startswith(prefix):
                p.requires_grad_(False)
        dims = (0, 1) if family == "cnn_lstm" else (0,)
        model.feature_mean.copy_(train[0].mean(dim=dims))
        std = train[0].std(dim=dims, unbiased=False)
        model.feature_std.copy_(torch.where(std > 1e-6, std, torch.ones_like(std)))
        trials, history = [], None
        if family == "cnn_lstm":
            fitted = []
            for lr in [0.001, 0.0003, 0.0001]:
                candidate, loss, h = recurrent_fit(
                    model, train, validation, lr, output / f"lr-{lr}"
                )
                trials.append(
                    dict(learning_rate=lr, validation_bce=loss, epochs=len(h))
                )
                fitted.append((loss, candidate, h, lr))
            _, model, history, selected = min(fitted, key=lambda t: t[0])
        else:
            tx = (
                ((train[0] - model.feature_mean) / model.feature_std)
                .numpy()
                .astype(np.float64)
            )
            vx = (
                ((validation[0] - model.feature_mean) / model.feature_std)
                .numpy()
                .astype(np.float64)
            )
            fitted = []
            for c in [0.01, 0.1, 1.0]:
                clf = LogisticRegression(
                    C=c, solver="lbfgs", max_iter=2000, random_state=42
                ).fit(tx, train[1].numpy())
                if clf.n_iter_.max() >= 2000:
                    raise ValueError("Logistic solver failed to converge")
                logits = torch.from_numpy(clf.decision_function(vx)).float()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, validation[1]
                ).item()
                trials.append(
                    dict(C=c, validation_bce=loss, iterations=int(clf.n_iter_.max()))
                )
                fitted.append((loss, c, clf))
            _, selected, clf = min(fitted, key=lambda t: t[0])
            with torch.no_grad():
                model.head.weight.copy_(torch.from_numpy(clf.coef_).float())
                model.head.bias.copy_(torch.from_numpy(clf.intercept_).float())
            with torch.inference_mode():
                exported = model.forward_features(validation[0]).numpy()
            assert np.allclose(
                exported, clf.decision_function(vx), atol=2e-5, rtol=1e-5
            )
        model.eval()
        with torch.inference_mode():
            scores = torch.sigmoid(
                torch.cat([model.forward_features(x) for x in validation[0].split(64)])
            ).tolist()
        measured = selected_threshold(validation[1].tolist(), scores)
        eligible = (
            measured["balanced_accuracy"]
            >= parent["validation_metrics"]["balanced_accuracy"] + 0.01
            and measured["false_positive_rate"]
            <= parent["validation_metrics"]["false_positive_rate"] + 0.02
        )
        sample = next(r for r in rows if r["split"] == "validation")
        entry = dict(
            parent,
            architecture=architecture,
            version="rwf-regularized-validation-v2",
            validation_metrics=measured,
            threshold=measured["threshold"],
            artifact=(output / "best.safetensors").relative_to(artifacts).as_posix(),
            metrics=None,
        )
        x = prepare_for_model(
            load_rgb(
                root / "data/datasets/rwf2000/RWF-2000" / sample["relative_path"],
                entry["frames"],
            ),
            entry,
        ).unsqueeze(0)
        with torch.inference_mode():
            assert abs(torch.sigmoid(model(x)).item() - scores[0]) < 1e-5
        assert all(
            torch.equal(v, model.state_dict()[k])
            for k, v in state.items()
            if k.startswith(prefix)
        )
        output.mkdir(parents=True, exist_ok=True)
        save_file(
            {k: v.contiguous() for k, v in model.state_dict().items()},
            str(output / "best.safetensors"),
        )
        entry["sha256"] = checksum(output / "best.safetensors")
        entry["limitations"] = (
            "Exploratory internal validation after multiple experiments; no new blind test. Frozen pretrained representation, train-only normalization and regularized head. Not deployment-validated."
        )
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
        metadata = dict(
            architecture=architecture,
            frames=entry["frames"],
            size=entry["size"],
            device="cpu",
            seed=42,
            selection="Minimum internal validation BCE across a fixed regularization protocol",
            selected_setting=selected,
            trials=trials,
            validation_metrics=measured,
            validation_candidate=True,
            test_evaluated=False,
            manifest_sha256=checksum(root / "data/rwf-manifest.csv"),
            protocol_sha256=checksum(root / "docs/regularization-protocol.md"),
            feature_cache_sha256=fingerprint,
            parent_artifact_sha256=parent["sha256"],
            artifact_sha256=entry["sha256"],
            frozen_backbone_verified=True,
            full_vs_cached_agreement=True,
            eligible=eligible,
            limitations=entry["limitations"],
        )
        write(output / "metadata.json", metadata)
        write(output / "validation.json", predictions)
        write(output / "candidate-entry.json", entry)
        if history:
            write(output / "history.json", history)
        source_audit = json.loads((root / "data/rwf-audit.json").read_text())
        write(output / "data-audit.json", source_audit)
        summary.append(
            dict(
                model=family,
                eligible=eligible,
                metrics=measured,
                previous=parent["validation_metrics"],
            )
        )
        print(json.dumps(summary[-1], indent=2), flush=True)
    write(artifacts / "regularization-comparison.json", summary)


if __name__ == "__main__":
    main()
