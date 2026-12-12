"""Transfer adapters preserve frozen backbones and share exact preprocessing."""

import numpy as np
import pytest
import torch

from vista_ml.models import build_model
from vista_ml.preprocessing import prepare_for_model
from vista_ml.transfer import selected_threshold


@pytest.mark.parametrize("architecture", ["cnn_lstm", "r3d_18", "cnn_lstm_regularized", "r3d_linear"])
def test_frozen_cached_features_equal_full_model_and_head_has_gradients(architecture):
    torch.set_num_threads(2)
    model = build_model(architecture).eval()
    backbone = model.features if architecture.startswith("cnn_lstm") else model.backbone
    for p in backbone.parameters():
        p.requires_grad_(False)
    before = {k: v.clone() for k, v in backbone.state_dict().items()}
    x = torch.rand(2, 4, 3, 32, 32)
    with torch.no_grad():
        cached = model.extract_features(x)
        assert torch.allclose(model(x), model.forward_features(cached), atol=1e-6)
    model.head.train()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        model.forward_features(cached), torch.tensor([0.0, 1.0])
    )
    loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.head.parameters()
    )
    assert all(p.grad is None for p in backbone.parameters())
    assert all(torch.equal(v, before[k]) for k, v in backbone.state_dict().items())


def test_official_preprocessing_shapes_and_threshold_avoids_constant_positive():
    frames = np.full((4, 96, 128, 3), 127, dtype=np.uint8)
    x = prepare_for_model(
        frames, dict(size=224, preprocessing="mobilenet_imagenet1k_v1")
    )
    assert x.shape == (4, 3, 224, 224) and torch.isfinite(x).all()
    x = prepare_for_model(frames, dict(size=112, preprocessing="r3d18_kinetics400_v1"))
    assert x.shape == (4, 3, 112, 112) and torch.isfinite(x).all()
    with pytest.raises(ValueError, match="Unknown preprocessing"):
        prepare_for_model(frames, dict(size=64, preprocessing="r3d18_kinetics400_v1"))
    result = selected_threshold([0, 0, 1, 1], [0.2, 0.3, 0.6, 0.7])
    assert result["balanced_accuracy"] == 1 and result["false_positive_rate"] == 0


def test_history_write_recovers_from_temporary_windows_lock(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from vista_ml import transfer

    original = Path.replace
    attempts = []

    def locked_twice(path, target):
        attempts.append(target)
        if len(attempts) < 3:
            raise PermissionError("temporary file lock")
        return original(path, target)

    monkeypatch.setattr(Path, "replace", locked_twice)
    monkeypatch.setattr(transfer.time, "sleep", lambda _: None)
    target = tmp_path / "history.json"
    transfer.write(target, [{"epoch": 1}])
    assert json.loads(target.read_text()) == [{"epoch": 1}]
    assert len(attempts) == 3

    def permanently_locked(path, target):
        raise PermissionError("permanent file lock")

    monkeypatch.setattr(Path, "replace", permanently_locked)
    with pytest.raises(PermissionError, match="permanent"):
        transfer.write(target, [{"epoch": 2}])
    assert json.loads(target.read_text()) == [{"epoch": 1}]
