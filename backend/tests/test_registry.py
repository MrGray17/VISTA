import hashlib
import json

import pytest

from app.config import settings
from app.registry import available_models, entries, resolve


def test_model_registry_versions_and_integrity(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "model_root", tmp_path)
    monkeypatch.setattr(settings, "model_registry", tmp_path / "registry.json")
    artifact = tmp_path / "weights.safetensors"
    artifact.write_bytes(b"not-loadable-test-fixture")
    entry = dict(
        model_id="cnn_lstm",
        version="v1",
        architecture="cnn_lstm",
        artifact=artifact.name,
        sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        frames=4,
        size=32,
        threshold=0.6,
        training_manifest_sha256="fixture",
    )
    settings.model_registry.write_text(json.dumps([entry]))
    assert resolve("cnn_lstm", "v1")["threshold"] == 0.6
    assert any(m["id"] == "cnn_lstm" for m in available_models())
    artifact.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        resolve("cnn_lstm", "v1")
    assert not next(m for m in available_models() if m["id"] == "cnn_lstm")["available"]
    entry["artifact"] = "../escape.safetensors"
    settings.model_registry.write_text(json.dumps([entry]))
    with pytest.raises(ValueError, match="Untrusted"):
        resolve("cnn_lstm", "v1")
    settings.model_registry.write_text(json.dumps([entry, entry]))
    with pytest.raises(ValueError, match="Duplicate"):
        entries()
