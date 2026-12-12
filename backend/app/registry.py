"""Registry metadata stays lightweight; PyTorch is loaded only for actual inference."""

import hashlib
import importlib.util
import json
from pathlib import Path

from app.config import settings
from app.detectors import MockDetector


def artifact_path(entry: dict) -> Path:
    root = settings.model_root.resolve()
    path = (root / entry["artifact"]).resolve()
    if not path.is_relative_to(root) or path.suffix != ".safetensors":
        raise ValueError("Untrusted model path")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != entry["sha256"]:
        raise ValueError("Model checksum mismatch")
    return path


def entries() -> list[dict]:
    if not settings.model_registry.exists():
        return []
    data = json.loads(settings.model_registry.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Registry must be a list")
    seen = set()
    for entry in data:
        key = (entry["model_id"], entry["version"])
        if key in seen or entry["model_id"] == "mock":
            raise ValueError("Duplicate or reserved model version")
        seen.add(key)
        if entry["architecture"] not in {
            "cnn_lstm",
            "c3d",
            "r3d_18",
            "cnn_lstm_regularized",
            "r3d_linear",
        }:
            raise ValueError("Unsupported architecture")
        if not 4 <= entry["frames"] <= 128 or not 32 <= entry["size"] <= 512:
            raise ValueError("Invalid model input dimensions")
        if not 0 <= entry["threshold"] <= 1 or not entry.get("training_manifest_sha256"):
            raise ValueError("Missing training provenance or invalid threshold")
        if not 0 < entry.get("sample_fps", 2) <= 30:
            raise ValueError("Invalid model sample rate")
    return data


def available_models() -> list[dict]:
    result = [
        {
            "id": "mock",
            "version": "1.0",
            "available": settings.mock_enabled,
            "mode": "synthetic",
            "scenario": settings.mock_scenario,
            "metrics": None,
        }
    ]
    for entry in entries():
        reason = None
        try:
            artifact_path(entry)
            if importlib.util.find_spec("vista_ml") is None:
                reason = "ML runtime is not installed"
        except (OSError, ValueError) as error:
            reason = str(error)
        result.append(
            {
                "id": entry["model_id"],
                "version": entry["version"],
                "architecture": entry["architecture"],
                "available": reason is None,
                "mode": "trained",
                "error": reason,
                "threshold": entry["threshold"],
                "metrics": entry.get("metrics"),
                "hardware": entry.get("hardware"),
                "dataset_version": entry.get("dataset_version"),
                "limitations": entry.get("limitations"),
                "validation_candidate": entry.get("validation_candidate", False),
                "validation_metrics": entry.get("validation_metrics"),
            }
        )
    present = {r["id"] for r in result}
    for name in ["cnn_lstm", "c3d"]:
        if name not in present:
            result.append(
                {
                    "id": name,
                    "available": False,
                    "mode": "trained",
                    "metrics": None,
                    "error": "No trained artifact registered",
                }
            )
    return result


def resolve(model_id: str, version: str | None = None) -> dict:
    if model_id == "mock":
        if not settings.mock_enabled or version not in {None, "1.0"}:
            raise ValueError("Mock mode is disabled or version unavailable")
        return {"model_id": "mock", "version": "1.0", "threshold": settings.threshold}
    matches = [
        e
        for e in entries()
        if e["model_id"] == model_id and (version is None or e["version"] == version)
    ]
    if not matches:
        raise ValueError("Model version is not registered")
    if version is None and len(matches) != 1:
        raise ValueError("Select an explicit model version")
    artifact_path(matches[0])
    return matches[0]


def create_detector(model_id: str, version: str, config: dict):
    if model_id == "mock":
        resolve(model_id, version)
        return MockDetector(config["scenario"])
    entry = resolve(model_id, version)
    if entry != config.get("model_entry"):
        raise ValueError("Model registry changed since analysis submission")
    from vista_ml.inference import TrainedDetector

    return TrainedDetector(entry, settings.model_root, settings.inference_device)
