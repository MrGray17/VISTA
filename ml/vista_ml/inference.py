"""Trusted, checksum-verified safe tensor inference; no pickle loading."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from vista_ml.data import checksum
from vista_ml.preprocessing import prepare_for_model
from vista_ml.models import build_model


class TrainedDetector:
    def __init__(self, entry: dict, trusted_root: Path, device="cpu"):
        self.entry = entry
        self.root = trusted_root.resolve()
        self.model_id = entry["model_id"]
        self.model_version = entry["version"]
        self.device = torch.device(device)
        self.model = None

    def artifact(self):
        path = (self.root / self.entry["artifact"]).resolve()
        if not path.is_relative_to(self.root) or path.suffix != ".safetensors":
            raise ValueError("Untrusted artifact path or format")
        if checksum(path) != self.entry["sha256"]:
            raise ValueError("Artifact checksum mismatch")
        return path

    def health(self):
        try:
            self.artifact()
            return {"available": True, "mode": "trained", "version": self.model_version}
        except (OSError, ValueError) as error:
            return {"available": False, "error": str(error)}

    def load(self):
        if not self.entry.get("training_manifest_sha256"):
            raise ValueError("Training provenance is required")
        self.model = build_model(self.entry["architecture"]).to(self.device).eval()
        self.model.load_state_dict(
            load_file(str(self.artifact()), device=str(self.device)), strict=True
        )

    def predict(self, clip):
        # Structural contract avoids importing the web application into the ML package.
        from types import SimpleNamespace

        if self.model is None:
            raise RuntimeError("Model is not loaded")
        start = time.perf_counter()
        if (
            clip.frames.dtype != np.uint8
            or clip.frames.ndim != 4
            or clip.frames.shape[-1] != 3
            or len(clip.frames) == 0
        ):
            raise ValueError("Expected nonempty uint8 RGB frames")
        indices = np.linspace(0, len(clip.frames) - 1, self.entry["frames"]).astype(int)
        tensor = (
            prepare_for_model(clip.frames[indices], self.entry)
            .unsqueeze(0)
            .to(self.device)
        )
        with torch.inference_mode():
            score = torch.sigmoid(self.model(tensor)).item()
        return SimpleNamespace(
            model_id=self.model_id,
            model_version=self.model_version,
            score=score,
            latency_ms=(time.perf_counter() - start) * 1000,
            start=clip.start,
            end=clip.end,
        )


def read_registry(path: Path):
    entries = json.loads(path.read_text(encoding="utf-8"))
    keys = [(e["model_id"], e["version"]) for e in entries]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate model version")
    for entry in entries:
        if (
            entry["architecture"]
            not in {"cnn_lstm", "c3d", "r3d_18", "cnn_lstm_regularized", "r3d_linear"}
            or entry["frames"] < 4
            or entry["size"] < 32
        ):
            raise ValueError("Invalid model configuration")
        if not 0 <= entry["threshold"] <= 1:
            raise ValueError("Invalid model threshold")
    return entries
