"""Export genuine per-video predictions from a trusted registered artifact."""

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from vista_ml.data import checksum, load_manifest, safe_path
from vista_ml.inference import TrainedDetector, read_registry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("registry", type=Path)
    parser.add_argument("model_id")
    parser.add_argument("version")
    parser.add_argument("artifact_root", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    args = parser.parse_args()
    entry = next(
        (
            e
            for e in read_registry(args.registry)
            if e["model_id"] == args.model_id and e["version"] == args.version
        ),
        None,
    )
    if entry is None:
        parser.error("Model version not registered")
    detector = TrainedDetector(entry, args.artifact_root)
    detector.load()
    wall_start = time.perf_counter()
    results = []
    for row in load_manifest(args.manifest):
        if row["split"] != args.split:
            continue
        capture = cv2.VideoCapture(str(safe_path(args.data_root, row["relative_path"])))
        try:
            count, fps = (
                int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                capture.get(cv2.CAP_PROP_FPS),
            )
            if count <= 0 or fps <= 0:
                raise ValueError(f"Unreadable video: {row['video_id']}")
            frames = []
            for position in np.linspace(0, count - 1, entry["frames"]).astype(int):
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(position))
                ok, frame = capture.read()
                if not ok:
                    raise ValueError("Video decode failed")
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            prediction = detector.predict(
                SimpleNamespace(frames=np.stack(frames), start=0.0, end=count / fps)
            )
            results.append(
                {
                    "video_id": row["video_id"],
                    "label": int(row["label"]),
                    "dataset_source": row["dataset_source"],
                    "score": prediction.score,
                    "latency_ms": prediction.latency_ms,
                    "model_id": detector.model_id,
                    "version": detector.model_version,
                    "split": args.split,
                }
            )
        finally:
            capture.release()
    if not results:
        raise ValueError("No videos in selected split")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    elapsed = time.perf_counter() - wall_start
    import torch
    from vista_ml.resources import peak_process_bytes

    benchmark = {
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": checksum(args.manifest),
        "predictions_sha256": checksum(args.output),
        "artifact_sha256": entry["sha256"],
        "videos": len(results),
        "wall_seconds": elapsed,
        "end_to_end_videos_per_second": len(results) / elapsed,
        "wall_scope": "Video open, temporal frame seeking/decoding, preprocessing and batch-one CPU inference; excludes model load",
        "adapter_latency_scope": "Preprocessing and model forward pass; excludes video decoding and model load; no warmup exclusion",
        "artifact_bytes": detector.artifact().stat().st_size,
        "parameters": sum(p.numel() for p in detector.model.parameters()),
        "device": str(detector.device),
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "peak_process_memory_bytes": peak_process_bytes(),
        "memory_scope": "OS-reported process peak resident/working-set memory since launch; includes Python, Torch, decoder and model; not GPU or whole-system memory",
    }
    args.output.with_suffix(".benchmark.json").write_text(
        json.dumps(benchmark, indent=2)
    )


if __name__ == "__main__":
    main()
