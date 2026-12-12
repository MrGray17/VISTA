import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from vista_ml.data import checksum, load_manifest, safe_path


def prepare_frames(frames, size=112, augment=False):
    if len(frames) == 0:
        raise ValueError("No frames")
    # One transform for the entire sequence preserves temporal coherence.
    flip = augment and random.random() < 0.5
    brightness = random.uniform(0.9, 1.1) if augment else 1
    crop = random.uniform(0.85, 1) if augment else 1
    offset_x, offset_y = random.random(), random.random()
    prepared = []
    for frame in frames:
        h, w = frame.shape[:2]
        ch, cw = max(1, int(h * crop)), max(1, int(w * crop))
        y, x = int((h - ch) * offset_y), int((w - cw) * offset_x)
        image = cv2.resize(frame[y : y + ch, x : x + cw], (size, size))
        if flip:
            image = image[:, ::-1]
        prepared.append(np.clip(image.astype(np.float32) * brightness / 255, 0, 1))
    tensor = torch.from_numpy(np.stack(prepared)).permute(0, 3, 1, 2)
    return (
        tensor - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    ) / torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]


class ManifestDataset(Dataset):
    def __init__(
        self,
        manifest: Path,
        root: Path,
        split: str,
        frames=16,
        size=112,
        cache_dir: Path | None = None,
    ):
        self.rows = [r for r in load_manifest(manifest) if r["split"] == split]
        if not self.rows:
            raise ValueError(f"No videos for split {split}")
        self.root, self.frames, self.size, self.augment = (
            root,
            frames,
            size,
            split == "train",
        )
        self.cache_dir = cache_dir
        self.cache_keys = []
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            self.cache_keys = [
                checksum(safe_path(root, r["relative_path"])) for r in self.rows
            ]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        cache = None
        if self.cache_dir is not None:
            cache = (
                self.cache_dir
                / f"{self.cache_keys[index]}-{self.frames}-{self.size}-rgb-v1.npy"
            )
            if cache.is_file():
                frames = np.load(cache, allow_pickle=False)
                if (
                    frames.shape != (self.frames, self.size, self.size, 3)
                    or frames.dtype != np.uint8
                ):
                    raise ValueError("Invalid frame cache")
                return prepare_frames(frames, self.size, self.augment), torch.tensor(
                    float(row["label"])
                )
        capture = cv2.VideoCapture(str(safe_path(self.root, row["relative_path"])))
        try:
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if count <= 0:
                raise ValueError(f"Unreadable video: {row['video_id']}")
            frames = []
            for position in np.linspace(0, count - 1, self.frames).astype(int):
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(position))
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"Decode failed: {row['video_id']}")
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if cache is not None:
                # Cache only deterministic sampling/resizing; augmentation is fresh each epoch.
                frames = np.stack(
                    [cv2.resize(f, (self.size, self.size)) for f in frames]
                )
                temporary = cache.with_suffix(".tmp")
                with temporary.open("wb") as stream:
                    np.save(stream, frames, allow_pickle=False)
                temporary.replace(cache)
            return prepare_frames(frames, self.size, self.augment), torch.tensor(
                float(row["label"])
            )
        finally:
            capture.release()
