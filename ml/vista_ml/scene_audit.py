"""Conservative sampled-scene overlap screen, not a proof of independence."""

import cv2
import numpy as np


def fingerprints(frames):
    values = []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
        coefficients = cv2.dct(gray.astype(np.float32))[:8, :8].flatten()
        bits = coefficients > np.median(coefficients[1:])
        bits[0] = False
        values.append(sum(int(bit) << i for i, bit in enumerate(bits)))
    return np.asarray(values, dtype=np.uint64)


def sample_video_frames(path, samples=8, full_decode=False):
    """Read uniform RGB samples in one pass; optionally retrieve/check every frame."""
    if samples < 1:
        raise ValueError("At least one sample is required")
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count <= 0:
            raise ValueError(f"Unreadable scene reference: {path}")
        positions = np.linspace(0, count - 1, samples).astype(int).tolist()
        wanted, decoded = set(positions), {}
        for index in range(count):
            if full_decode:
                ok, frame = capture.read()
            else:
                ok = capture.grab()
                frame = None
            if not ok:
                raise ValueError(f"Video decode failed at frame {index}: {path}")
            if index in wanted:
                if not full_decode:
                    ok, frame = capture.retrieve()
                    if not ok:
                        raise ValueError(f"Video frame retrieval failed: {path}")
                decoded[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if full_decode and capture.read()[0]:
            raise ValueError(f"Decoded frame count exceeds metadata: {path}")
        return np.stack([decoded[index] for index in positions]), count
    finally:
        capture.release()


def video_fingerprints(path, samples=8):
    frames, _ = sample_video_frames(path, samples)
    return fingerprints(frames)


def overlapping_sources(candidate, reference, max_distance=6, min_frames=2):
    """Return reference video indices matching at least two candidate frames."""
    if reference.ndim != 2 or len(candidate) < min_frames:
        raise ValueError("Expected per-video reference frame fingerprints")
    distances = np.bitwise_count(candidate[:, None, None] ^ reference[None, :, :])
    matched_frames = (distances <= max_distance).any(axis=2).sum(axis=0)
    return np.flatnonzero(matched_frames >= min_frames).tolist()
