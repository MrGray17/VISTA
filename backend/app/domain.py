"""Framework-free analysis contracts and incident policy."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class VideoClip:
    video_id: str
    start: float
    end: float
    sample_fps: float
    frames: np.ndarray  # uint8, [time,height,width,3], RGB

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start or self.sample_fps <= 0:
            raise ValueError("Invalid clip timing")
        if self.frames.ndim != 4 or self.frames.shape[-1] != 3 or self.frames.dtype != np.uint8:
            raise ValueError("Frames must be uint8 RGB [T,H,W,3]")
        if len(self.frames) == 0:
            raise ValueError("Clip must contain frames")


@dataclass(frozen=True)
class Prediction:
    model_id: str
    model_version: str
    score: float
    latency_ms: float

    def __post_init__(self) -> None:
        if not 0 <= self.score <= 1 or self.latency_ms < 0:
            raise ValueError("Invalid prediction")


class ViolenceDetector(Protocol):
    model_id: str
    model_version: str

    def load(self) -> None: ...
    def predict(self, clip: VideoClip) -> Prediction: ...
    def health(self) -> dict: ...


@dataclass(frozen=True)
class ScoredClip:
    start: float
    end: float
    score: float


@dataclass(frozen=True)
class IncidentWindow:
    start: float
    end: float
    max_score: float
    avg_score: float


def aggregate_incidents(
    clips: list[ScoredClip], threshold: float, merge_gap: float, minimum_duration: float
) -> list[IncidentWindow]:
    """Union overlapping positive clips and bridge short gaps; never extend beyond clip ends."""
    if not 0 <= threshold <= 1 or merge_gap < 0 or minimum_duration < 0:
        raise ValueError("Invalid incident policy")
    positive = sorted((c for c in clips if c.score >= threshold), key=lambda c: c.start)
    groups: list[list[ScoredClip]] = []
    for clip in positive:
        if clip.start < 0 or clip.end <= clip.start or not 0 <= clip.score <= 1:
            raise ValueError("Invalid scored clip")
        if not groups or clip.start > max(c.end for c in groups[-1]) + merge_gap:
            groups.append([clip])
        else:
            groups[-1].append(clip)
    result = []
    for group in groups:
        start, end = min(c.start for c in group), max(c.end for c in group)
        if end - start >= minimum_duration:
            result.append(
                IncidentWindow(
                    start,
                    end,
                    max(c.score for c in group),
                    sum(c.score for c in group) / len(group),
                )
            )
    return result
