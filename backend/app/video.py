"""Incremental decoding; no complete video is kept in memory."""

from pathlib import Path

import cv2
import numpy as np
import imageio_ffmpeg
import subprocess
from app.domain import VideoClip


def normalize_video(source: Path, target: Path) -> None:
    """Normalize accepted containers/codecs into browser-compatible H264 MP4."""
    try:
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-vf",
                "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-movflags",
                "+faststart",
                str(target),
            ],
            check=True,
            timeout=180,
            capture_output=True,
        )
    except (subprocess.SubprocessError, OSError) as error:
        target.unlink(missing_ok=True)
        raise ValueError("Video could not be converted to browser-compatible MP4") from error


def inspect_video(path: Path) -> dict:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("Unsupported or corrupt video")
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, _ = capture.read()
        if not ok or fps <= 0 or count <= 0 or width <= 0 or height <= 0:
            raise ValueError("Unsupported or corrupt video")
        return {"duration": count / fps, "fps": fps, "width": width, "height": height}
    finally:
        capture.release()


def read_clips(
    path: Path, video_id: str, clip_seconds: float, stride_seconds: float, sample_fps: float
):
    if min(clip_seconds, stride_seconds, sample_fps) <= 0:
        raise ValueError("Clip settings must be positive")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError("Cannot decode video")
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or total <= 0:
            raise ValueError("Invalid video metadata")
        duration = total / fps
        last_frame_seconds = (total - 1) / fps
        start = 0.0
        previous_frames = {}
        while start < duration:
            end = min(start + clip_seconds, duration)
            times = np.arange(start, end, 1 / sample_fps)
            frames = []
            window_frames = {}
            for timestamp in times:
                # A timestamp within the final frame's display interval can round
                # past EOF in OpenCV. Reuse that real final frame, not a missing one.
                seek_seconds = min(float(timestamp), last_frame_seconds)
                frame = window_frames.get(seek_seconds)
                if frame is None:
                    frame = previous_frames.get(seek_seconds)
                if frame is None:
                    capture.set(cv2.CAP_PROP_POS_MSEC, seek_seconds * 1000)
                    ok, decoded = capture.read()
                    if not ok:
                        raise ValueError(f"Video decoding failed at {timestamp:.3f}s")
                    frame = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
                window_frames[seek_seconds] = frame
                frames.append(frame)
            previous_frames = window_frames
            if frames:
                yield VideoClip(video_id, start, end, sample_fps, np.stack(frames))
            start += stride_seconds
    finally:
        capture.release()
