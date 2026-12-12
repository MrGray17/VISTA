import cv2
import numpy as np

from app.video import read_clips


def test_sampling_short_video_never_seeks_beyond_last_frame(tmp_path):
    path = tmp_path / "short.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    assert writer.isOpened()
    for index in range(41):
        writer.write(np.full((48, 64, 3), index * 5, dtype=np.uint8))
    writer.release()
    clips = list(read_clips(path, "short", 2, 1, 8))
    assert len(clips) == 2
    assert clips[0].start == 0 and clips[0].end == 41 / 25
    assert len(clips[0].frames) == 14 and len(clips[1].frames) == 6
    capture = cv2.VideoCapture(str(path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, 40)
        ok, last = capture.read()
        assert ok
        np.testing.assert_array_equal(clips[0].frames[-1], cv2.cvtColor(last, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
