import numpy as np
import pytest

from vista_ml.scene_audit import fingerprints, overlapping_sources


def test_screen_requires_two_distinct_candidate_frames():
    candidate = np.array([0, 2**64 - 1], dtype=np.uint64)
    reference = np.array(
        [[0, 0], [0, 2**64 - 1], [0xAAAAAAAAAAAAAAAA] * 2], dtype=np.uint64
    )
    assert overlapping_sources(candidate, reference) == [1]
    with pytest.raises(ValueError):
        overlapping_sources(candidate[:1], reference)


def test_fingerprints_preserve_resized_scene_and_detect_different_pattern():
    rng = np.random.default_rng(42)
    frame = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    hashes = fingerprints([frame, frame.copy()])
    assert hashes.dtype == np.uint64 and hashes[0] == hashes[1]
    assert fingerprints([np.rot90(frame).copy()])[0] != hashes[0]


@pytest.mark.parametrize("samples", [8, 16, 32])
def test_sequential_reference_fingerprints_match_uniform_seeking(tmp_path, samples):
    import cv2
    from vista_ml.scene_audit import video_fingerprints, sample_video_frames
    from vista_ml.transfer import load_rgb

    path = tmp_path / "scene.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    assert writer.isOpened()
    rng = np.random.default_rng(7)
    for _ in range(23):
        writer.write(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))
    writer.release()
    np.testing.assert_array_equal(
        video_fingerprints(path, samples), fingerprints(load_rgb(path, samples))
    )
    expected = load_rgb(path, samples)
    for full in [False, True]:
        actual, count = sample_video_frames(path, samples, full_decode=full)
        assert count == 23
        np.testing.assert_array_equal(actual, expected)
