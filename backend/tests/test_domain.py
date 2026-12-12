import numpy as np
import pytest

from app.detectors import MockDetector
from app.domain import Prediction, ScoredClip, VideoClip, aggregate_incidents


def clip(start=0.0):
    return VideoClip("video", start, start + 1, 2, np.zeros((2, 8, 8, 3), dtype=np.uint8))


@pytest.mark.parametrize(
    "scenario,expected",
    [
        ("none", [0.1, 0.1, 0.1]),
        ("isolated", [0.1, 0.9, 0.1]),
        ("sustained", [0.1, 0.9, 0.9]),
        ("intermittent", [0.1, 0.9, 0.1]),
    ],
)
def test_mock_contract(scenario, expected):
    detector = MockDetector(scenario)
    detector.load()
    assert detector.health()["mode"] == "synthetic"
    assert [detector.predict(clip(i)).score for i in range(3)] == expected


def test_mock_failure():
    with pytest.raises(RuntimeError):
        MockDetector("failure").predict(clip())


def test_clip_and_prediction_validation():
    with pytest.raises(ValueError):
        Prediction("mock", "1", 1.2, 0)
    with pytest.raises(ValueError):
        VideoClip("v", 1, 0, 2, np.zeros((1, 2, 2, 3), dtype=np.uint8))


def test_incident_policy_overlaps_gaps_and_boundary():
    clips = [
        ScoredClip(0, 2, 0.9),
        ScoredClip(1, 3, 0.8),
        ScoredClip(3.5, 4.5, 0.95),
        ScoredClip(7, 8, 0.2),
    ]
    result = aggregate_incidents(clips, 0.7, 0.5, 1)
    assert len(result) == 1
    assert (result[0].start, result[0].end, result[0].max_score) == (0, 4.5, 0.95)


def test_incident_minimum_duration():
    assert aggregate_incidents([ScoredClip(0, 0.5, 0.8)], 0.7, 0, 1) == []
