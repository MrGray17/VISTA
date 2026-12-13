import numpy as np

from vista_ml.hard_negative import paired_intervals, recall_threshold


def test_calibrated_threshold_rounds_up_required_recall_and_keeps_score_ties():
    labels = [1] * 7 + [0] * 2
    scores = np.array([0.10, 0.35, 0.35, 0.4, 0.5, 0.7, 0.9, 0.35, 0.95])
    threshold = recall_threshold(labels, scores)
    assert threshold == 0.35
    assert (scores[:7] >= threshold).sum() == 6
    assert (scores[:7] > threshold).sum() == 4


def test_paired_difference_preserves_clusters_and_direction():
    labels = [1, 1, 0, 0]
    better = np.array([True, True, False, False])
    worse = np.array([True, True, True, True])
    groups = ["positive scene", "positive scene", "negative scene", "negative scene"]
    assert paired_intervals(labels, better, worse, groups) == {
        "recall": [0, 0],
        "false_positive_rate": [-1, -1],
        "balanced_accuracy": [0.5, 0.5],
    }
