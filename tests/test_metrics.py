import math

import numpy as np

from utils.metrics import ConfusionCounts, compute_binary_metrics, metrics_from_counts


def test_compute_binary_metrics_reports_change_detection_scores():
    """指标应以变化类为正类统计 TP/TN/FP/FN。"""

    pred = np.array([[0, 1, 1], [0, 0, 1]])
    target = np.array([[0, 1, 0], [0, 1, 1]])

    metrics = compute_binary_metrics(pred, target)

    assert metrics["tp"] == 2
    assert metrics["tn"] == 2
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert math.isclose(metrics["precision"], 2 / 3)
    assert math.isclose(metrics["recall"], 2 / 3)
    assert math.isclose(metrics["dice"], 2 / 3)
    assert math.isclose(metrics["accuracy"], 4 / 6)


def test_compute_binary_metrics_handles_empty_change_prediction():
    """没有变化像素时，变化类 precision/recall/dice 按 0 处理。"""

    pred = np.zeros((2, 2), dtype=np.uint8)
    target = np.zeros((2, 2), dtype=np.uint8)

    metrics = compute_binary_metrics(pred, target)

    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["dice"] == 0.0
    assert metrics["accuracy"] == 1.0


def test_metrics_from_counts_avoids_rebuilding_large_masks():
    """整景评估可直接累计混淆矩阵，避免重建超大掩膜。"""

    metrics = metrics_from_counts(ConfusionCounts(tp=2, tn=2, fp=1, fn=1))

    assert math.isclose(metrics["precision"], 2 / 3)
    assert math.isclose(metrics["recall"], 2 / 3)
    assert math.isclose(metrics["dice"], 2 / 3)
    assert math.isclose(metrics["accuracy"], 4 / 6)
