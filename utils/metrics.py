"""二值变化检测指标。

类别 0 表示未变化，类别 1 表示变化。指标先累计像素级混淆矩阵，再统一计算，
这样验证多个大场景时无需把所有预测拼成一张超大数组。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConfusionCounts:
    """二分类混淆矩阵中的 TP、TN、FP 和 FN。"""

    tp: int
    tn: int
    fp: int
    fn: int


def _safe_div(numerator: float, denominator: float) -> float:
    """分母为零时返回 0，避免产生 NaN。"""

    return 0.0 if denominator == 0 else float(numerator / denominator)


def confusion_counts(pred: np.ndarray, target: np.ndarray) -> ConfusionCounts:
    """根据预测图和标签图统计二分类混淆矩阵。"""

    pred_change = np.asarray(pred) > 0
    target_change = np.asarray(target) > 0
    if pred_change.shape != target_change.shape:
        raise ValueError(
            f"预测与标签形状必须一致，实际为 {pred_change.shape} 和 {target_change.shape}"
        )

    return ConfusionCounts(
        tp=int(np.logical_and(pred_change, target_change).sum()),
        tn=int(np.logical_and(~pred_change, ~target_change).sum()),
        fp=int(np.logical_and(pred_change, ~target_change).sum()),
        fn=int(np.logical_and(~pred_change, target_change).sum()),
    )


def kappa_from_counts(counts: ConfusionCounts) -> float:
    """由混淆矩阵计算 Cohen's Kappa。"""

    total = counts.tp + counts.tn + counts.fp + counts.fn
    if total == 0:
        return 0.0
    observed = (counts.tp + counts.tn) / total
    expected = (
        (counts.tp + counts.fp) * (counts.tp + counts.fn)
        + (counts.tn + counts.fn) * (counts.tn + counts.fp)
    ) / (total * total)
    return _safe_div(observed - expected, 1 - expected)


def metrics_from_counts(counts: ConfusionCounts) -> dict[str, float]:
    """由累计混淆矩阵计算变化类别指标。"""

    total = counts.tp + counts.tn + counts.fp + counts.fn
    precision = _safe_div(counts.tp, counts.tp + counts.fp)
    recall = _safe_div(counts.tp, counts.tp + counts.fn)
    dice = _safe_div(2 * precision * recall, precision + recall)
    return {
        "tp": counts.tp,
        "tn": counts.tn,
        "fp": counts.fp,
        "fn": counts.fn,
        "accuracy": _safe_div(counts.tp + counts.tn, total),
        "change_accuracy": recall,
        "nochange_accuracy": _safe_div(counts.tn, counts.tn + counts.fp),
        "precision": precision,
        "recall": recall,
        "dice": dice,
        "nochange_precision": _safe_div(counts.tn, counts.tn + counts.fn),
        "nochange_recall": _safe_div(counts.tn, counts.tn + counts.fp),
        "kappa": kappa_from_counts(counts),
    }


def compute_binary_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """直接计算一对二值预测图与标签图的指标。"""

    return metrics_from_counts(confusion_counts(pred, target))
