"""Evaluation metrics. Pixel AP is computed with a streaming histogram so it fits in laptop memory."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def image_auroc(scores, labels) -> float | None:
    labels = np.asarray(labels)
    if labels.min() == labels.max():
        return None  # undefined with only one class
    return float(roc_auc_score(labels, scores))


class StreamingPixelAP:
    """Average precision over every pixel of every test image, without holding them all in memory.

    Scores are put into `bins` equal-width bins between lo and hi; each bin edge is one threshold.
    With 20,000 bins this matches sklearn's average_precision_score up to ties inside a bin
    (checked in tests/test_metrics.py).
    """

    def __init__(self, lo: float, hi: float, bins: int = 20000):
        self.lo, self.hi, self.bins = float(lo), float(hi), int(bins)
        if self.hi <= self.lo:
            self.hi = self.lo + 1e-6
        self.pos = np.zeros(self.bins, np.int64)
        self.neg = np.zeros(self.bins, np.int64)

    def add(self, scores: np.ndarray, mask: np.ndarray) -> None:
        idx = np.clip(((scores - self.lo) / (self.hi - self.lo) * self.bins).astype(np.int64), 0, self.bins - 1)
        self.pos += np.bincount(idx[mask].ravel(), minlength=self.bins)
        self.neg += np.bincount(idx[~mask].ravel(), minlength=self.bins)

    def value(self) -> float | None:
        total_pos = self.pos.sum()
        if total_pos == 0:
            return None
        tp = np.cumsum(self.pos[::-1])      # threshold sweeps from the highest bin downwards
        fp = np.cumsum(self.neg[::-1])
        keep = (self.pos[::-1] + self.neg[::-1]) > 0
        tp, fp = tp[keep], fp[keep]
        precision = tp / (tp + fp)
        recall = tp / total_pos
        recall_prev = np.concatenate([[0.0], recall[:-1]])
        return float(np.sum((recall - recall_prev) * precision))
