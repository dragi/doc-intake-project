"""Classification metrics, computed from (true label, predicted label, confidence) rows.

Plain Python on purpose: the eval sets are a few hundred rows, and keeping the math
visible makes each number easy to check.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

# Coverage-curve thresholds; the escalation threshold is picked from these. A coarse grid
# on purpose: with ~90 dev documents, tuning to the exact confidence values would overfit.
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)


@dataclass(frozen=True)
class Row:
    true: str
    pred: str | None  # None when the call failed
    confidence: float | None


def accuracy(rows: Sequence[Row]) -> float:
    """Share of rows predicted correctly. Failed calls count as wrong."""
    return sum(r.pred == r.true for r in rows) / len(rows) if rows else 0.0


def per_class(rows: Sequence[Row], labels: Sequence[str]) -> dict[str, dict[str, float]]:
    out = {}
    for label in labels:
        tp = sum(r.true == label and r.pred == label for r in rows)
        fp = sum(r.true != label and r.pred == label for r in rows)
        fn = sum(r.true == label and r.pred != label for r in rows)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": tp + fn,
        }
    return out


def macro_f1(per_class_scores: dict[str, dict[str, float]]) -> float:
    scored = [s["f1"] for s in per_class_scores.values() if s["support"] > 0]
    return sum(scored) / len(scored) if scored else 0.0


def confusion(rows: Sequence[Row], labels: Sequence[str]) -> dict[str, dict[str, int]]:
    """matrix[true][pred]. Failed calls are counted under the column "error"."""
    matrix = {t: {p: 0 for p in [*labels, "error"]} for t in labels}
    for r in rows:
        matrix[r.true][r.pred if r.pred is not None else "error"] += 1
    return matrix


def top_confusions(rows: Sequence[Row], n: int = 5) -> list[tuple[str, str, int]]:
    """Most frequent (true, predicted) mistakes."""
    counts = Counter((r.true, r.pred) for r in rows if r.pred is not None and r.pred != r.true)
    return [(t, p, c) for (t, p), c in counts.most_common(n)]


def calibration(rows: Sequence[Row], n_bins: int = 10) -> dict:
    """Expected calibration error plus the per-bin numbers behind it.

    A well-calibrated model that says 0.8 is right about 80% of the time. ECE is the
    support-weighted gap between stated confidence and actual accuracy across bins.
    """
    scored = [r for r in rows if r.pred is not None and r.confidence is not None]
    bins = []
    ece = 0.0
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        in_bin = [
            r
            for r in scored
            if lo <= r.confidence < hi or (i == n_bins - 1 and r.confidence == 1.0)
        ]
        if not in_bin:
            continue
        acc = accuracy(in_bin)
        conf = sum(r.confidence for r in in_bin) / len(in_bin)
        ece += len(in_bin) / len(scored) * abs(acc - conf)
        bins.append({"range": [lo, hi], "count": len(in_bin), "confidence": conf, "accuracy": acc})
    return {"ece": ece, "bins": bins}


def coverage_curve(rows: Sequence[Row], thresholds: Sequence[float] = THRESHOLDS) -> list[dict]:
    """For each threshold t: if results with confidence >= t are auto-accepted, what share
    of documents is that (coverage), and how accurate are the accepted ones?"""
    out = []
    for t in thresholds:
        accepted = [r for r in rows if r.confidence is not None and r.confidence >= t]
        out.append(
            {
                "threshold": t,
                "coverage": len(accepted) / len(rows) if rows else 0.0,
                "accuracy": accuracy(accepted) if accepted else None,
                "escalated": len(rows) - len(accepted),
            }
        )
    return out


def pick_threshold(rows: Sequence[Row], target: float) -> dict | None:
    """The lowest threshold whose auto-accepted documents are at least `target` accurate.

    Lowest, because it auto-accepts the most documents while still meeting the target.
    Returns that point of the coverage curve, or None if no threshold meets the target.
    """
    for point in coverage_curve(rows):
        if point["accuracy"] is not None and point["accuracy"] >= target:
            return point
    return None


def percentile(values: Sequence[float], p: float) -> float | None:
    """Nearest-rank percentile, p in [0, 100]."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]
