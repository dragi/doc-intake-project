import pytest

from docclass.metrics import (
    Row,
    accuracy,
    calibration,
    confusion,
    coverage_curve,
    macro_f1,
    per_class,
    percentile,
    top_confusions,
)

# 6 documents: 4 right, 1 wrong (memo read as letter), 1 failed call
ROWS = [
    Row("invoice", "invoice", 0.95),
    Row("invoice", "invoice", 0.9),
    Row("memo", "memo", 0.8),
    Row("memo", "letter", 0.6),
    Row("letter", "letter", 0.85),
    Row("letter", None, None),
]
LABELS = ["invoice", "memo", "letter"]


def test_accuracy_counts_failed_calls_as_wrong():
    assert accuracy(ROWS) == pytest.approx(4 / 6)


def test_per_class_precision_recall():
    s = per_class(ROWS, LABELS)
    assert s["invoice"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 2}
    # memo: 1 of 2 found, nothing wrongly called memo
    assert s["memo"]["precision"] == 1.0 and s["memo"]["recall"] == 0.5
    # letter: 1 true positive, 1 false positive (the memo), 1 missed (the failure)
    assert s["letter"]["precision"] == 0.5 and s["letter"]["recall"] == 0.5


def test_macro_f1_skips_types_with_no_support():
    s = per_class(ROWS, [*LABELS, "resume"])
    assert macro_f1(s) == pytest.approx((1.0 + 2 / 3 + 0.5) / 3)


def test_confusion_puts_failures_in_error_column():
    m = confusion(ROWS, LABELS)
    assert m["memo"]["letter"] == 1
    assert m["letter"]["error"] == 1
    assert sum(sum(r.values()) for r in m.values()) == len(ROWS)


def test_top_confusions():
    assert top_confusions(ROWS) == [("memo", "letter", 1)]


def test_perfectly_calibrated_model_has_zero_ece():
    rows = [Row("a", "a", 0.75)] * 3 + [Row("a", "b", 0.75)]
    assert calibration(rows)["ece"] == pytest.approx(0.0)


def test_overconfident_model_has_large_ece():
    rows = [Row("a", "b", 0.99)] * 4
    result = calibration(rows)
    assert result["ece"] == pytest.approx(0.99)
    assert result["bins"][0]["count"] == 4  # confidence 0.99 lands in the top bin


def test_coverage_curve():
    curve = {c["threshold"]: c for c in coverage_curve(ROWS, [0.5, 0.9])}
    # >= 0.5: five scored docs, four right
    assert curve[0.5]["coverage"] == pytest.approx(5 / 6)
    assert curve[0.5]["accuracy"] == pytest.approx(4 / 5)
    # >= 0.9: only the two invoices
    assert curve[0.9]["escalated"] == 4
    assert curve[0.9]["accuracy"] == 1.0


def test_percentile_nearest_rank():
    assert percentile([1, 2, 3, 4], 50) == 2
    assert percentile([1, 2, 3, 4], 95) == 4
    assert percentile([], 50) is None
