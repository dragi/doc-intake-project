from datetime import date

import pytest

from docclass.fieldscore import (
    normalize_text,
    parse_amount,
    parse_date,
    score_receipt,
    summarize,
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("21/05/2017", date(2017, 5, 21)),
        ("25-12-2018", date(2018, 12, 25)),
        ("09/03/18", date(2018, 3, 9)),  # day first, two-digit year
        ("06 MAY 2018", date(2018, 5, 6)),
        ("2019-01-15", date(2019, 1, 15)),
        ("not a date", None),
        (None, None),
    ],
)
def test_parse_date_handles_sroie_formats(raw, expected):
    assert parse_date(raw) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("RM 108.00", 108.0),
        ("$7.30", 7.3),
        ("1,234.50", 1234.5),
        ("12,50", 12.5),
        (193, 193.0),
        ("", None),
        (None, None),
    ],
)
def test_parse_amount(raw, expected):
    assert parse_amount(raw) == expected


def test_normalize_text_ignores_case_punctuation_and_spacing():
    a = "NO.2, JALAN METRO PERDANA TIMUR 11.\nKEPONG"
    b = "No 2 Jalan Metro Perdana Timur 11 Kepong"
    assert normalize_text(a) == normalize_text(b)


TRUTH = {
    "company": "YONG CEN ENTERPRISE",
    "date": "21/05/2017",
    "address": "9, JALAN SUBANG JASA 3, 40150 SHAH ALAM, SELANGOR.",
    "total": "RM 108.00",
}


def test_matching_receipt_is_all_correct_despite_format_differences():
    predicted = {
        "company": "Yong Cen Enterprise",
        "date": "2017-05-21",
        "address": "9 JALAN SUBANG JASA 3 40150 SHAH ALAM SELANGOR",
        "total": 108.0,
    }
    s = score_receipt(predicted, TRUTH)
    assert s["all_correct"]
    assert s["similarity"]["address"] == 1.0


def test_wrong_and_missing_fields_are_marked():
    predicted = {
        "company": "YONG CEN ENTERPRISES",  # one extra letter
        "date": "2017-21-05",  # unparseable
        "address": None,
        "total": 100.0,  # subtotal instead of total
    }
    s = score_receipt(predicted, TRUTH)
    assert s["correct"] == {"company": False, "address": False, "date": False, "total": False}
    assert s["similarity"]["company"] > 0.95
    assert s["similarity"]["address"] == 0.0


def test_fields_without_ground_truth_are_skipped():
    s = score_receipt({"company": "X", "total": 1.0}, {"company": "X", "total": "1.00"})
    assert set(s["correct"]) == {"company", "total"} and s["all_correct"]


def test_summarize():
    good = score_receipt({**TRUTH, "date": "2017-05-21"}, TRUTH)
    bad = score_receipt({**TRUTH, "total": 1.0}, TRUTH)
    m = summarize([good, bad])
    assert m["all_correct"] == 0.5
    assert m["fields"]["total"]["accuracy"] == 0.5
    assert m["fields"]["company"]["accuracy"] == 1.0
