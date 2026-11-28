"""Score extracted receipt fields against SROIE ground truth.

SROIE stores fields as printed ("21/05/2017", "RM 108.00"); the extractor returns
normalized values (2017-05-21, 108.0). Each field is compared on its meaning:
- company, address: text, compared after uppercasing and dropping punctuation and extra
  spaces. Exact match after that is the headline number; a similarity ratio (0-1) shows
  how close the misses were.
- date: parsed to a calendar date on both sides (SROIE dates are day-first).
- total: parsed to a number on both sides, equal to the cent.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from difflib import SequenceMatcher

FIELDS = ("company", "address", "date", "total")
TEXT_FIELDS = ("company", "address")

_DATE_FORMATS = ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d-%m-%y", "%d %b %Y", "%Y-%m-%d")


def normalize_text(s: str | None) -> str:
    if not s:
        return ""
    s = re.sub(r"[^0-9A-Z]+", " ", s.upper())
    return " ".join(s.split())


def similarity(a: str | None, b: str | None) -> float:
    return SequenceMatcher(None, normalize_text(a), normalize_text(b)).ratio()


def parse_date(value: str | date | None) -> date | None:
    if value is None or isinstance(value, date):
        return value
    s = " ".join(value.strip().split())
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def parse_amount(value: str | float | int | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, int | float):
        return float(value)
    s = re.sub(r"[^0-9.,\-]", "", value)
    if "," in s and "." in s:
        s = s.replace(",", "")  # thousands separators: 1,234.50
    elif "," in s:
        s = s.replace(",", ".")  # decimal comma: 12,50
    try:
        return float(s)
    except ValueError:
        return None


def field_correct(name: str, predicted, truth) -> bool:
    if name in TEXT_FIELDS:
        return normalize_text(predicted) == normalize_text(truth)
    if name == "date":
        p, t = parse_date(predicted), parse_date(truth)
        return p is not None and p == t
    if name == "total":
        p, t = parse_amount(predicted), parse_amount(truth)
        return p is not None and t is not None and abs(p - t) < 0.005
    raise ValueError(f"unknown field {name}")


def score_receipt(predicted: dict, truth: dict) -> dict:
    """Per-field correctness (and text similarity) for one receipt.

    Fields with no ground truth are skipped rather than counted either way.
    """
    out: dict = {"correct": {}, "similarity": {}}
    for name in FIELDS:
        if not truth.get(name):
            continue
        out["correct"][name] = field_correct(name, predicted.get(name), truth[name])
        if name in TEXT_FIELDS:
            out["similarity"][name] = similarity(predicted.get(name), truth[name])
    out["all_correct"] = bool(out["correct"]) and all(out["correct"].values())
    return out


def summarize(scores: list[dict]) -> dict:
    """Field accuracy, mean text similarity and all-fields-correct rate across receipts."""
    per_field = {}
    for name in FIELDS:
        vals = [s["correct"][name] for s in scores if name in s["correct"]]
        sims = [s["similarity"][name] for s in scores if name in s.get("similarity", {})]
        per_field[name] = {
            "accuracy": sum(vals) / len(vals) if vals else None,
            "similarity": sum(sims) / len(sims) if sims else None,
            "n": len(vals),
        }
    return {
        "n": len(scores),
        "fields": per_field,
        "all_correct": sum(s["all_correct"] for s in scores) / len(scores) if scores else 0.0,
    }
