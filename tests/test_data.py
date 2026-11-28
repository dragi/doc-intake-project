import random

import pytest

from docclass.data import _assign, balanced_sample
from docclass.taxonomy import DocType


def test_balanced_sample_spreads_across_groups():
    items = [("ad", i) for i in range(50)] + [("news", i) for i in range(5)]
    out = balanced_sample(items, 8, key=lambda x: x[0], rng=random.Random(0))
    groups = [g for g, _ in out]
    assert groups.count("news") == 4
    assert groups.count("ad") == 4


def test_balanced_sample_fills_from_larger_group_when_one_runs_out():
    items = [("a", i) for i in range(10)] + [("b", 0)]
    out = balanced_sample(items, 6, key=lambda x: x[0], rng=random.Random(0))
    assert len(out) == 6 and len(set(out)) == 6


def test_balanced_sample_raises_when_not_enough():
    with pytest.raises(ValueError):
        balanced_sample([1, 2], 3, key=lambda x: 0, rng=random.Random(0))


def test_assign_gives_disjoint_splits_of_the_right_size():
    rows = [(i, "letter", DocType.LETTER) for i in range(20)]
    rows += [(100 + i, src, DocType.OTHER) for i, src in enumerate(["ad", "news"] * 10)]
    picked = _assign(rows, [("fewshot", 3), ("dev", 5)], random.Random(0))
    for doc_type in (DocType.LETTER, DocType.OTHER):
        splits = [s for s, _, t in picked.values() if t == doc_type]
        assert splits.count("fewshot") == 3
        assert splits.count("dev") == 5
