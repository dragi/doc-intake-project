"""Build data/sample.sqlite: SAMPLE data for working on the web app without an API key.

Nothing in it is model output. Labels come from the dataset's ground truth (with a few
deliberately swapped to exercise the review queue), confidences and token counts are
random, and only SROIE receipts get fields (their labeled ground truth). The database is
marked as sample data, and the app shows a banner saying so.

Once you have a key, use real results instead: docclass ingest + docclass run, then
docclass serve --replay.

    python scripts/sample_data.py
    docclass serve --replay --db data/sample.sqlite
"""

from __future__ import annotations

import random
import sys

from docclass.config import DATA_DIR
from docclass.data import load_manifest
from docclass.pipeline import PipelineResult
from docclass.pricing import cost_usd
from docclass.store import Store
from docclass.taxonomy import DocType

OUT = DATA_DIR / "sample.sqlite"
MODEL = "claude-opus-5-5"
CONFUSABLE = {
    DocType.INVOICE: DocType.RECEIPT, DocType.RECEIPT: DocType.INVOICE,
    DocType.MEMO: DocType.LETTER, DocType.LETTER: DocType.MEMO, DocType.EMAIL: DocType.MEMO,
    DocType.FORM: DocType.OTHER, DocType.OTHER: DocType.FORM, DocType.BUDGET: DocType.INVOICE,
    DocType.RESUME: DocType.OTHER,
}  # fmt: skip
TOOLS = [
    ("get_page", {"region": "top", "rotate": 0}),
    ("lookup_types", None),
    ("compare_to_examples", None),
]


def step(name: str, rng: random.Random, **extra) -> dict:
    inp, out, read = rng.randint(1400, 2600), rng.randint(150, 900), rng.randint(0, 9000)
    return {
        "step": name, "model": MODEL, "input_tokens": inp, "output_tokens": out,
        "cache_read_tokens": read, "cost_usd": cost_usd(MODEL, inp, out, 0, read),
        "latency_s": round(rng.uniform(1.5, 6.0), 2), **extra,
    }  # fmt: skip


def main() -> int:
    rng = random.Random(7)
    if OUT.exists():
        OUT.unlink()
    store = Store(OUT)
    store.set_meta("sample_data", "1")
    docs = load_manifest("dev")
    missing = [d for d in docs if not (DATA_DIR.parent / d.path).exists()]
    if missing:
        print("images missing; run python -m docclass.data first", file=sys.stderr)
        return 1

    for d in docs:
        doc_id, _ = store.add(d.path)
        wrong = rng.random() < 0.15
        first_label = CONFUSABLE[d.label] if wrong else d.label
        conf = round(rng.uniform(0.45, 0.8) if wrong else rng.uniform(0.75, 0.99), 2)
        fields = d.fields.model_dump() if d.fields else None
        r = PipelineResult(path=d.path, status="auto", doc_type=first_label, confidence=conf,
                           reasoning="Sample data: no model was called.")  # fmt: skip
        r.steps.append(step("classify", rng, label=first_label.value, confidence=conf,
                            reasoning=r.reasoning))  # fmt: skip
        if conf < 0.85:
            calls = []
            for name, inp in TOOLS[: rng.randint(1, 3)]:
                pair = sorted({first_label.value, d.label.value, CONFUSABLE[d.label].value})[:2]
                calls.append({"tool": name, "input": inp or {"doc_types": pair}})
            settle = rng.random() < 0.7
            label = d.label if settle else first_label
            vconf = round(rng.uniform(0.88, 0.97) if settle else rng.uniform(0.5, 0.75), 2)
            verdict = {"reasoning": "Sample data: no model was called.", "label": label.value,
                       "confidence": vconf}  # fmt: skip
            r.steps.append(step("escalate", rng, turns=len(calls) + 1, tool_calls=calls,
                                flagged=False, flag_reason=None, verdict=verdict, error=None))  # fmt: skip
            r.doc_type, r.confidence = label, vconf
            if not settle:
                r.status = "needs_review"
                r.review_reason = f"agent confidence {vconf:.2f} is below 0.85"
            else:
                r.status = "escalated"
        if r.status != "needs_review":
            r.fields = fields if r.doc_type is DocType.RECEIPT else None
            r.steps.append(step("extract", rng))
        r.cost_usd = sum(s["cost_usd"] for s in r.steps)
        store.save_result(doc_id, r, route=r.status if r.status != "needs_review" else None)

    s = store.summary()
    print(f"wrote {OUT} (SAMPLE data): {s['documents']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
