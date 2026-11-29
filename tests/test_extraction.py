from datetime import date

import pytest
from PIL import Image

from docclass.extract_eval import ExtractConfig, run_extract_eval, write_outputs
from docclass.extraction import SCHEMAS, build_request, extract
from docclass.pipeline import process
from docclass.schemas import DocumentRecord, ReceiptFields
from docclass.taxonomy import DocType
from tests.conftest import message_json, tool_use_json

RECEIPT = {
    "company": "YONG CEN ENTERPRISE",
    "address": "9, JALAN SUBANG JASA 3, 40150 SHAH ALAM, SELANGOR.",
    "date": "2017-05-21",
    "time": "14:02",
    "total": 108.0,
    "payment_method": "CASH",
    "items": [{"description": "RICE 10KG", "quantity": 2, "unit_price": 54.0, "amount": 108.0}],
}


def classified(label: str, conf: float):
    return message_json({"reasoning": "r", "label": label, "confidence": conf})


def test_every_type_has_a_schema_with_all_fields_required():
    assert set(SCHEMAS) == set(DocType)
    for model in SCHEMAS.values():
        schema = model.model_json_schema()
        assert set(schema.get("required", [])) == set(schema["properties"]), model.__name__


def test_request_uses_the_schema_for_the_given_type_and_high_resolution(big_color_photo):
    req = build_request(big_color_photo, DocType.RECEIPT)
    assert req["output_format"] is SCHEMAS[DocType.RECEIPT]
    assert "receipt" in req["messages"][0]["content"][-1]["text"]
    assert req["fallbacks"] == "default"


def test_extract_parses_typed_fields(fake_api, gray_page):
    fake_api.response = message_json(RECEIPT)
    e = extract(fake_api.client, gray_page, DocType.RECEIPT)
    assert e.fields.date == date(2017, 5, 21)
    assert e.fields.total == 108.0
    assert e.fields.items[0].description == "RICE 10KG"
    body = fake_api.last_body()
    assert "total" in body["output_config"]["format"]["schema"]["properties"]


# ---------------------------------------------------------------- pipeline


def test_confident_document_is_classified_then_extracted(fake_api, gray_page):
    fake_api.script([classified("receipt", 0.97), message_json(RECEIPT)])
    r = process(fake_api.client, gray_page, threshold=0.85)
    assert r.status == "auto"
    assert r.doc_type is DocType.RECEIPT
    assert r.fields["total"] == 108.0
    assert [s["step"] for s in r.steps] == ["classify", "extract"]
    assert r.cost_usd == pytest.approx(sum(s["cost_usd"] for s in r.steps))


def test_without_escalation_low_confidence_goes_straight_to_review(fake_api, gray_page):
    fake_api.script([classified("memo", 0.55)])
    r = process(fake_api.client, gray_page, threshold=0.85, escalate=False)
    assert r.status == "needs_review" and "0.55" in r.review_reason
    assert r.fields is None
    assert len(fake_api.requests) == 1  # no extraction call was paid for


def agent_verdict(label: str, conf: float):
    return message_json({"reasoning": "Looked closer.", "label": label, "confidence": conf})


def test_agent_resolves_unsure_document_then_it_is_extracted(fake_api, gray_page, fewshot_pool):
    fake_api.script(
        [
            classified("invoice", 0.6),
            tool_use_json(("get_page", {"region": "top", "rotate": 0})),
            agent_verdict("receipt", 0.95),
            message_json(RECEIPT),
        ]
    )
    r = process(fake_api.client, gray_page, threshold=0.85, examples=fewshot_pool)
    assert r.status == "escalated"
    assert r.doc_type is DocType.RECEIPT and r.confidence == 0.95
    assert r.fields["total"] == 108.0
    assert [s["step"] for s in r.steps] == ["classify", "escalate", "extract"]
    assert r.steps[1]["turns"] == 2
    extract_body = fake_api.last_body()
    assert "receipt" in extract_body["messages"][0]["content"][-1]["text"]  # agent's label used


def test_flagged_document_goes_to_review_with_the_agents_reason(fake_api, gray_page, fewshot_pool):
    fake_api.script(
        [
            classified("memo", 0.5),
            tool_use_json(("flag_for_review", {"reason": "Page is mostly illegible."})),
            agent_verdict("memo", 0.4),
        ]
    )
    r = process(fake_api.client, gray_page, threshold=0.85, examples=fewshot_pool)
    assert r.status == "needs_review"
    assert r.review_reason == "Page is mostly illegible."
    assert r.fields is None and len(fake_api.requests) == 3


def test_api_failure_becomes_error_status(fake_api, gray_page):
    fake_api.script([classified("invoice", 0.99), 500])
    r = process(fake_api.client, gray_page)
    assert r.status == "error" and "boom" in r.error
    assert r.to_dict()["doc_type"] == "invoice"


# ---------------------------------------------------------------- extraction eval


@pytest.fixture
def receipts(tmp_path):
    out = []
    for i in range(2):
        path = tmp_path / f"r{i}.png"
        Image.new("RGB", (600, 1200), color=(255, 255, 255)).save(path)
        out.append(
            DocumentRecord(
                id=f"r{i}",
                split="dev",
                label=DocType.RECEIPT,
                source="sroie",
                source_label="receipt",
                path=str(path),
                fields=ReceiptFields(
                    company="YONG CEN ENTERPRISE",
                    address="9, JALAN SUBANG JASA 3, 40150 SHAH ALAM, SELANGOR.",
                    date="21/05/2017",
                    total="108.00",
                ),
            )
        )
    return out


def test_extract_eval_scores_fields(fake_api, receipts, tmp_path):
    fake_api.script([message_json(RECEIPT), message_json({**RECEIPT, "total": 100.0})])
    config = ExtractConfig(split="dev", model="claude-opus-5-5", effort="low", max_edge=2576)
    run_dir = tmp_path / "run"
    rows = run_extract_eval(fake_api.client, config, receipts, run_dir, workers=1)
    m = write_outputs(run_dir, config, rows)

    assert m["n"] == 2
    assert m["all_correct"] == 0.5
    assert m["fields"]["total"]["accuracy"] == 0.5
    assert m["fields"]["date"]["accuracy"] == 1.0
    report = (run_dir / "report.md").read_text()
    assert "| total | 108.00 | 100.0 |" in report


def test_extract_eval_ignores_documents_without_ground_truth(fake_api, receipts, tmp_path):
    unlabeled = receipts[0].model_copy(update={"id": "x", "fields": None})
    fake_api.script([message_json(RECEIPT)])
    config = ExtractConfig(split="dev", model="claude-opus-5-5", effort="low", max_edge=2576)
    rows = run_extract_eval(fake_api.client, config, [unlabeled, receipts[1]], tmp_path, workers=1)
    assert [r["id"] for r in rows] == ["r1"]
