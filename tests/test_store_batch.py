import pytest
from PIL import Image

from docclass import batch, intake
from docclass.pipeline import PipelineResult
from docclass.pricing import cost_usd
from docclass.schemas import ClassificationResult
from docclass.store import Store
from docclass.taxonomy import DocType
from tests.conftest import message_json, tool_use_json

RECEIPT = {
    "company": "YONG CEN ENTERPRISE", "address": "9, JALAN SUBANG JASA 3", "date": "2017-05-21",
    "time": None, "total": 108.0, "payment_method": "CASH", "items": [],
}  # fmt: skip


def classified(label, conf):
    return message_json({"reasoning": "r", "label": label, "confidence": conf})


@pytest.fixture
def store():
    s = Store()
    yield s
    s.close()


@pytest.fixture
def pages(tmp_path):
    """Three distinct small scans."""
    paths = []
    for i in range(3):
        path = tmp_path / f"p{i}.png"
        Image.new("L", (300, 400), color=200 + i).save(path)
        paths.append(str(path))
    return paths


# ---------------------------------------------------------------- store


def test_same_file_is_ingested_once(store, pages, tmp_path):
    first, new = store.add(pages[0])
    copy = tmp_path / "copy.png"
    copy.write_bytes(open(pages[0], "rb").read())
    again, new_again = store.add(copy)
    assert new and not new_again and first == again
    assert len(store.documents()) == 1


def test_result_and_steps_round_trip(store, pages):
    doc_id, _ = store.add(pages[0])
    r = PipelineResult(
        path=pages[0], status="auto", doc_type=DocType.RECEIPT, confidence=0.97,
        reasoning="till slip", fields={"total": 108.0}, cost_usd=0.01,
        steps=[{"step": "classify", "model": "claude-opus-5-5", "cost_usd": 0.01, "latency_s": 1.2}],
    )  # fmt: skip
    store.save_result(doc_id, r, route="auto")
    d = store.get(doc_id)
    assert d["status"] == "auto" and d["route"] == "auto" and d["fields"] == {"total": 108.0}
    loaded = store.load_result(doc_id)
    assert loaded.doc_type is DocType.RECEIPT and loaded.cost_usd == 0.01
    [step] = store.steps(doc_id)
    assert step["step"] == "classify" and step["detail"] == {"latency_s": 1.2}
    assert store.summary()["steps"]["classify"]["calls"] == 1


def test_review_changing_the_type_clears_old_fields(store, pages):
    doc_id, _ = store.add(pages[0])
    store.save_result(
        doc_id,
        PipelineResult(path=pages[0], status="needs_review", doc_type=DocType.MEMO,
                       confidence=0.5, fields={"subject": "x"}),
    )  # fmt: skip
    assert [d["id"] for d in store.review_queue()] == [doc_id]
    store.review(doc_id, DocType.LETTER, note="has a signature", reviewer="dk")
    d = store.get(doc_id)
    assert d["status"] == "reviewed" and d["doc_type"] == "letter" and d["fields"] is None
    assert store.review_queue() == []
    assert store.reviews(doc_id)[0]["previous_type"] == "memo"


# ---------------------------------------------------------------- live run and review


def test_interactive_run_stores_every_document(fake_api, store, pages, fewshot_pool):
    ids = [store.add(p)[0] for p in pages[:2]]
    fake_api.script([classified("receipt", 0.97), message_json(RECEIPT), classified("memo", 0.4)])
    intake.run(fake_api.client, store, escalate=False, workers=1, examples=fewshot_pool)
    a, b = (store.get(i) for i in ids)
    assert a["status"] == "auto" and a["fields"]["total"] == 108.0
    assert b["status"] == "needs_review" and "0.40" in b["review_reason"]
    assert store.to_process() == []


def test_review_extracts_fields_for_the_reviewers_type(fake_api, store, pages):
    doc_id, _ = store.add(pages[0])
    store.save_result(
        doc_id,
        PipelineResult(
            path=pages[0], status="needs_review", doc_type=DocType.INVOICE, confidence=0.5
        ),
    )
    fake_api.script([message_json(RECEIPT)])
    d = intake.review(fake_api.client, store, doc_id, DocType.RECEIPT)
    assert d["status"] == "reviewed" and d["fields"]["company"] == "YONG CEN ENTERPRISE"
    assert "receipt" in fake_api.last_body()["messages"][0]["content"][-1]["text"]


# ---------------------------------------------------------------- batches


def test_batch_params_carry_the_schema_and_drop_fallbacks(gray_page):
    from docclass.classifier import build_request

    params = batch.to_batch_params(build_request(gray_page))
    assert "fallbacks" not in params and "betas" not in params and "output_format" not in params
    fmt = params["output_config"]["format"]
    assert fmt["type"] == "json_schema" and "confidence" in fmt["schema"]["properties"]
    assert params["output_config"]["effort"] == "low"


def test_parse_message_validates_and_prices_at_the_batch_rate():
    from anthropic.types import Message

    msg = Message.model_validate(classified("memo", 0.8))
    parsed, stats = batch.parse_message(msg, ClassificationResult)
    assert parsed.label is DocType.MEMO
    full = cost_usd("claude-opus-5-5", 1500, 200, 0, 9000)
    assert stats.cost_usd == pytest.approx(full / 2)

    bad = Message.model_validate(message_json({"label": "memo"}))
    with pytest.raises(batch.ModelCallError, match="schema"):
        batch.parse_message(bad, ClassificationResult)


def test_batch_flow_classify_escalate_extract(fake_api, store, pages, fewshot_pool):
    ids = [store.add(p)[0] for p in pages]
    [cls_batch] = batch.submit_classify(fake_api.client, store, store.to_process())
    assert {store.get(i)["status"] for i in ids} == {"classifying"}

    # Nothing to collect until the batch ends.
    assert batch.collect(fake_api.client, store)["waiting"] == 1

    answers = {
        f"classify-{ids[0]}": classified("receipt", 0.97),  # confident
        f"classify-{ids[1]}": classified("invoice", 0.5),  # unsure: the agent settles it
        f"classify-{ids[2]}": "image could not be processed",  # failed request
    }
    fake_api.finish_batch(cls_batch, lambda cid, params: answers[cid])
    # Live calls made during collect: the agent's two turns for the unsure document.
    fake_api.script(
        [
            tool_use_json(("get_page", {"region": "top", "rotate": 0})),
            message_json({"reasoning": "till slip", "label": "receipt", "confidence": 0.93}),
        ]
    )
    counts = batch.collect(fake_api.client, store, examples=fewshot_pool, workers=1)
    assert counts == {"waiting": 0, "collected": 1, "to_extract": 2, "needs_review": 0, "errors": 1}
    assert (
        store.get(ids[2])["status"] == "error"
        and "could not be processed" in store.get(ids[2])["error"]
    )
    assert {store.get(i)["status"] for i in ids[:2]} == {"extracting"}

    [ext_batch] = [b["id"] for b in store.open_batches()]
    extract_params = fake_api.batches[ext_batch]["requests"][0]["params"]
    assert "receipt" in extract_params["messages"][0]["content"][-1]["text"]

    fake_api.finish_batch(ext_batch, lambda cid, params: message_json(RECEIPT))
    batch.collect(fake_api.client, store)
    a, b = store.get(ids[0]), store.get(ids[1])
    assert a["status"] == "auto" and b["status"] == "escalated"
    assert a["fields"]["total"] == 108.0
    assert [s["step"] for s in store.steps(ids[1])] == ["classify", "escalate", "extract"]
    assert [s["batch"] for s in store.steps(ids[1])] == [True, False, True]
    assert store.open_batches() == []
    assert [d["id"] for d in store.to_process()] == [ids[2]]  # the failure is retried next run


def test_large_queues_are_split_into_several_batches(monkeypatch):
    monkeypatch.setattr(batch, "MAX_BATCH_BYTES", 100)
    reqs = [{"custom_id": f"classify-{i}", "params": {"x": "y" * 40}} for i in range(5)]
    chunks = batch._chunks(reqs)
    assert len(chunks) > 1 and sum(len(c) for c in chunks) == 5


def test_cli_ingest_queue_review(tmp_path, pages, capsys):
    from docclass import cli

    db = str(tmp_path / "q.sqlite")
    assert cli.main(["ingest", *pages[:2], "--db", db]) == 0
    assert "added 2" in capsys.readouterr().out

    s = Store(db)
    s.save_result(
        1, PipelineResult(path=pages[0], status="needs_review", doc_type=DocType.MEMO,
                          confidence=0.5, review_reason="Faded scan."),
    )  # fmt: skip
    s.close()
    assert cli.main(["queue", "--db", db]) == 0
    out = capsys.readouterr().out
    assert "#1" in out and "memo (0.50): Faded scan." in out

    assert cli.main(["review", "1", "--no-extract", "--db", db]) == 0  # accepts the guess
    assert "reviewed as memo" in capsys.readouterr().out
    assert cli.main(["status", "--db", db]) == 0
    assert "pending 1, reviewed 1" in capsys.readouterr().out
