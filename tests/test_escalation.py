import json

import pytest

from docclass.escalation import MAX_TURNS, build_request, escalate, make_tools, resolved
from docclass.schemas import ClassificationResult
from docclass.taxonomy import DocType
from tests.conftest import message_json, tool_use_json

FIRST = ClassificationResult(reasoning="Header unclear.", label=DocType.MEMO, confidence=0.55)


def verdict(label="letter", confidence=0.92):
    return message_json(
        {"reasoning": "Salutation and signature.", "label": label, "confidence": confidence}
    )


def bodies(fake_api):
    return [json.loads(r.content) for r in fake_api.requests]


def test_agent_zooms_in_then_decides(fake_api, gray_page, fewshot_pool):
    fake_api.script([tool_use_json(("get_page", {"region": "top", "rotate": 0})), verdict()])
    e = escalate(fake_api.client, gray_page, FIRST, examples=fewshot_pool)

    assert e.error is None and e.verdict.label is DocType.LETTER
    assert e.tool_calls == [{"tool": "get_page", "input": {"region": "top", "rotate": 0}}]
    assert e.turns == 2 and not e.flagged
    assert resolved(e, threshold=0.85)

    second = bodies(fake_api)[1]
    result = second["messages"][-1]["content"][0]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "toolu_0"
    assert result["content"][0]["type"] == "image"  # the zoomed crop went back to the model


def test_request_caches_the_static_prefix_and_the_conversation(fake_api, gray_page, fewshot_pool):
    fake_api.script([verdict()])
    escalate(fake_api.client, gray_page, FIRST, examples=fewshot_pool)
    body = fake_api.last_body()
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert body["cache_control"] == {"type": "ephemeral"}
    assert {t["name"] for t in body["tools"]} == {
        "get_page", "lookup_types", "compare_to_examples", "flag_for_review",
    }  # fmt: skip
    assert all(t["strict"] for t in body["tools"])
    assert body["output_config"]["effort"] == "medium"
    assert "memo" in body["messages"][0]["content"][-1]["text"]  # first-pass answer is shown


def test_usage_and_cost_add_up_across_turns(fake_api, gray_page, fewshot_pool):
    fake_api.script([tool_use_json(("lookup_types", {"doc_types": ["memo", "letter"]})), verdict()])
    e = escalate(fake_api.client, gray_page, FIRST, examples=fewshot_pool)
    assert e.input_tokens == 3000 and e.cache_read_tokens == 18000
    assert e.cost_usd == pytest.approx(2 * (1500 * 4 + 200 * 20 + 9000 * 0.2) / 1e6)


def test_flagged_document_is_not_resolved_even_if_confident(fake_api, gray_page, fewshot_pool):
    fake_api.script(
        [tool_use_json(("flag_for_review", {"reason": "Two documents on one page."})), verdict()]
    )
    e = escalate(fake_api.client, gray_page, FIRST, examples=fewshot_pool)
    assert e.flagged and e.flag_reason == "Two documents on one page."
    assert not resolved(e, threshold=0.85)


def test_low_confidence_verdict_is_not_resolved(fake_api, gray_page, fewshot_pool):
    fake_api.script([verdict(confidence=0.6)])
    e = escalate(fake_api.client, gray_page, FIRST, examples=fewshot_pool)
    assert e.verdict.confidence == 0.6 and not resolved(e, threshold=0.85)


def test_agent_that_never_answers_stops_at_the_turn_limit(fake_api, gray_page, fewshot_pool):
    fake_api.response = tool_use_json(("get_page", {"region": "full", "rotate": 90}))
    e = escalate(fake_api.client, gray_page, FIRST, examples=fewshot_pool)
    assert len(fake_api.requests) == MAX_TURNS
    assert e.verdict is None and "no verdict" in e.error
    assert not resolved(e, threshold=0.0)


def test_refusal_is_an_error_not_a_verdict(fake_api, gray_page, fewshot_pool):
    fake_api.script([message_json(None, stop_reason="refusal")])
    e = escalate(fake_api.client, gray_page, FIRST, examples=fewshot_pool)
    assert e.verdict is None and "declined" in e.error


# ---------------------------------------------------------------- tools


def test_lookup_types_returns_definitions_and_the_pair_distinction(fewshot_pool):
    tools = {t.name: t for t in make_tools("x.png", fewshot_pool, {"tool_calls": []})}
    text = tools["lookup_types"].call({"doc_types": ["memo", "letter"]})
    assert text.startswith("memo:")
    assert "letter vs. memo" in text and "Dear" in text


def test_compare_to_examples_returns_labeled_images_of_the_requested_types(fewshot_pool):
    tools = {t.name: t for t in make_tools("x.png", fewshot_pool, {"tool_calls": []})}
    content = tools["compare_to_examples"].call({"doc_types": ["invoice", "receipt"]})
    labels = [b["text"] for b in content if b["type"] == "text"]
    assert labels == ["Example (invoice):"] * 2 + ["Example (receipt):"] * 2
    assert sum(b["type"] == "image" for b in content) == 4


def test_get_page_crops_and_rotates(gray_page):
    import base64
    import io

    from PIL import Image

    tools = {t.name: t for t in make_tools(gray_page, [], {"tool_calls": []})}
    block = tools["get_page"].call({"region": "top", "rotate": 90})[0]
    img = Image.open(io.BytesIO(base64.b64decode(block["source"]["data"])))
    assert img.size == (400, 760)  # top 40% of a 760x1000 page, turned on its side


def test_build_request_has_turn_limit_and_fallbacks(gray_page):
    req = build_request(gray_page, FIRST)
    assert req["max_iterations"] == MAX_TURNS and req["fallbacks"] == "default"
