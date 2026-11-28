import pytest

from docclass.classifier import (
    ClassificationError,
    build_request,
    classify,
    select_fewshot,
)
from docclass.llm import FALLBACK_BETA
from docclass.taxonomy import DocType
from tests.conftest import message_json


def test_select_fewshot_takes_k_per_type_in_type_order(fewshot_pool):
    picked = select_fewshot(1, fewshot_pool)
    assert [r.label for r in picked] == list(DocType)
    assert select_fewshot(0, fewshot_pool) == []


def test_request_puts_cache_breakpoint_after_last_example(gray_page, fewshot_pool):
    examples = select_fewshot(2, fewshot_pool)
    content = build_request(gray_page, fewshot=examples)["messages"][0]["content"]

    images = [i for i, b in enumerate(content) if b["type"] == "image"]
    assert len(images) == len(examples) + 1
    marked = [i for i, b in enumerate(content) if "cache_control" in b]
    # exactly one breakpoint in the messages: on the last example image, before the target
    assert marked == [images[-2]]
    assert content[-1]["text"] == "Classify this document."


def test_zero_shot_request_has_no_message_breakpoint(gray_page):
    content = build_request(gray_page)["messages"][0]["content"]
    assert [b["type"] for b in content] == ["image", "text"]
    assert not any("cache_control" in b for b in content)


def test_fallbacks_only_for_models_that_support_them(gray_page):
    opus = build_request(gray_page, model="claude-opus-5-5")
    haiku = build_request(gray_page, model="claude-haiku-5-5")
    assert opus["fallbacks"] == "default" and opus["betas"] == [FALLBACK_BETA]
    assert "fallbacks" not in haiku and "betas" not in haiku


def test_classify_sends_schema_effort_and_fallback(fake_api, gray_page):
    c = classify(fake_api.client, gray_page, effort="low")

    body = fake_api.last_body()
    headers = fake_api.requests[-1].headers
    assert body["model"] == "claude-opus-5-5"
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"]["type"] == "json_schema"
    schema_props = body["output_config"]["format"]["schema"]["properties"]
    assert set(schema_props) == {"reasoning", "label", "confidence"}
    assert body["fallbacks"] == "default"
    assert FALLBACK_BETA in headers["anthropic-beta"]
    assert "thinking" not in body  # Opus 5.5 can't disable thinking; effort controls it

    assert c.result.label is DocType.INVOICE
    assert c.result.confidence == pytest.approx(0.93)
    assert c.cache_read_tokens == 9000
    # 1500 * $4 + 200 * $20 + 9000 * $0.20, per million tokens
    assert c.cost_usd == pytest.approx((1500 * 4 + 200 * 20 + 9000 * 0.2) / 1e6)


def test_classify_reports_the_model_that_actually_answered(fake_api, gray_page):
    fake_api.response = message_json(
        {"reasoning": "r", "label": "memo", "confidence": 0.8}, model="claude-opus-5"
    )
    assert classify(fake_api.client, gray_page).model == "claude-opus-5"


def test_refusal_raises(fake_api, gray_page):
    fake_api.response = message_json(None, stop_reason="refusal")
    with pytest.raises(ClassificationError, match="declined"):
        classify(fake_api.client, gray_page)


def test_truncated_output_raises(fake_api, gray_page):
    fake_api.response = message_json(None, stop_reason="max_tokens")
    with pytest.raises(ClassificationError, match="max_tokens"):
        classify(fake_api.client, gray_page)
