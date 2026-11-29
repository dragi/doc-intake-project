import json

import anthropic
import httpx2 as httpx  # the SDK is built on httpx2
import pytest
from PIL import Image

from docclass.schemas import DocumentRecord
from docclass.taxonomy import DocType


@pytest.fixture
def gray_page(tmp_path):
    path = tmp_path / "page.png"
    Image.new("L", (760, 1000), color=255).save(path)
    return str(path)


@pytest.fixture
def big_color_photo(tmp_path):
    path = tmp_path / "receipt.png"
    Image.new("RGB", (2000, 4000), color=(250, 250, 240)).save(path)
    return str(path)


@pytest.fixture
def fewshot_pool(tmp_path):
    """Two examples of every type, each with its own small image."""
    records = []
    for doc_type in DocType:
        for i in range(2):
            path = tmp_path / f"{doc_type.value}-{i}.png"
            Image.new("L", (300, 400), color=200).save(path)
            records.append(
                DocumentRecord(
                    id=f"{doc_type.value}-{i}",
                    split="fewshot",
                    label=doc_type,
                    source="rvl_cdip",
                    source_label=doc_type.value,
                    path=str(path),
                )
            )
    return records


def message_json(payload: dict | None, *, stop_reason="end_turn", model="claude-opus-5-5"):
    content = [{"type": "text", "text": json.dumps(payload)}] if payload is not None else []
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 1500,
            "output_tokens": 200,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 9000,
        },
    }


@pytest.fixture
def fake_api():
    """A real Anthropic client whose HTTP layer returns a canned response.

    Set fake_api.response (returned every time) or call fake_api.script([...]) to return
    responses in order; inspect fake_api.requests afterwards.
    """

    class FakeAPI:
        def __init__(self):
            self.requests: list[httpx.Request] = []
            self.response: dict = message_json(
                {"reasoning": "Bill with amount due.", "label": "invoice", "confidence": 0.93}
            )
            self.queue: list[dict | int] | None = None
            transport = httpx.MockTransport(self._handle)
            self.client = anthropic.Anthropic(
                api_key="test-key", http_client=httpx.Client(transport=transport), max_retries=0
            )

        def script(self, responses: list[dict | int]) -> None:
            """Return these in order: a message dict, or an int HTTP error status."""
            self.queue = list(responses)

        def _handle(self, request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            if self.queue is None:
                return httpx.Response(200, json=self.response)
            nxt = self.queue.pop(0)
            if isinstance(nxt, int):
                error = {"type": "error", "error": {"type": "api_error", "message": "boom"}}
                return httpx.Response(nxt, json=error)
            return httpx.Response(200, json=nxt)

        def last_body(self) -> dict:
            return json.loads(self.requests[-1].content)

    return FakeAPI()


def tool_use_json(*calls: tuple[str, dict], model="claude-opus-5-5"):
    """An assistant turn that calls tools: each call is (tool name, input)."""
    msg = message_json(None, stop_reason="tool_use", model=model)
    msg["content"] = [
        {"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": inputs}
        for i, (name, inputs) in enumerate(calls)
    ]
    return msg
