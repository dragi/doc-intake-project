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
            self.batches: dict[str, dict] = {}  # id -> {"requests", "ended", "results"}
            transport = httpx.MockTransport(self._handle)
            self.client = anthropic.Anthropic(
                api_key="test-key", http_client=httpx.Client(transport=transport), max_retries=0
            )

        def script(self, responses: list[dict | int]) -> None:
            """Return these in order: a message dict, or an int HTTP error status."""
            self.queue = list(responses)

        def finish_batch(self, batch_id: str, answer) -> None:
            """End a batch. answer(custom_id, params) returns a message dict, or a str error."""
            b = self.batches[batch_id]
            b["ended"] = True
            b["results"] = []
            for r in b["requests"]:
                out = answer(r["custom_id"], r["params"])
                if isinstance(out, str):
                    err = {
                        "type": "error",
                        "error": {"type": "invalid_request_error", "message": out},
                    }
                    result = {"type": "errored", "error": err}
                else:
                    result = {"type": "succeeded", "message": out}
                b["results"].append({"custom_id": r["custom_id"], "result": result})

        def _batch_json(self, batch_id: str) -> dict:
            b = self.batches[batch_id]
            return {
                "id": batch_id,
                "type": "message_batch",
                "processing_status": "ended" if b["ended"] else "in_progress",
                "request_counts": {
                    "processing": 0 if b["ended"] else len(b["requests"]),
                    "succeeded": len(b["requests"]) if b["ended"] else 0,
                    "errored": 0, "canceled": 0, "expired": 0,
                },  # fmt: skip
                "results_url": f"https://api.anthropic.com/v1/messages/batches/{batch_id}/results"
                if b["ended"]
                else None,
                "created_at": "2026-11-29T00:00:00Z",
                "expires_at": "2026-11-30T00:00:00Z",
                "ended_at": None, "archived_at": None, "cancel_initiated_at": None,
            }  # fmt: skip

        def _handle_batches(self, request: httpx.Request) -> httpx.Response:
            parts = request.url.path.removeprefix("/v1/messages/batches").strip("/").split("/")
            if request.method == "POST" and parts == [""]:
                batch_id = f"msgbatch_{len(self.batches)}"
                body = json.loads(request.content)
                self.batches[batch_id] = {"requests": body["requests"], "ended": False}
                return httpx.Response(200, json=self._batch_json(batch_id))
            if len(parts) == 2 and parts[1] == "results":
                lines = "".join(json.dumps(r) + "\n" for r in self.batches[parts[0]]["results"])
                return httpx.Response(200, content=lines.encode())
            return httpx.Response(200, json=self._batch_json(parts[0]))

        def _handle(self, request: httpx.Request) -> httpx.Response:
            if request.url.path.startswith("/v1/messages/batches"):
                return self._handle_batches(request)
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
