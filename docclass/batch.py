"""Process the intake queue through the Message Batches API at half the price.

Batches are asynchronous (most finish within an hour, at most 24 hours), so a batch run
is two commands rather than one call:

    docclass batch submit   classification requests for every pending document
    docclass batch collect  for each finished batch: store the answers, run the
                            escalation agent on unsure documents, and submit an
                            extraction batch for the ones that are settled

Run collect again later to pick up the extraction batch.

Two parts of the pipeline don't go through batches:
- The escalation agent is a multi-turn tool loop, and a batch request is a single turn,
  so unsure documents are escalated with normal (full-price) calls during collect.
  They're the minority by design.
- Refusal fallbacks aren't accepted by the Batches API, so batch requests go without
  them. A refused document ends up as an error and is retried on the next run.

Structured outputs work in batches, but the SDK's parse() helper doesn't, so requests
carry the JSON schema in output_config.format and answers are validated here against
the same Pydantic models.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import anthropic
import pydantic
from pydantic import BaseModel

from docclass import classifier, escalation, extraction, pipeline
from docclass.llm import CallStats, ModelCallError
from docclass.pricing import cost_usd
from docclass.schemas import ClassificationResult
from docclass.store import Store
from docclass.taxonomy import DocType

# The API allows 256 MB per batch. Few-shot images repeat in every classification
# request, so a large queue can pass that; split well below it.
MAX_BATCH_BYTES = 200 * 1024 * 1024
MAX_BATCH_REQUESTS = 100_000


def to_batch_params(request: dict) -> dict:
    """Turn parse() keyword arguments into plain Messages API params a batch accepts."""
    params = {k: v for k, v in request.items() if k not in ("betas", "fallbacks", "output_format")}
    schema = anthropic.transform_schema(request["output_format"].model_json_schema())
    params["output_config"] = {
        **request.get("output_config", {}),
        "format": {"type": "json_schema", "schema": schema},
    }
    return params


def parse_message(message, model_cls: type[BaseModel]) -> tuple[BaseModel, CallStats]:
    """Validate a batch answer against its schema and price it at the batch rate."""
    if message.stop_reason == "refusal":
        category = getattr(getattr(message, "stop_details", None), "category", None)
        raise ModelCallError(f"model declined the request (category: {category})")
    if message.stop_reason == "max_tokens":
        raise ModelCallError("output was cut off at max_tokens")
    text = next((b.text for b in message.content if b.type == "text"), None)
    if text is None:
        raise ModelCallError(f"no text in the answer (stop_reason={message.stop_reason})")
    try:
        parsed = model_cls.model_validate_json(text)
    except pydantic.ValidationError as err:
        raise ModelCallError(f"answer didn't match the schema: {err.errors()[0]['msg']}") from err
    u = message.usage
    write, read = u.cache_creation_input_tokens or 0, u.cache_read_input_tokens or 0
    stats = CallStats(
        model=message.model,
        input_tokens=u.input_tokens,
        output_tokens=u.output_tokens,
        cache_write_tokens=write,
        cache_read_tokens=read,
        latency_s=None,
        cost_usd=cost_usd(message.model, u.input_tokens, u.output_tokens, write, read, batch=True),
        request_id=None,
    )
    return parsed, stats


def _chunks(requests: list[dict]) -> list[list[dict]]:
    out: list[list[dict]] = [[]]
    size = 0
    for r in requests:
        n = len(json.dumps(r))
        if out[-1] and (size + n > MAX_BATCH_BYTES or len(out[-1]) >= MAX_BATCH_REQUESTS):
            out.append([])
            size = 0
        out[-1].append(r)
        size += n
    return [c for c in out if c]


def _submit(
    client: anthropic.Anthropic, store: Store, kind: str, requests: list[dict]
) -> list[str]:
    ids = []
    for chunk in _chunks(requests):
        batch = client.messages.batches.create(requests=chunk)
        store.add_batch(batch.id, kind, [int(r["custom_id"].split("-")[1]) for r in chunk])
        ids.append(batch.id)
    return ids


def submit_classify(
    client: anthropic.Anthropic,
    store: Store,
    docs: Sequence[dict],
    *,
    model: str = classifier.DEFAULT_MODEL,
    effort: str = classifier.DEFAULT_EFFORT,
    fewshot: Sequence = (),
) -> list[str]:
    """Submit one classification request per document. Returns the batch ids."""
    requests = [
        {
            "custom_id": f"classify-{d['id']}",
            "params": to_batch_params(
                classifier.build_request(d["path"], model=model, effort=effort, fewshot=fewshot)
            ),
        }
        for d in docs
    ]
    return _submit(client, store, "classify", requests) if requests else []


def submit_extract(
    client: anthropic.Anthropic,
    store: Store,
    items: Sequence[tuple[int, str, DocType]],
    *,
    model: str = extraction.DEFAULT_MODEL,
) -> list[str]:
    """Submit one extraction request per (document id, path, type)."""
    requests = [
        {
            "custom_id": f"extract-{doc_id}",
            "params": to_batch_params(extraction.build_request(path, doc_type, model=model)),
        }
        for doc_id, path, doc_type in items
    ]
    return _submit(client, store, "extract", requests) if requests else []


def _failed(store: Store, doc_id: int, message: str) -> None:
    result = store.load_result(doc_id)
    result.status, result.error = "error", message
    store.save_result(doc_id, result, [])


def collect(
    client: anthropic.Anthropic,
    store: Store,
    *,
    threshold: float = pipeline.DEFAULT_THRESHOLD,
    escalate: bool = True,
    agent_model: str = escalation.DEFAULT_MODEL,
    extract_model: str = extraction.DEFAULT_MODEL,
    examples: list | None = None,
    workers: int = 4,
) -> dict:
    """Collect every finished batch. Returns counts of what happened."""
    counts = {"waiting": 0, "collected": 0, "to_extract": 0, "needs_review": 0, "errors": 0}
    to_extract: list[tuple[int, str, DocType]] = []
    lock = threading.Lock()

    def count(key: str) -> None:
        with lock:
            counts[key] += 1

    def on_classified(doc_id: int, message) -> None:
        result = store.load_result(doc_id)
        result.steps, result.error, result.review_reason = [], None, None
        try:
            first, stats = parse_message(message, ClassificationResult)
            pipeline.record_classification(result, first, stats)
            result.steps[-1]["batch"] = True
            go = pipeline.route(
                client, result, first, threshold=threshold, escalate=escalate,
                agent_model=agent_model, examples=examples,
            )  # fmt: skip
        except (ModelCallError, anthropic.APIError) as err:
            result.status, result.error = "error", str(err)
            store.save_result(doc_id, result)
            count("errors")
            return
        if go:
            store.save_result(doc_id, result, route=result.status)
            with lock:
                to_extract.append((doc_id, result.path, result.doc_type))
        else:
            store.save_result(doc_id, result)
            count("needs_review")

    def on_extracted(doc_id: int, message) -> None:
        result = store.load_result(doc_id)
        route = store.get(doc_id)["route"]
        try:
            fields, stats = parse_message(message, extraction.SCHEMAS[result.doc_type])
        except ModelCallError as err:
            _failed(store, doc_id, str(err))
            count("errors")
            return
        x = extraction.Extraction(doc_type=result.doc_type, fields=fields, **asdict(stats))
        result.steps = []
        pipeline.record_extraction(result, x)
        result.steps[-1]["batch"] = True
        result.status, result.error = route, None
        store.save_result(doc_id, result)

    for b in store.open_batches():
        info = client.messages.batches.retrieve(b["id"])
        if info.processing_status != "ended":
            counts["waiting"] += 1
            continue
        handler = on_classified if b["kind"] == "classify" else on_extracted
        jobs = []
        for item in client.messages.batches.results(b["id"]):
            doc_id = int(item.custom_id.split("-")[1])
            if item.result.type == "succeeded":
                jobs.append((doc_id, item.result.message))
            else:
                detail = getattr(getattr(item.result, "error", None), "error", None)
                reason = getattr(detail, "message", None) or item.result.type
                _failed(store, doc_id, f"batch request {item.result.type}: {reason}")
                counts["errors"] += 1
        # Classification answers may start escalations, which are slow live calls.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for f in [pool.submit(handler, doc_id, msg) for doc_id, msg in jobs]:
                f.result()
        store.close_batch(b["id"])
        counts["collected"] += 1

    if to_extract:
        try:
            submit_extract(client, store, to_extract, model=extract_model)
        except anthropic.APIError as err:
            # Not left as "auto" without fields: they're retried from the start next run.
            for doc_id, _, _ in to_extract:
                _failed(store, doc_id, f"extraction batch could not be submitted: {err}")
            counts["errors"] += len(to_extract)
        else:
            counts["to_extract"] = len(to_extract)
    return counts


def wait(client: anthropic.Anthropic, store: Store, *, poll_s: int = 60, log=print) -> None:
    """Block until every open batch has ended."""
    while True:
        pending = [
            b
            for b in store.open_batches()
            if client.messages.batches.retrieve(b["id"]).processing_status != "ended"
        ]
        if not pending:
            return
        log(f"{len(pending)} batch(es) still processing; checking again in {poll_s}s")
        time.sleep(poll_s)
