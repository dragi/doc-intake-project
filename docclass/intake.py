"""Run the stored intake queue through the pipeline with normal (live) API calls.

The batch path (docclass.batch) does the same work at half the price but takes up to a
day; this one returns as soon as the calls do.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed

import anthropic

from docclass import classifier, escalation, extraction, pipeline
from docclass.llm import ModelCallError
from docclass.store import Store
from docclass.taxonomy import DocType

ROUTED = ("auto", "escalated")


def process_document(
    client: anthropic.Anthropic, store: Store, doc: dict, **options
) -> pipeline.PipelineResult:
    """Run one stored document through the pipeline and save the result."""
    r = pipeline.process(client, doc["path"], **options)
    r.cost_usd += doc["cost_usd"]  # keep what earlier failed attempts cost
    store.save_result(doc["id"], r, route=r.status if r.status in ROUTED else None)
    return r


def run(
    client: anthropic.Anthropic,
    store: Store,
    *,
    threshold: float = pipeline.DEFAULT_THRESHOLD,
    model: str = classifier.DEFAULT_MODEL,
    fewshot: list | None = None,
    escalate: bool = True,
    agent_model: str = escalation.DEFAULT_MODEL,
    examples: list | None = None,
    workers: int = 4,
    on_result: Callable[[int, pipeline.PipelineResult], None] | None = None,
) -> list[tuple[int, pipeline.PipelineResult]]:
    """Process every pending (or previously failed) document and store the results."""
    docs = store.to_process()

    def one(doc: dict) -> tuple[int, pipeline.PipelineResult]:
        r = process_document(
            client, store, doc, threshold=threshold, model=model, fewshot=fewshot,
            escalate=escalate, agent_model=agent_model, examples=examples,
        )  # fmt: skip
        if on_result:
            on_result(doc["id"], r)
        return doc["id"], r

    if not docs:
        return []
    out = [one(docs[0])]  # alone first, so it writes the prompt cache for the rest
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(one, d) for d in docs[1:]]):
            out.append(f.result())
    return out


def review(
    client: anthropic.Anthropic | None,
    store: Store,
    doc_id: int,
    label: DocType,
    *,
    note: str | None = None,
    reviewer: str | None = None,
    extract: bool = True,
    model: str = extraction.DEFAULT_MODEL,
) -> dict:
    """Record a reviewer's label, then extract the document's fields for that type.

    Extraction is skipped when fields for this type already exist (the reviewer agreed
    with the pipeline), when extract is False, or when there's no client.
    """
    store.review(doc_id, label, note=note, reviewer=reviewer)
    doc = store.get(doc_id)
    if extract and client is not None and doc["fields"] is None:
        result = store.load_result(doc_id)
        try:
            x = extraction.extract(client, doc["path"], label, model=model)
        except (ModelCallError, anthropic.APIError) as err:
            result.error = f"extraction after review failed: {err}"
            store.save_result(doc_id, result, [])
        else:
            pipeline.record_extraction(result, x)
            store.save_result(doc_id, result)
        doc = store.get(doc_id)
    return doc
