"""Classify a document image with one Claude call.

Request layout, ordered for prompt caching (the cache is a prefix match):

    system:   instructions + taxonomy                      \
    user:     few-shot examples (label + image) ...         > identical on every call,
              [cache breakpoint on the last example]       /  cached after the first
              the document to classify + instruction       <- changes every call

The model answers through structured outputs, so the response always parses into
ClassificationResult.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import anthropic

from docclass.data import load_manifest
from docclass.images import DEFAULT_MAX_EDGE, image_block
from docclass.pricing import cost_usd
from docclass.schemas import ClassificationResult, DocumentRecord
from docclass.taxonomy import DocType, taxonomy_prompt

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "low"
FEWSHOT_MAX_EDGE = 1024  # examples only need to show layout, so they're sent smaller

# Bump when the prompt changes, so saved results can be traced to the prompt that made them.
PROMPT_VERSION = "v1"

# Models that accept server-side refusal fallbacks. Haiku 5.5 has none.
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM_PROMPT = f"""\
You classify scanned documents arriving in a company's back-office intake queue, so each \
one can be routed to the right team.

Document types:
{taxonomy_prompt()}

How to decide:
- Judge by layout and purpose, not isolated words. Invoices, receipts and budgets all \
show amounts: an invoice asks for payment, a receipt proves a payment was made, and a \
budget plans or reports spending without billing anyone.
- Memos, emails and letters are all correspondence; tell them apart by the header block \
(TO/FROM/SUBJECT, email headers, or letterhead with salutation and signature).
- Scans may be rotated, faded, cropped, stamped or annotated by hand. Classify the \
underlying document.
- Use "other" only when none of the listed types fits.

Confidence is your probability that the label is correct. Go below 0.7 when two types \
are plausible or the scan is hard to read, and keep 0.95 and above for documents that \
are unambiguous. Documents below a confidence threshold are sent for a second look, so \
an honest low score is more useful than a confident guess.\
"""

INSTRUCTION = "Classify this document."


class ClassificationError(Exception):
    """The model returned no usable classification (refusal or truncated output)."""


@dataclass
class Classification:
    """A classification plus what it cost to get."""

    result: ClassificationResult
    model: str  # the model that actually answered (differs if a fallback ran)
    input_tokens: int
    output_tokens: int
    cache_write_tokens: int
    cache_read_tokens: int
    latency_s: float
    cost_usd: float | None
    prompt_version: str = PROMPT_VERSION
    request_id: str | None = None
    extra: dict = field(default_factory=dict)


def select_fewshot(per_type: int, pool: Sequence[DocumentRecord] | None = None) -> list:
    """The first per_type examples of each type from the fewshot split, in type order."""
    if per_type <= 0:
        return []
    pool = pool if pool is not None else load_manifest("fewshot")
    out: list[DocumentRecord] = []
    for doc_type in DocType:
        matches = sorted((r for r in pool if r.label == doc_type), key=lambda r: r.id)
        out.extend(matches[:per_type])
    return out


def build_request(
    image_path: str,
    *,
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
    fewshot: Sequence[DocumentRecord] = (),
    max_edge: int = DEFAULT_MAX_EDGE,
) -> dict:
    """Keyword arguments for client.beta.messages.parse()."""
    content: list[dict] = []
    if fewshot:
        content.append({"type": "text", "text": "Labeled examples of each document type:"})
        for ex in fewshot:
            content.append({"type": "text", "text": f"Example ({ex.label.value}):"})
            content.append(image_block(ex.path, FEWSHOT_MAX_EDGE))
        content[-1] = {**content[-1], "cache_control": {"type": "ephemeral"}}
        content.append({"type": "text", "text": "Now the document to classify:"})
    content.append(image_block(image_path, max_edge))
    content.append({"type": "text", "text": INSTRUCTION})

    request: dict = {
        "model": model,
        "max_tokens": 4096,  # room for adaptive thinking; the JSON itself is short
        # The breakpoint here caches the system prompt when there are no examples.
        "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": content}],
        "output_format": ClassificationResult,
        "output_config": {"effort": effort},
    }
    if model in FALLBACK_MODELS:
        request["betas"] = [FALLBACK_BETA]
        request["fallbacks"] = "default"
    return request


def classify(
    client: anthropic.Anthropic,
    image_path: str,
    *,
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
    fewshot: Sequence[DocumentRecord] = (),
    max_edge: int = DEFAULT_MAX_EDGE,
) -> Classification:
    request = build_request(
        image_path, model=model, effort=effort, fewshot=fewshot, max_edge=max_edge
    )
    start = time.perf_counter()
    response = client.beta.messages.parse(**request)
    latency = time.perf_counter() - start

    if response.stop_reason == "refusal":
        category = getattr(response.stop_details, "category", None)
        raise ClassificationError(f"model declined to classify (category: {category})")
    if response.stop_reason == "max_tokens":
        raise ClassificationError("output was cut off at max_tokens")
    if response.parsed_output is None:
        raise ClassificationError(f"no parsed output (stop_reason={response.stop_reason})")

    usage = response.usage
    served_by = response.model
    cache_write = usage.cache_creation_input_tokens or 0
    cache_read = usage.cache_read_input_tokens or 0
    return Classification(
        result=response.parsed_output,
        model=served_by,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_write_tokens=cache_write,
        cache_read_tokens=cache_read,
        latency_s=latency,
        cost_usd=cost_usd(
            served_by, usage.input_tokens, usage.output_tokens, cache_write, cache_read
        ),
        request_id=getattr(response, "_request_id", None),
    )
