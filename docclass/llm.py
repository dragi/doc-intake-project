"""One structured-output Claude call, with the checks and accounting every call needs."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import anthropic

from docclass.pricing import cost_usd

# Models that accept server-side refusal fallbacks. Haiku 5.5 has none.
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ModelCallError(Exception):
    """The model returned no usable output (refusal or truncated output)."""


@dataclass
class CallStats:
    model: str  # the model that actually answered (differs if a fallback ran)
    input_tokens: int
    output_tokens: int
    cache_write_tokens: int
    cache_read_tokens: int
    latency_s: float
    cost_usd: float | None
    request_id: str | None = None


def with_fallback(request: dict) -> dict:
    """Add server-side refusal fallbacks when the model supports them."""
    if request["model"] in FALLBACK_MODELS:
        return {**request, "betas": [FALLBACK_BETA], "fallbacks": "default"}
    return request


def parse_call(client: anthropic.Anthropic, request: dict) -> tuple[Any, CallStats]:
    """Send a client.beta.messages.parse() request; return (parsed output, stats)."""
    start = time.perf_counter()
    response = client.beta.messages.parse(**request)
    latency = time.perf_counter() - start

    if response.stop_reason == "refusal":
        category = getattr(response.stop_details, "category", None)
        raise ModelCallError(f"model declined the request (category: {category})")
    if response.stop_reason == "max_tokens":
        raise ModelCallError("output was cut off at max_tokens")
    if response.parsed_output is None:
        raise ModelCallError(f"no parsed output (stop_reason={response.stop_reason})")

    usage = response.usage
    cache_write = usage.cache_creation_input_tokens or 0
    cache_read = usage.cache_read_input_tokens or 0
    stats = CallStats(
        model=response.model,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_write_tokens=cache_write,
        cache_read_tokens=cache_read,
        latency_s=latency,
        cost_usd=cost_usd(
            response.model, usage.input_tokens, usage.output_tokens, cache_write, cache_read
        ),
        request_id=getattr(response, "_request_id", None),
    )
    return response.parsed_output, stats
