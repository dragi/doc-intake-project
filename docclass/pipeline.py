"""The intake pipeline: classify, escalate the unsure ones, then extract fields.

    document ──▶ classify ──▶ confidence ≥ threshold? ──yes──────────────────▶ extract ──▶ "auto"
                                      │no
                                      ▼
                             escalation agent ──▶ resolved? ──yes──▶ extract ──▶ "escalated"
                                                      │no
                                                      ▼
                                               "needs_review"

A document the agent can't settle (flagged, or still below the threshold) goes to the
review queue with the agent's best guess and notes; it isn't extracted, so no money is
spent extracting fields for what may be the wrong type.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import anthropic

from docclass import classifier, escalation, extraction
from docclass.llm import ModelCallError
from docclass.taxonomy import DocType

# Placeholder until `docclass threshold` picks one from a dev-set run.
DEFAULT_THRESHOLD = 0.85


@dataclass
class PipelineResult:
    path: str
    status: str  # "auto", "escalated", "needs_review" or "error"
    doc_type: DocType | None = None
    confidence: float | None = None
    reasoning: str | None = None
    fields: dict | None = None
    review_reason: str | None = None  # why a person needs to look, for needs_review
    error: str | None = None
    cost_usd: float = 0.0
    steps: list[dict] = field(default_factory=list)  # per-step model, tokens, latency, cost

    def to_dict(self) -> dict:
        d = asdict(self)
        d["doc_type"] = self.doc_type.value if self.doc_type else None
        return d


def _step(name: str, call) -> dict:
    keys = ("model", "input_tokens", "output_tokens", "cache_read_tokens", "latency_s", "cost_usd")
    return {"step": name, **{k: getattr(call, k) for k in keys}}


def _escalation_step(e: escalation.Escalation) -> dict:
    return {
        "step": "escalate",
        "model": e.models[-1] if e.models else None,
        "input_tokens": e.input_tokens,
        "output_tokens": e.output_tokens,
        "cache_read_tokens": e.cache_read_tokens,
        "cost_usd": e.cost_usd,
        "turns": e.turns,
        "tool_calls": e.tool_calls,
        "flagged": e.flagged,
        "flag_reason": e.flag_reason,
        "verdict": e.verdict.model_dump(mode="json") if e.verdict else None,
        "error": e.error,
    }


def _review_reason(e: escalation.Escalation, threshold: float) -> str:
    if e.error:
        return f"escalation failed: {e.error}"
    if e.flagged:
        return e.flag_reason or "flagged by the escalation agent"
    return f"agent confidence {e.verdict.confidence:.2f} is below {threshold:.2f}"


def record_classification(result: PipelineResult, first, stats) -> None:
    """Fill in the first pass's answer and its cost."""
    # The first pass's own answer is kept on the step: the agent may change the label later.
    result.steps.append(
        {
            **_step("classify", stats),
            "label": first.label.value,
            "confidence": first.confidence,
            "reasoning": first.reasoning,
        }
    )
    result.cost_usd += stats.cost_usd or 0.0
    result.doc_type = first.label
    result.confidence = first.confidence
    result.reasoning = first.reasoning


def route(
    client: anthropic.Anthropic,
    result: PipelineResult,
    first,
    *,
    threshold: float,
    escalate: bool,
    agent_model: str,
    examples: list | None,
) -> bool:
    """Decide what happens after classification. Returns True if fields should be extracted.

    Confident documents go straight to extraction ("auto"). Unsure ones go to the agent
    if escalation is on; whatever it can't settle ends at "needs_review".
    """
    if first.confidence >= threshold:
        result.status = "auto"
        return True
    if not escalate:
        result.status = "needs_review"
        result.review_reason = f"confidence {first.confidence:.2f} is below {threshold:.2f}"
        return False
    e = escalation.escalate(client, result.path, first, model=agent_model, examples=examples)
    result.steps.append(_escalation_step(e))
    result.cost_usd += e.cost_usd
    if e.verdict is not None:
        result.doc_type = e.verdict.label
        result.confidence = e.verdict.confidence
        result.reasoning = e.verdict.reasoning
    if not escalation.resolved(e, threshold):
        result.status = "needs_review"
        result.review_reason = _review_reason(e, threshold)
        return False
    result.status = "escalated"
    return True


def record_extraction(result: PipelineResult, x) -> None:
    result.steps.append(_step("extract", x))
    result.cost_usd += x.cost_usd or 0.0
    result.fields = x.fields.model_dump(mode="json")


def process(
    client: anthropic.Anthropic,
    path: str,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    model: str = classifier.DEFAULT_MODEL,
    fewshot: list | None = None,
    escalate: bool = True,
    agent_model: str = escalation.DEFAULT_MODEL,
    examples: list | None = None,  # the agent's reference pages; default: the fewshot split
    on_step: Callable[[PipelineResult], None] | None = None,  # called after each model step
) -> PipelineResult:
    result = PipelineResult(path=path, status="error")

    def stepped() -> None:
        if on_step:
            on_step(result)

    try:
        c = classifier.classify(
            client, path, model=model, fewshot=fewshot if fewshot is not None else []
        )
        record_classification(result, c.result, c)
        stepped()
        go = route(
            client, result, c.result, threshold=threshold, escalate=escalate,
            agent_model=agent_model, examples=examples,
        )  # fmt: skip
        if len(result.steps) > 1:
            stepped()
        if go:
            x = extraction.extract(client, path, result.doc_type, model=model)
            record_extraction(result, x)
            stepped()
    except (ModelCallError, anthropic.APIError) as err:
        result.status = "error"
        result.error = str(err)
    return result
