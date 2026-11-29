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
    }


def _review_reason(e: escalation.Escalation, threshold: float) -> str:
    if e.error:
        return f"escalation failed: {e.error}"
    if e.flagged:
        return e.flag_reason or "flagged by the escalation agent"
    return f"agent confidence {e.verdict.confidence:.2f} is below {threshold:.2f}"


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
) -> PipelineResult:
    result = PipelineResult(path=path, status="error")
    try:
        c = classifier.classify(
            client, path, model=model, fewshot=fewshot if fewshot is not None else []
        )
        result.steps.append(_step("classify", c))
        result.cost_usd += c.cost_usd or 0.0
        result.doc_type = c.result.label
        result.confidence = c.result.confidence
        result.reasoning = c.result.reasoning
        status = "auto"

        if c.result.confidence < threshold:
            if not escalate:
                result.status = "needs_review"
                result.review_reason = (
                    f"confidence {c.result.confidence:.2f} is below {threshold:.2f}"
                )
                return result
            e = escalation.escalate(client, path, c.result, model=agent_model, examples=examples)
            result.steps.append(_escalation_step(e))
            result.cost_usd += e.cost_usd
            if e.verdict is not None:
                result.doc_type = e.verdict.label
                result.confidence = e.verdict.confidence
                result.reasoning = e.verdict.reasoning
            if not escalation.resolved(e, threshold):
                result.status = "needs_review"
                result.review_reason = _review_reason(e, threshold)
                return result
            status = "escalated"

        x = extraction.extract(client, path, result.doc_type, model=model)
        result.steps.append(_step("extract", x))
        result.cost_usd += x.cost_usd or 0.0
        result.fields = x.fields.model_dump(mode="json")
        result.status = status
    except (ModelCallError, anthropic.APIError) as err:
        result.error = str(err)
    return result
