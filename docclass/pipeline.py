"""The intake pipeline: classify, then extract fields for the predicted type.

    document ──▶ classify ──▶ confidence ≥ threshold? ──yes──▶ extract ──▶ status "auto"
                                      │no
                                      ▼
                               status "needs_review"

Low-confidence documents stop at needs_review for now; the escalation agent picks
them up in the next milestone.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import anthropic

from docclass import classifier, extraction
from docclass.llm import ModelCallError
from docclass.taxonomy import DocType

# Placeholder until the dev-set auto-accept curve sets it (see docclass eval).
DEFAULT_THRESHOLD = 0.85


@dataclass
class PipelineResult:
    path: str
    status: str  # "auto", "needs_review" or "error"
    doc_type: DocType | None = None
    confidence: float | None = None
    reasoning: str | None = None
    fields: dict | None = None
    error: str | None = None
    cost_usd: float = 0.0
    steps: list[dict] = field(default_factory=list)  # per-call model, tokens, latency, cost

    def to_dict(self) -> dict:
        d = asdict(self)
        d["doc_type"] = self.doc_type.value if self.doc_type else None
        return d


def _step(name: str, call) -> dict:
    keys = ("model", "input_tokens", "output_tokens", "cache_read_tokens", "latency_s", "cost_usd")
    return {"step": name, **{k: getattr(call, k) for k in keys}}


def process(
    client: anthropic.Anthropic,
    path: str,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    model: str = classifier.DEFAULT_MODEL,
    fewshot: list | None = None,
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

        if c.result.confidence < threshold:
            result.status = "needs_review"
            return result

        e = extraction.extract(client, path, c.result.label, model=model)
        result.steps.append(_step("extract", e))
        result.cost_usd += e.cost_usd or 0.0
        result.fields = e.fields.model_dump(mode="json")
        result.status = "auto"
    except (ModelCallError, anthropic.APIError) as err:
        result.error = str(err)
    return result
