"""The escalation agent: a second, closer look at documents the classifier wasn't sure about.

The first pass sees a downscaled page once. When its confidence falls below the
threshold, this agent gets the same page plus the first pass's answer, and can use tools
to investigate before deciding:

    get_page             zoom into a region of the page, optionally rotated
    lookup_types         how to tell specific document types apart
    compare_to_examples  labeled example pages of the candidate types
    flag_for_review      hand the document to a person instead of guessing

It ends with a structured verdict (label, confidence, reasoning). A document is resolved
only if the agent didn't flag it and its confidence clears the threshold; everything
else goes to the human review queue with the agent's notes attached.

The loop runs on the SDK's tool runner, so tool calls and their results are threaded
back to the model automatically; this module only defines the tools and keeps score.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import anthropic
from anthropic import beta_tool
from pydantic import BaseModel, Field

from docclass.data import load_manifest
from docclass.images import DEFAULT_MAX_EDGE, image_block, region_block
from docclass.llm import with_fallback
from docclass.pricing import cost_usd
from docclass.schemas import ClassificationResult, DocumentRecord
from docclass.taxonomy import DESCRIPTIONS, DocType, taxonomy_prompt

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "medium"  # these are the hard cases, so it gets more thinking than the first pass
MAX_TURNS = 8  # model calls per document, including the final answer
ZOOM_MAX_EDGE = 2576
EXAMPLE_MAX_EDGE = 1024
MAX_EXAMPLES_PER_TYPE = 3
PROMPT_VERSION = "v1"

Region = Literal["full", "top", "middle", "bottom", "left", "right"]
Rotation = Literal[0, 90, 180, 270]

# How to tell apart the pairs the classifier mixes up most. Returned by lookup_types.
DISTINCTIONS: dict[frozenset[DocType], str] = {
    frozenset({DocType.INVOICE, DocType.RECEIPT}): (
        "An invoice asks for payment (amount due, payment terms, due date, remit-to address). "
        "A receipt confirms payment already made (amount paid, change, payment method, cashier "
        "or terminal ID) and is usually a narrow till printout."
    ),
    frozenset({DocType.INVOICE, DocType.BUDGET}): (
        "Both are tables of amounts. An invoice is addressed to a customer and bills them; a "
        "budget is internal, organized by category or period, often with planned vs. actual "
        "columns, and bills no one."
    ),
    frozenset({DocType.INVOICE, DocType.FORM}): (
        "A blank or partly filled order form with boxes for quantities is a form. It becomes "
        "an invoice only when it states what is owed by a specific customer."
    ),
    frozenset({DocType.MEMO, DocType.LETTER}): (
        "A memo has a TO / FROM / DATE / SUBJECT or RE: block at the top and usually no "
        "salutation or signature. A letter has letterhead or a return address, an inside "
        "address, 'Dear ...', and a signature block."
    ),
    frozenset({DocType.MEMO, DocType.EMAIL}): (
        "Emails show mail headers: addresses with @, 'Sent:', 'cc:', forwarding or reply "
        "markers, often a printer header or footer. A memo's header block has names and "
        "titles, not addresses."
    ),
    frozenset({DocType.LETTER, DocType.EMAIL}): (
        "A letter printed from email still counts as email if mail headers are visible. "
        "Letterhead and a postal inside address point to letter."
    ),
    frozenset({DocType.FORM, DocType.OTHER}): (
        "A form exists to be filled in: labeled blanks, boxes or checkboxes. A specification "
        "sheet or report with tables but no blanks is other."
    ),
    frozenset({DocType.RESUME, DocType.OTHER}): (
        "A resume is about one person's history. A biography paragraph inside a report, "
        "program or article is other."
    ),
    frozenset({DocType.BUDGET, DocType.OTHER}): (
        "Financial tables in a scientific or annual report are other unless the page itself "
        "is a budget: budget lines, fiscal periods, planned amounts."
    ),
    frozenset({DocType.MEMO, DocType.OTHER}): (
        "A cover sheet or routing slip with TO/FROM fields but no message is usually a form; "
        "a page of report text without a memo header is other."
    ),
}

SYSTEM_PROMPT = f"""\
You review scanned documents from a company's back-office intake queue that the first-pass \
classifier wasn't confident about. Your job is to settle the document type, or to send the \
document to a person when it can't be settled.

Document types:
{taxonomy_prompt()}

You have tools:
- get_page: zoom into part of the page at higher resolution, or rotate it. Headers, \
letterheads and small print are often unreadable in the overview, and they usually decide \
the type.
- lookup_types: how to tell two or three specific types apart.
- compare_to_examples: labeled example pages of candidate types, to compare layouts.
- flag_for_review: send the document to a person. Use it when the page is illegible, has \
several documents on it, or still fits two types equally well after you've looked closely.

Look before you decide: the first pass already gave its best guess from the overview, so \
repeating it without checking adds nothing. Usually one to three tool calls are enough. \
Don't call the same tool with the same input twice.

When you're done, give your verdict. Confidence is your probability that the label is \
correct; it decides whether the document is accepted automatically, so be honest. If you \
flagged the document, still give your best guess and its confidence.\
"""


class EscalationVerdict(BaseModel):
    """The agent's final answer for one document."""

    reasoning: str = Field(description="What you checked and what decided it, in 1-3 sentences.")
    label: DocType
    confidence: float = Field(ge=0, le=1)


@dataclass
class Escalation:
    """What the agent decided, how it got there and what it cost."""

    verdict: EscalationVerdict | None
    flagged: bool
    flag_reason: str | None
    tool_calls: list[dict]  # {"tool": name, "input": {...}} in call order
    turns: int
    models: list[str]  # the model that answered each turn
    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    cost_usd: float = 0.0
    error: str | None = None
    prompt_version: str = PROMPT_VERSION
    extra: dict = field(default_factory=dict)


def make_tools(path: str, examples: Sequence[DocumentRecord], session: dict) -> list:
    """The agent's tools for one document. Calls are recorded in session["tool_calls"]."""

    def record(name: str, **inputs) -> None:
        session["tool_calls"].append({"tool": name, "input": inputs})

    @beta_tool(strict=True)
    def get_page(region: Region, rotate: Rotation) -> list[dict]:
        """View part of the document at high resolution.

        Args:
            region: Which part of the page: full, top (upper 40%), middle, bottom (lower 40%), left or right half.
            rotate: Degrees to rotate clockwise, for sideways or upside-down scans. Use 0 otherwise.
        """
        record("get_page", region=region, rotate=rotate)
        return [
            region_block(path, region, rotate, ZOOM_MAX_EDGE),
            {"type": "text", "text": f"{region} of the page, rotated {rotate}°."},
        ]

    @beta_tool(strict=True)
    def lookup_types(doc_types: list[DocType]) -> str:
        """Definitions of the given document types and how to tell them apart.

        Args:
            doc_types: The two or three types you're deciding between.
        """
        record("lookup_types", doc_types=[t.value for t in doc_types])
        types = list(dict.fromkeys(DocType(t) for t in doc_types))
        lines = [f"{t.value}: {DESCRIPTIONS[t]}" for t in types]
        notes = [
            f"{' vs. '.join(sorted(t.value for t in pair))}: {text}"
            for pair, text in DISTINCTIONS.items()
            if pair <= set(types)
        ]
        if notes:
            lines += ["", "Telling them apart:", *notes]
        return "\n".join(lines)

    @beta_tool(strict=True)
    def compare_to_examples(doc_types: list[DocType]) -> list[dict]:
        """Labeled example pages of the given types, to compare against the document's layout.

        Args:
            doc_types: Up to three candidate types.
        """
        record("compare_to_examples", doc_types=[t.value for t in doc_types])
        wanted = list(dict.fromkeys(DocType(t) for t in doc_types))[:3]
        content: list[dict] = []
        for t in wanted:
            matches = sorted((r for r in examples if r.label == t), key=lambda r: r.id)
            for ex in matches[:MAX_EXAMPLES_PER_TYPE]:
                content.append({"type": "text", "text": f"Example ({t.value}):"})
                content.append(image_block(ex.path, EXAMPLE_MAX_EDGE))
        if not content:
            return [{"type": "text", "text": "No examples available for those types."}]
        return content

    @beta_tool(strict=True)
    def flag_for_review(reason: str) -> str:
        """Send this document to a person for review instead of deciding automatically.

        Args:
            reason: What makes it undecidable, for the reviewer (one sentence).
        """
        record("flag_for_review", reason=reason)
        session["flagged"] = True
        session["flag_reason"] = reason
        return "Flagged for human review. Now give your verdict with your best guess."

    return [get_page, lookup_types, compare_to_examples, flag_for_review]


def first_pass_text(first: ClassificationResult) -> str:
    return (
        f'First-pass classifier: "{first.label.value}" with confidence {first.confidence:.2f}.\n'
        f"Its reasoning: {first.reasoning}\n\n"
        "Take a closer look and decide the document type."
    )


def build_request(
    path: str,
    first: ClassificationResult,
    *,
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
    max_edge: int = DEFAULT_MAX_EDGE,
) -> dict:
    """Keyword arguments for client.beta.messages.tool_runner(), minus the tools."""
    request = {
        "model": model,
        "max_tokens": 8192,
        # Explicit breakpoint: tools + system are the same for every document.
        "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        # Automatic breakpoint on the growing conversation, so each turn reads the last from cache.
        "cache_control": {"type": "ephemeral"},
        "messages": [
            {
                "role": "user",
                "content": [
                    image_block(path, max_edge),
                    {"type": "text", "text": first_pass_text(first)},
                ],
            }
        ],
        "output_format": EscalationVerdict,
        "output_config": {"effort": effort},
        "max_iterations": MAX_TURNS,
    }
    return with_fallback(request)


def escalate(
    client: anthropic.Anthropic,
    path: str,
    first: ClassificationResult,
    *,
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
    examples: Sequence[DocumentRecord] | None = None,
) -> Escalation:
    """Run the agent on one document. API errors propagate; model-side failures don't."""
    examples = examples if examples is not None else load_manifest("fewshot")
    session: dict = {"tool_calls": [], "flagged": False, "flag_reason": None}
    tools = make_tools(path, examples, session)
    request = build_request(path, first, model=model, effort=effort)
    runner = client.beta.messages.tool_runner(tools=tools, **request)

    result = Escalation(
        verdict=None, flagged=False, flag_reason=None, tool_calls=session["tool_calls"],
        turns=0, models=[],
    )  # fmt: skip
    last = None
    for message in runner:
        last = message
        result.turns += 1
        result.models.append(message.model)
        u = message.usage
        write, read = u.cache_creation_input_tokens or 0, u.cache_read_input_tokens or 0
        result.input_tokens += u.input_tokens
        result.output_tokens += u.output_tokens
        result.cache_write_tokens += write
        result.cache_read_tokens += read
        result.cost_usd += (
            cost_usd(message.model, u.input_tokens, u.output_tokens, write, read) or 0.0
        )

    result.flagged = session["flagged"]
    result.flag_reason = session["flag_reason"]
    if last is None:
        result.error = "the agent returned nothing"
    elif last.stop_reason == "refusal":
        category = getattr(last.stop_details, "category", None)
        result.error = f"model declined the request (category: {category})"
    elif last.stop_reason == "max_tokens":
        result.error = "output was cut off at max_tokens"
    elif last.stop_reason == "tool_use":
        result.error = f"no verdict after {MAX_TURNS} turns"
    else:
        result.verdict = last.parsed_output
        if result.verdict is None:
            result.error = f"no parsed verdict (stop_reason={last.stop_reason})"
    return result


def resolved(e: Escalation, threshold: float) -> bool:
    """Whether the agent settled the document well enough to skip human review."""
    return (
        e.error is None
        and not e.flagged
        and e.verdict is not None
        and e.verdict.confidence >= threshold
    )
