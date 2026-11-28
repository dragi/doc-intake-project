"""Pull structured fields out of a document once its type is known.

One Pydantic schema per document type. Every field is required but nullable, so the
model has to consider each one and return an explicit null when it isn't on the page,
instead of silently leaving fields out.

Class docstrings and Field descriptions are sent to the model as part of the schema,
so they are written as instructions to it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date

import anthropic
from pydantic import BaseModel, Field

from docclass.images import image_block
from docclass.llm import parse_call, with_fallback
from docclass.taxonomy import DocType

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "low"
# Extraction reads small print (totals, dates, invoice numbers), so it gets the full
# resolution current models accept instead of the 1568 px used for classification.
EXTRACT_MAX_EDGE = 2576
PROMPT_VERSION = "v1"

Text = str | None
Amount = float | None
Day = date | None


class LineItem(BaseModel):
    description: str
    quantity: Amount
    unit_price: Amount
    amount: Amount = Field(description="Line total")


class Invoice(BaseModel):
    """Fields of an invoice (a bill requesting payment)."""

    vendor_name: Text = Field(description="Business issuing the invoice")
    vendor_address: Text
    customer_name: Text = Field(description="Who is billed")
    invoice_number: Text
    invoice_date: Day
    due_date: Day
    currency: Text = Field(description="ISO 4217 code if it can be determined, else null")
    subtotal: Amount
    tax: Amount
    total_due: Amount = Field(description="Final amount due")
    line_items: list[LineItem]


class Receipt(BaseModel):
    """Fields of a point-of-sale receipt."""

    company: Text = Field(description="Business name exactly as printed at the top")
    address: Text = Field(description="Full business address as printed, lines joined by spaces")
    date: Day = Field(description="Purchase date")
    time: Text = Field(description="Purchase time as HH:MM (24-hour)")
    total: Amount = Field(
        description="Final amount paid, after tax and rounding adjustment. Not the subtotal."
    )
    payment_method: Text
    items: list[LineItem]


class FormField(BaseModel):
    label: str
    value: Text = Field(description="Filled-in value, or null if left blank")


class Form(BaseModel):
    """Fields of a form with labeled boxes or blanks."""

    title: Text
    organization: Text = Field(description="Organization that issued the form")
    form_number: Text
    date: Day
    fields: list[FormField] = Field(description="Labeled fields in reading order, up to 30")


class Letter(BaseModel):
    """Fields of a formal letter."""

    sender_name: Text
    sender_organization: Text
    recipient_name: Text
    recipient_organization: Text
    date: Day
    subject: Text = Field(description="Subject or RE: line if present")
    summary: str = Field(description="One sentence on what the letter is about")


class Memo(BaseModel):
    """Fields of an internal memo."""

    sender: Text = Field(description="FROM line")
    recipients: list[str] = Field(description="TO line, one entry per person or group")
    cc: list[str]
    date: Day
    subject: Text
    summary: str = Field(description="One sentence on what the memo is about")


class Email(BaseModel):
    """Fields of a printed email."""

    sender: Text
    recipients: list[str]
    cc: list[str]
    sent: Text = Field(description="Sent date and time as printed")
    subject: Text
    summary: str = Field(description="One sentence on what the email is about")


class BudgetLine(BaseModel):
    category: str
    amount: Amount


class Budget(BaseModel):
    """Fields of a budget or financial planning table."""

    organization: Text
    title: Text
    period: Text = Field(description="Period or fiscal year covered, as printed")
    currency: Text = Field(description="ISO 4217 code if it can be determined, else null")
    total: Amount = Field(description="Grand total, if the table has one")
    lines: list[BudgetLine] = Field(description="Top-level budget lines, up to 30")


class Education(BaseModel):
    institution: str
    degree: Text
    year: Text


class Position(BaseModel):
    organization: str
    title: Text
    start: Text
    end: Text = Field(description='"present" if current')


class Resume(BaseModel):
    """Fields of a resume / CV."""

    name: Text
    email: Text
    phone: Text
    current_title: Text
    education: list[Education]
    experience: list[Position] = Field(description="Most recent first")


class Other(BaseModel):
    """Basic fields of a document that fits none of the intake types."""

    title: Text
    kind: str = Field(description="What the document is, e.g. advertisement, news article")
    date: Day
    summary: str = Field(description="One sentence on what the document is about")


SCHEMAS: dict[DocType, type[BaseModel]] = {
    DocType.INVOICE: Invoice,
    DocType.RECEIPT: Receipt,
    DocType.FORM: Form,
    DocType.LETTER: Letter,
    DocType.MEMO: Memo,
    DocType.EMAIL: Email,
    DocType.BUDGET: Budget,
    DocType.RESUME: Resume,
    DocType.OTHER: Other,
}

SYSTEM_PROMPT = """\
You extract structured data from scanned documents in a company's back-office intake \
queue. The results are entered into business systems without retyping, so accuracy \
matters more than completeness.

Rules:
- Copy names, addresses, numbers and identifiers exactly as printed, keeping spelling \
and capitalization. Join text that wraps over several lines with single spaces.
- Use null for anything that is not on the page or not legible. Never guess or fill in \
a plausible value.
- Dates: return YYYY-MM-DD. Read numeric dates in the document's own convention: day \
first in most countries, month first in the US. Use the address, currency or other \
dates on the page to decide. If a date can't be resolved to a full day, use null.
- Amounts: plain numbers, without currency symbols or thousands separators.
- Scans may be rotated, faded or annotated by hand. Read the printed document; ignore \
handwritten notes unless a field was filled in by hand.\
"""


@dataclass
class Extraction:
    doc_type: DocType
    fields: BaseModel
    model: str
    input_tokens: int
    output_tokens: int
    cache_write_tokens: int
    cache_read_tokens: int
    latency_s: float
    cost_usd: float | None
    request_id: str | None = None
    prompt_version: str = PROMPT_VERSION


def build_request(
    image_path: str,
    doc_type: DocType,
    *,
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
    max_edge: int = EXTRACT_MAX_EDGE,
) -> dict:
    """Keyword arguments for client.beta.messages.parse()."""
    return with_fallback(
        {
            "model": model,
            "max_tokens": 8192,  # line items on a long invoice can run to a few thousand tokens
            "system": [
                {"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}
            ],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        image_block(image_path, max_edge),
                        {
                            "type": "text",
                            "text": f"This document is a {doc_type.value}. Extract its fields.",
                        },
                    ],
                }
            ],
            "output_format": SCHEMAS[doc_type],
            "output_config": {"effort": effort},
        }
    )


def extract(
    client: anthropic.Anthropic,
    image_path: str,
    doc_type: DocType,
    *,
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
    max_edge: int = EXTRACT_MAX_EDGE,
) -> Extraction:
    request = build_request(image_path, doc_type, model=model, effort=effort, max_edge=max_edge)
    fields, stats = parse_call(client, request)
    return Extraction(doc_type=doc_type, fields=fields, **asdict(stats))
