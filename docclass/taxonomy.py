"""Document types the pipeline sorts intake documents into.

The descriptions are written for the model: they go into the classifier's system
prompt, so they say what distinguishes each type, not just what it is.
"""

from enum import StrEnum


class DocType(StrEnum):
    INVOICE = "invoice"
    RECEIPT = "receipt"
    FORM = "form"
    LETTER = "letter"
    MEMO = "memo"
    EMAIL = "email"
    BUDGET = "budget"
    RESUME = "resume"
    OTHER = "other"


DESCRIPTIONS: dict[DocType, str] = {
    DocType.INVOICE: (
        "A bill requesting payment: seller and buyer details, invoice number or date, "
        "line items with amounts, and an amount due. Issued before payment."
    ),
    DocType.RECEIPT: (
        "Proof of a completed purchase, usually a narrow point-of-sale printout: store "
        "name, items, total paid, payment method, often a cashier or terminal ID."
    ),
    DocType.FORM: (
        "A structured document with labeled fields, boxes or checkboxes to be filled in "
        "(applications, order forms, questionnaires with fill-in fields)."
    ),
    DocType.LETTER: (
        "Formal correspondence: letterhead or sender address, date, salutation "
        "('Dear ...'), body paragraphs, and a signature block."
    ),
    DocType.MEMO: (
        "Internal business note with a TO / FROM / DATE / SUBJECT (or RE:) header block, "
        "usually without a salutation or signature."
    ),
    DocType.EMAIL: (
        "A printed email: From / To / Sent or Date / Subject headers, often with "
        "addresses, forwarding or reply markers."
    ),
    DocType.BUDGET: (
        "Financial planning or reporting table: budget lines, categories, periods or "
        "fiscal years, planned vs. actual amounts. Not a bill for payment."
    ),
    DocType.RESUME: (
        "A person's CV: name, education, work history, positions held, publications or "
        "skills, often in reverse chronological order."
    ),
    DocType.OTHER: (
        "Anything that is not one of the types above, such as advertisements, news "
        "articles, scientific papers or reports, specifications, slides, or folder covers."
    ),
}

# RVL-CDIP label name -> our type. None means the class is left out of the dataset:
# "handwritten" and "questionnaire" overlap heavily with letter and form, so including
# them would test the dataset's labeling quirks rather than the classifier.
RVL_CDIP_MAP: dict[str, DocType | None] = {
    "letter": DocType.LETTER,
    "form": DocType.FORM,
    "email": DocType.EMAIL,
    "handwritten": None,
    "advertisement": DocType.OTHER,
    "scientific report": DocType.OTHER,
    "scientific publication": DocType.OTHER,
    "specification": DocType.OTHER,
    "file folder": DocType.OTHER,
    "news article": DocType.OTHER,
    "budget": DocType.BUDGET,
    "invoice": DocType.INVOICE,
    "presentation": DocType.OTHER,
    "questionnaire": None,
    "resume": DocType.RESUME,
    "memo": DocType.MEMO,
}


def taxonomy_prompt() -> str:
    """Render the taxonomy as a block of text for the system prompt."""
    return "\n".join(f"- {t.value}: {DESCRIPTIONS[t]}" for t in DocType)
