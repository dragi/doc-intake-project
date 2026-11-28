"""Pydantic models shared across the pipeline."""

from typing import Literal

from pydantic import BaseModel, Field

from docclass.taxonomy import DocType

Split = Literal["fewshot", "dev", "test"]
Source = Literal["rvl_cdip", "sroie"]


class ReceiptFields(BaseModel):
    """Ground-truth fields SROIE provides for each receipt."""

    company: str | None = None
    date: str | None = None
    address: str | None = None
    total: str | None = None


class DocumentRecord(BaseModel):
    """One labeled document in a manifest."""

    id: str
    split: Split
    label: DocType
    source: Source
    source_label: str = Field(description="The label in the original dataset")
    path: str = Field(description="Image path relative to the project root")
    fields: ReceiptFields | None = Field(
        default=None, description="Ground-truth extraction fields, when the dataset has them"
    )


class ClassificationResult(BaseModel):
    """What the classifier returns for one document."""

    label: DocType
    confidence: float = Field(ge=0.0, le=1.0, description="How sure the model is, 0 to 1")
    reasoning: str = Field(description="One or two sentences on the visual cues used")
