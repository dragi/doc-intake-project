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


# reasoning comes first on purpose: the model writes fields in schema order, so it
# names its evidence before committing to a label. The docstring below is sent to the
# model as the schema description, so it is written for the model.
class ClassificationResult(BaseModel):
    """Classification of one intake document."""

    reasoning: str = Field(description="One or two sentences on the visual cues used")
    label: DocType
    confidence: float = Field(ge=0.0, le=1.0, description="Probability the label is correct")
