"""Pydantic models for request and response payloads."""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, HttpUrl


class ExtractionRequest(BaseModel):
    """Payload for the extract-bill-data endpoint."""

    document: HttpUrl = Field(..., description="Publicly accessible document URL")
    mode: Literal["baseline", "llm"] = Field(
        "baseline",
        description="Extraction strategy to apply. Use 'llm' to enable LLM post-processing.",
    )


class TokenUsage(BaseModel):
    """Tracks aggregate token consumption across model calls."""

    total_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class BillItem(BaseModel):
    """Represents a single line item captured from the bill."""

    item_name: str
    item_amount: Optional[float] = None
    item_rate: Optional[float] = None
    item_quantity: Optional[float] = None


class PageLineItems(BaseModel):
    """Holds extracted line items per page."""

    page_no: str
    page_type: str
    bill_items: List[BillItem]


class ExtractionResponseData(BaseModel):
    """Encapsulates structured extraction data."""

    pagewise_line_items: List[PageLineItems]
    total_item_count: int


class ExtractionResponse(BaseModel):
    """API response schema."""

    is_success: bool
    token_usage: TokenUsage
    data: ExtractionResponseData
