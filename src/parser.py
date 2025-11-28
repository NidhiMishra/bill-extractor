"""Utilities to cluster OCR tokens and map them to bill line items."""
from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import mean
from typing import Iterable, List, Optional

from .models import BillItem
from .ocr import OCRToken

_NUMERIC_PATTERN = re.compile(r"^[^0-9-]*([-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|[-+]?\d+(?:\.\d+)?)[^0-9]*$")
_HEADER_KEYWORDS = {"description", "item", "particular", "qty", "quantity", "rate", "price", "amount", "hsn"}


@dataclass
class ParsedLine:
    """Aggregates tokens that fall on the same visual line."""

    tokens: List[OCRToken]

    @property
    def text(self) -> str:
        return " ".join(token.text for token in sorted(self.tokens, key=lambda tok: tok.left)).strip()

    @property
    def average_height(self) -> float:
        return mean(token.height for token in self.tokens)

    @property
    def center_y(self) -> float:
        return mean(token.center_y for token in self.tokens)


def _group_tokens_by_line(tokens: Iterable[OCRToken]) -> List[ParsedLine]:
    sorted_tokens = sorted(tokens, key=lambda tok: tok.center_y)
    lines: List[ParsedLine] = []

    for token in sorted_tokens:
        if not token.text.strip():
            continue

        matched_line: Optional[ParsedLine] = None
        for line in lines:
            vertical_gap = abs(line.center_y - token.center_y)
            tolerance = max(line.average_height, token.height) * 0.6
            if vertical_gap <= max(tolerance, 8):
                line.tokens.append(token)
                matched_line = line
                break

        if not matched_line:
            lines.append(ParsedLine(tokens=[token]))

    for line in lines:
        line.tokens.sort(key=lambda token: token.left)

    return lines


def _clean_numeric(text: str) -> Optional[float]:
    match = _NUMERIC_PATTERN.match(text.replace("₹", "").replace("Rs.", "").replace("Rs", ""))
    if not match:
        return None

    candidate = match.group(1)
    normalized = candidate.replace(",", "")
    try:
        return float(normalized)
    except ValueError:
        return None


def _is_header_line(text: str) -> bool:
    lowered = text.lower()
    if any(char.isdigit() for char in lowered):
        return False
    keyword_hits = sum(1 for keyword in _HEADER_KEYWORDS if keyword in lowered)
    return keyword_hits >= 2 or (keyword_hits == 1 and len(lowered.split()) <= 4)



def extract_bill_items(tokens: Iterable[OCRToken]) -> List[BillItem]:
    """Transforms OCR tokens into structured bill line items."""

    parsed_lines = _group_tokens_by_line(tokens)
    bill_items: List[BillItem] = []

    for line in parsed_lines:
        raw_text = line.text
        if not raw_text:
            continue
        if _is_header_line(raw_text):
            continue

        numeric_tokens = [token for token in line.tokens if _clean_numeric(token.text) is not None]
        if not numeric_tokens:
            continue

        numeric_tokens.sort(key=lambda token: token.left)
        amount_token = numeric_tokens[-1]
        rate_token = numeric_tokens[-2] if len(numeric_tokens) >= 2 else None
        quantity_token = numeric_tokens[-3] if len(numeric_tokens) >= 3 else None

        name_tokens = [token for token in line.tokens if token.left < amount_token.left and token not in numeric_tokens]
        item_name = " ".join(token.text for token in name_tokens).strip() or raw_text

        # Skip lines that only contain numeric details.
        if not item_name.strip():
            continue

        bill_items.append(
            BillItem(
                item_name=item_name,
                item_amount=_clean_numeric(amount_token.text),
                item_rate=_clean_numeric(rate_token.text) if rate_token else None,
                item_quantity=_clean_numeric(quantity_token.text) if quantity_token else None,
            )
        )

    return bill_items


def detect_page_type(tokens: Iterable[OCRToken]) -> str:
    """Attempts to classify the page type using simple keyword heuristics."""

    document_text = " ".join(token.text for token in tokens).lower()
    if "pharmacy" in document_text:
        return "Pharmacy"
    if "final bill" in document_text or "invoice summary" in document_text:
        return "Final Bill"
    return "Bill Detail"
