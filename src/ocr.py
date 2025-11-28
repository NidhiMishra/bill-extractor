"""Thin wrapper around pytesseract to emit structured OCR tokens."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import pytesseract
from PIL import Image


@dataclass
class OCRToken:
    """Represents an extracted token with positional metadata."""

    text: str
    left: int
    top: int
    width: int
    height: int
    confidence: float

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    @property
    def center_y(self) -> float:
        return self.top + (self.height / 2)

    @property
    def center_x(self) -> float:
        return self.left + (self.width / 2)


def image_to_tokens(image_path: Path, *, min_confidence: float = 40.0) -> List[OCRToken]:
    """Runs OCR over the page image and returns filtered tokens."""

    if not image_path.exists():
        raise FileNotFoundError(f"Image path does not exist: {image_path}")

    with Image.open(image_path) as image:
        ocr_result = pytesseract.image_to_data(
            image,
            output_type=pytesseract.Output.DICT,
            config="--psm 6 --oem 3",
        )

    tokens: List[OCRToken] = []
    for idx, text in enumerate(ocr_result["text"]):
        cleaned_text = text.strip()
        if not cleaned_text:
            continue

        confidence = float(ocr_result["conf"][idx])
        if confidence < min_confidence:
            continue

        token = OCRToken(
            text=cleaned_text,
            left=int(ocr_result["left"][idx]),
            top=int(ocr_result["top"][idx]),
            width=int(ocr_result["width"][idx]),
            height=int(ocr_result["height"][idx]),
            confidence=confidence,
        )
        tokens.append(token)

    return tokens
