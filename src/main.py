"""FastAPI application exposing the /extract-bill-data endpoint."""
from __future__ import annotations

import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import List

from fastapi import FastAPI, HTTPException

from .document_loader import (
    DocumentDownloadError,
    UnsupportedDocumentTypeError,
    download_document,
    render_document_to_images,
)
from .llm import refine_with_llm
from .models import (
    BillItem,
    ExtractionRequest,
    ExtractionResponse,
    ExtractionResponseData,
    PageLineItems,
    TokenUsage,
)
from .ocr import image_to_tokens
from .parser import detect_page_type, extract_bill_items

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="Bill Extraction Service",
    version="0.1.0",
    description="Extracts structured bill line items from invoice documents.",
)


@app.post("/extract-bill-data", response_model=ExtractionResponse)
async def extract_bill_data(payload: ExtractionRequest) -> ExtractionResponse:
    """Endpoint entrypoint for extracting bill data from a remote document."""

    with TemporaryDirectory() as temp_dir:
        working_dir = Path(temp_dir)
        pages_dir = working_dir / "pages"
        pages_dir.mkdir(parents=True, exist_ok=True)

        try:
            document_path = download_document(str(payload.document), working_dir)
        except DocumentDownloadError as download_error:
            raise HTTPException(status_code=400, detail=str(download_error)) from download_error
        except UnsupportedDocumentTypeError as type_error:
            raise HTTPException(status_code=422, detail=str(type_error)) from type_error
        except Exception as unexpected_error:  # pragma: no cover - defensive safeguard
            LOGGER.exception("Unexpected failure while downloading document")
            raise HTTPException(status_code=500, detail="Unable to download document") from unexpected_error

        try:
            page_images = render_document_to_images(document_path, pages_dir)
        except UnsupportedDocumentTypeError as type_error:
            raise HTTPException(status_code=422, detail=str(type_error)) from type_error
        except Exception as unexpected_error:  # pragma: no cover - defensive safeguard
            LOGGER.exception("Unexpected failure while rendering document")
            raise HTTPException(status_code=500, detail="Unable to render document") from unexpected_error

        if not page_images:
            raise HTTPException(status_code=500, detail="Document did not yield any renderable pages")

        pagewise_results: List[PageLineItems] = []
        total_item_count = 0

        for index, page_path in enumerate(page_images, start=1):
            try:
                tokens = image_to_tokens(page_path)
            except Exception as ocr_error:  # pragma: no cover - OCR errors are environment specific
                LOGGER.exception("OCR failed for page %s", index)
                raise HTTPException(status_code=500, detail=f"OCR failed for page {index}") from ocr_error

            bill_items: List[BillItem] = extract_bill_items(tokens)
            page_type = detect_page_type(tokens)

            total_item_count += len(bill_items)
            pagewise_results.append(
                PageLineItems(
                    page_no=str(index),
                    page_type=page_type,
                    bill_items=bill_items,
                )
            )

    token_usage = TokenUsage()

    if payload.mode == "llm":
        try:
            refined_pages, refined_total, usage = refine_with_llm(pagewise_results)
        except Exception as llm_error:  # pragma: no cover - depends on external API
            LOGGER.exception("LLM refinement failed")
            raise HTTPException(status_code=502, detail="LLM refinement failed") from llm_error

        pagewise_results = refined_pages
        total_item_count = refined_total
        token_usage = usage

    return ExtractionResponse(
        is_success=True,
        token_usage=token_usage,
        data=ExtractionResponseData(
            pagewise_line_items=pagewise_results,
            total_item_count=total_item_count,
        ),
    )
