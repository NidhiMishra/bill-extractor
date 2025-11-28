# Bill Extraction Service

FastAPI-based microservice that downloads remote invoice documents (PDFs or images), runs OCR using Tesseract, clusters text into line items, and returns structured billing detail.

## Prerequisites

- Python 3.11+
- [Tesseract OCR](https://tesseract-ocr.github.io/) runtime on the host machine. On macOS you can install it with `brew install tesseract`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# required only for LLM mode
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-4.1-mini"
```

## Running the API

```bash
uvicorn src.main:app --reload
```

The service exposes a single endpoint:

- `POST /extract-bill-data`

### Request Body

```json
{
  "document": "https://example.com/sample_invoice.pdf",
  "mode": "llm"
}
```

### Response Shape

```json
{
  "is_success": true,
  "token_usage": {
    "total_tokens": 0,
    "input_tokens": 0,
    "output_tokens": 0
  },
  "data": {
    "pagewise_line_items": [
      {
        "page_no": "1",
        "page_type": "Bill Detail",
        "bill_items": [
          {
            "item_name": "Item description from the bill",
            "item_amount": 123.45,
            "item_rate": 41.15,
            "item_quantity": 3.0
          }
        ]
      }
    ],
    "total_item_count": 1
  }
}
```

Each page is processed independently. The extractor attempts to:

- Preserve item descriptions exactly as they appear.
- Extract numeric columns for quantity, rate, and amount when aligned in the source.
- Surface summary rows (sub-total / total) when they are rendered on the bill.

## Implementation Notes

- Documents are downloaded to a temporary directory, rendered to page images using [PyMuPDF](https://pymupdf.readthedocs.io/).
- OCR tokens are produced via `pytesseract.image_to_data` with confidence filtering to reduce noise.
- Tokens are grouped into visual lines based on vertical proximity. Numeric columns are identified heuristically (right-aligned values on the line) and mapped to quantity/rate/amount slots.
- When `mode` is set to `llm`, the raw extraction is passed to an OpenAI model (`OPENAI_MODEL`, default `gpt-4.1-mini`) that cleans noisy entries and returns canonical JSON. Token usage from this call is surfaced in the response.
- Page type is detected with simple keyword heuristics (Bill Detail, Final Bill, Pharmacy).

## Repository Structure

```
src/
  document_loader.py   # Download helpers + document rendering
  main.py              # FastAPI application definition
  models.py            # Pydantic request/response schemas
  ocr.py               # OCR tokenization utilities
  parser.py            # Token grouping and line-item extraction
```

## Future Enhancements

- Integrate layout-aware models (LayoutLM, Donut) for more robust tabular extraction.
- Add caching to avoid reprocessing the same document URL.
- Produce confidence scores per line item, allowing downstream quality checks.
- Extend LangGraph-based orchestration for more complex multi-model pipelines.
