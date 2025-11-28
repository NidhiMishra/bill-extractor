"""LLM helpers to refine OCR-derived bill line items."""
from __future__ import annotations

import json
import logging
import os
from typing import List, Tuple

from openai import OpenAI, OpenAIError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .models import ExtractionResponseData, PageLineItems, TokenUsage

LOGGER = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You clean OCR extracted invoice data. "
    "Given noisy line items you must return a strict JSON object with keys "
    "`pagewise_line_items` (list of pages) and `total_item_count` (integer). "
    "For each page preserve `page_no`, infer `page_type`, and produce `bill_items` "
    "containing `item_name`, `item_amount`, `item_rate`, and `item_quantity`. "
    "Use the text exactly as it appears in the document when possible, but drop lines "
    "that are clearly part of JSON fragments, headers, or formatting artifacts. "
    "Ensure numeric fields are floats, omit values you cannot determine (use null). "
    "Do not add commentary. Respond with JSON only."
)

_DEFAULT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4.1-mini")


def _build_prompt(pages: List[PageLineItems]) -> str:
    raw_payload = {
        "pagewise_line_items": [page.model_dump() for page in pages],
    }
    return (
        "Here is the OCR-derived data in JSON. Clean and deduplicate the entries so that "
        "each bill item reflects a real line item from the invoice. Remove any fragments "
        "that look like instructions or JSON syntax. Ensure totals are not double-counted.\n"
        "```json\n"
        + json.dumps(raw_payload, ensure_ascii=False, indent=2)
        + "\n```"
    )


def _extract_json(content: str) -> str:
    content = content.strip()
    if content.startswith("```"):
        first_break = content.find("\n")
        if first_break != -1:
            content = content[first_break + 1 :]
        if content.endswith("```"):
            content = content[:-3]
    return content.strip()


_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY environment variable is required for LLM mode")
        _client = OpenAI(api_key=api_key)
    return _client


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(OpenAIError),
)
def _call_llm(prompt: str, model: str) -> Tuple[str, TokenUsage]:
    client = _get_client()
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )

    usage = TokenUsage(
        total_tokens=response.usage.total_tokens if response.usage else 0,
        input_tokens=response.usage.prompt_tokens if response.usage else 0,
        output_tokens=response.usage.completion_tokens if response.usage else 0,
    )

    message_content = response.choices[0].message.content if response.choices else ""
    if not message_content:
        raise RuntimeError("LLM returned empty response")

    return message_content, usage


def refine_with_llm(pages: List[PageLineItems]) -> Tuple[List[PageLineItems], int, TokenUsage]:
    """Invoke the LLM to sanitize and consolidate the extracted line items."""

    prompt = _build_prompt(pages)
    try:
        raw_content, usage = _call_llm(prompt, _DEFAULT_MODEL)
    except Exception:
        LOGGER.exception("LLM refinement failed; falling back to baseline output")
        raise

    cleaned_json = _extract_json(raw_content)

    try:
        parsed_payload = json.loads(cleaned_json)
    except json.JSONDecodeError as exc:  # pragma: no cover - defensive
        LOGGER.error("LLM returned invalid JSON: %s", cleaned_json)
        raise RuntimeError("LLM returned invalid JSON") from exc

    data = ExtractionResponseData.model_validate(parsed_payload)
    return data.pagewise_line_items, data.total_item_count, usage
