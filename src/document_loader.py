"""Helpers to download documents and render them as page images."""
from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import List
from urllib.parse import urlparse

import fitz  # type: ignore
import requests
from PIL import Image

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


class DocumentDownloadError(Exception):
    """Raised when a remote document cannot be retrieved or saved."""


class UnsupportedDocumentTypeError(Exception):
    """Raised when the document type is not supported for OCR processing."""


def _normalize_extension(ext: str | None) -> str:
    if not ext:
        return ""
    ext = ext.lower()
    if ext == ".jpeg":
        return ".jpg"
    return ext


def _guess_extension(url: str, content_type: str | None) -> str:
    parsed = urlparse(url)
    ext = _normalize_extension(Path(parsed.path).suffix)
    if ext in ALLOWED_EXTENSIONS:
        return ext
    if content_type:
        guessed = mimetypes.guess_extension(content_type.split(";")[0].strip())
        guessed = _normalize_extension(guessed)
        if guessed in ALLOWED_EXTENSIONS:
            return guessed
    return ""


def download_document(url: str, destination_dir: Path) -> Path:
    """Downloads the remote invoice and returns the local path."""

    try:
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()
    except requests.RequestException as exc:  # pragma: no cover - network errors
        raise DocumentDownloadError(f"Failed to download document: {exc}") from exc

    extension = _guess_extension(url, response.headers.get("Content-Type"))
    if not extension:
        raise UnsupportedDocumentTypeError("Unable to infer document type from URL or headers")

    output_path = destination_dir / f"source{extension}"
    with output_path.open("wb") as file_handle:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                file_handle.write(chunk)

    return output_path


def _pdf_to_images(pdf_path: Path, output_dir: Path) -> List[Path]:
    document = fitz.open(pdf_path)
    image_paths: List[Path] = []
    scale_matrix = fitz.Matrix(2, 2)  # upscale to aid OCR quality

    try:
        for page_index in range(document.page_count):
            page = document.load_page(page_index)
            pix = page.get_pixmap(matrix=scale_matrix, alpha=False)
            image_path = output_dir / f"page_{page_index + 1:03d}.png"
            pix.save(image_path)  # type: ignore[arg-type]
            image_paths.append(image_path)
    finally:
        document.close()

    return image_paths


def _image_to_png(image_path: Path, output_dir: Path) -> List[Path]:
    with Image.open(image_path) as image:
        rgb_image = image.convert("RGB")
        output_path = output_dir / "page_001.png"
        rgb_image.save(output_path, format="PNG")
    return [output_path]


def render_document_to_images(document_path: Path, output_dir: Path) -> List[Path]:
    """Renders the document (pdf/image) into a list of page images."""

    extension = document_path.suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise UnsupportedDocumentTypeError(f"Unsupported document type: {extension}")

    if extension == ".pdf":
        return _pdf_to_images(document_path, output_dir)

    return _image_to_png(document_path, output_dir)
