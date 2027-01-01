"""PDF text extraction helpers for Careerly AI."""

from __future__ import annotations

import io
import logging
from typing import BinaryIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError

logger = logging.getLogger(__name__)

_EMPTY_PDF_ERROR = (
    "Error: The uploaded PDF is empty. Please upload a valid PDF resume."
)
_NO_PAGES_ERROR = "Error: The PDF has no pages. Please upload a valid PDF resume."
_NO_TEXT_ERROR = (
    "Error: No text could be extracted from this PDF. It might be scanned or "
    "image-only. Please upload a valid text-based PDF resume."
)
_INVALID_PDF_ERROR = (
    "Error: The file is not a valid PDF or is corrupted. "
    "Please upload a valid PDF resume."
)
_ENCRYPTED_PDF_ERROR = (
    "Error: This PDF is password-protected. Please upload an unlocked PDF resume."
)


def _prepare_stream(pdf_file: BinaryIO | bytes | bytearray):
    """Return a seekable stream, its size, and the original stream position."""
    if isinstance(pdf_file, (bytes, bytearray)):
        stream = io.BytesIO(bytes(pdf_file))
        return stream, len(pdf_file), None

    if not hasattr(pdf_file, "read"):
        raise TypeError("Expected a file-like object or PDF bytes.")

    original_position = None
    try:
        original_position = pdf_file.tell()
        pdf_file.seek(0, 2)
        file_size = pdf_file.tell()
        pdf_file.seek(0)
        return pdf_file, file_size, original_position
    except (AttributeError, OSError, io.UnsupportedOperation):
        content = pdf_file.read()
        if not isinstance(content, (bytes, bytearray)):
            raise TypeError("The PDF stream must return bytes.")
        stream = io.BytesIO(bytes(content))
        return stream, len(content), None


def extract_text_from_pdf(pdf_file: BinaryIO | bytes | bytearray) -> str:
    """Extract text from a PDF stream or bytes.

    Returns extracted text, or a stable user-facing error string. The original
    position of seekable streams is restored so callers can reuse uploads.
    """
    stream = None
    original_position = None

    try:
        stream, file_size, original_position = _prepare_stream(pdf_file)
        if file_size == 0:
            return _EMPTY_PDF_ERROR

        reader = PdfReader(stream, strict=False)
        if reader.is_encrypted:
            try:
                decrypt_result = reader.decrypt("")
            except Exception:
                decrypt_result = 0
            if not decrypt_result:
                return _ENCRYPTED_PDF_ERROR

        if len(reader.pages) == 0:
            return _NO_PAGES_ERROR

        extracted_pages: list[str] = []
        for page_number, page in enumerate(reader.pages, start=1):
            try:
                page_text = page.extract_text()
            except Exception:
                logger.warning(
                    "Could not extract text from PDF page %s.", page_number,
                    exc_info=True,
                )
                continue

            if page_text:
                extracted_pages.append(page_text)

        cleaned_text = "\n".join(extracted_pages).strip()
        if not cleaned_text:
            return _NO_TEXT_ERROR

        return cleaned_text

    except PdfReadError:
        return _INVALID_PDF_ERROR
    except (OSError, ValueError, TypeError) as exc:
        logger.warning("PDF could not be read: %s", exc, exc_info=True)
        return _INVALID_PDF_ERROR
    except Exception as exc:
        logger.exception("Unexpected error while reading uploaded PDF.")
        return (
            "Error: An unexpected error occurred while reading the PDF: "
            f"{exc}. Please upload a valid PDF resume."
        )
    finally:
        if stream is not None and original_position is not None:
            try:
                stream.seek(original_position)
            except (AttributeError, OSError, io.UnsupportedOperation):
                pass
