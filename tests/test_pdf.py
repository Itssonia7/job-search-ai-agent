"""Regression tests for PDF reading and Unicode-safe PDF exports."""

from __future__ import annotations

from io import BytesIO

import pytest
from fpdf import FPDF
from pypdf import PdfReader

from src.export import generate_pdf_report, generate_resume_pdf
from src.pdf_reader import extract_text_from_pdf


def _make_text_pdf(text: str = "Careerly PDF test") -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("helvetica", size=12)
    pdf.multi_cell(0, 8, text)
    return bytes(pdf.output())


def test_extract_text_from_valid_pdf_bytes() -> None:
    result = extract_text_from_pdf(_make_text_pdf("Python developer"))
    assert "Python developer" in result


def test_extract_text_from_valid_pdf_stream_restores_position() -> None:
    stream = BytesIO(_make_text_pdf("Stream position test"))
    stream.seek(7)
    original_position = stream.tell()

    result = extract_text_from_pdf(stream)

    assert "Stream position test" in result
    assert stream.tell() == original_position


def test_extract_text_rejects_empty_pdf() -> None:
    assert "PDF is empty" in extract_text_from_pdf(b"")


def test_extract_text_rejects_corrupt_pdf() -> None:
    result = extract_text_from_pdf(b"this is not a PDF")
    assert "not a valid PDF" in result or "unexpected error" in result.lower()


def test_extract_text_handles_pdf_with_no_text() -> None:
    pdf = FPDF()
    pdf.add_page()
    result = extract_text_from_pdf(bytes(pdf.output()))
    assert "No text could be extracted" in result


def test_generate_job_report_handles_rupee_symbol() -> None:
    result = generate_pdf_report([
        {
            "job_title": "Python Engineer",
            "employer_name": "Careerly",
            "job_city": "Pune",
            "job_employment_type": "Full-time",
            "job_min_salary": 800000,
            "job_max_salary": 1200000,
            "job_salary_currency": "INR",
            "job_salary_period": "YEAR",
            "job_apply_link": "https://example.com/apply",
        }
    ])

    assert isinstance(result, bytes)
    assert result.startswith(b"%PDF")
    extracted = "\n".join(
        page.extract_text() or "" for page in PdfReader(BytesIO(result)).pages
    )
    assert "Python Engineer" in extracted
    assert "Pune" in extracted
    assert "INR" in extracted or "₹" in extracted


def test_generate_resume_pdf_handles_rupee_and_curly_punctuation() -> None:
    result = generate_resume_pdf(
        "# Sonia\n\n## Projects\n- Built an AI tool — ₹8 LPA\n"
        "- Improved resume quality by 25%"
    )

    assert isinstance(result, bytes)
    assert result.startswith(b"%PDF")
    extracted = "\n".join(
        page.extract_text() or "" for page in PdfReader(BytesIO(result)).pages
    )
    assert "Sonia" in extracted
    assert "Projects" in extracted
    assert "INR" in extracted or "₹" in extracted


def test_generate_job_report_with_empty_job_list() -> None:
    result = generate_pdf_report([])
    assert isinstance(result, bytes)
    extracted = "\n".join(
        page.extract_text() or "" for page in PdfReader(BytesIO(result)).pages
    )
    assert "No jobs to report" in extracted


def test_export_falls_back_safely_when_no_unicode_font_is_available(monkeypatch) -> None:
    import src.export as export_module

    monkeypatch.setattr(export_module, "_find_unicode_font_pair", lambda: None)
    result = export_module.generate_pdf_report([
        {
            "job_title": "Analyst",
            "employer_name": "Example Co",
            "job_min_salary": 500000,
            "job_max_salary": 700000,
            "job_salary_currency": "INR",
            "job_salary_period": "YEAR",
        }
    ])

    assert isinstance(result, bytes)
    extracted = "\n".join(
        page.extract_text() or "" for page in PdfReader(BytesIO(result)).pages
    )
    assert "INR" in extracted


def test_generate_resume_pdf_wraps_long_lines() -> None:
    long_line = "A detailed engineering achievement " * 35
    result = generate_resume_pdf(f"# Resume\n{long_line}")
    assert isinstance(result, bytes)
    assert len(PdfReader(BytesIO(result)).pages) >= 1
