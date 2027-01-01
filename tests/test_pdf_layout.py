from __future__ import annotations

from io import BytesIO

from pypdf import PdfReader

from src.export import JobReportPDF, generate_pdf_report


def _extract_pages(pdf_bytes: bytes) -> list[str]:
    reader = PdfReader(BytesIO(pdf_bytes))
    return [page.extract_text() or "" for page in reader.pages]


def test_job_title_and_application_link_stay_on_same_page():
    jobs = [
        {
            "job_title": f"Backend Engineer Role {index}",
            "employer_name": "Example Corporation",
            "job_city": "Washington",
            "job_employment_type": "Full-time",
            "job_min_salary": 90000,
            "job_max_salary": 120000,
            "job_salary_currency": "USD",
            "job_salary_period": "YEAR",
            "job_apply_link": f"https://example.com/jobs/backend-engineer-role-{index}?source=careerly&tracking=long-application-link-{index}",
        }
        for index in range(1, 12)
    ]

    pdf_bytes = generate_pdf_report(jobs)
    assert pdf_bytes is not None
    pages = _extract_pages(pdf_bytes)

    for index in range(1, 12):
        title = f"{index}. Backend Engineer Role {index} @ Example Corporation"
        link_tail = f"tracking=long-application-link-{index}\n"
        pages_with_title = [page for page in pages if title in page]
        pages_with_link = [page for page in pages if link_tail in page]
        assert len(pages_with_title) == 1
        assert len(pages_with_link) == 1
        assert pages_with_title[0] is pages_with_link[0]


def test_job_report_header_resets_text_colour_to_black():
    pdf = JobReportPDF()
    pdf.careerly_font_family = "helvetica"
    pdf.add_page()
    pdf.set_text_color(0, 0, 180)

    # Call the header with a previous hyperlink colour active.
    pdf.header()

    # FPDF optimizes pure black to a grayscale device colour.
    color = pdf.text_color
    if hasattr(color, "g"):
        assert color.g == 0
    else:
        assert (color.r, color.g, color.b) == (0, 0, 0)
