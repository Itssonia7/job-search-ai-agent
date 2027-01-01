from __future__ import annotations

from io import BytesIO

from pypdf import PdfReader

from src.export import generate_pdf_report


def test_application_link_label_stays_together_and_left_aligned() -> None:
    long_url = (
        "https://example.com/careers/job-details?id=15030126_en&title="
        "Senior+Java+Backend+Developer+6666637&source=careerly"
    )
    pdf_bytes = generate_pdf_report(
        [
            {
                "job_title": "Senior Java Backend Developer",
                "employer_name": "Example Corporation",
                "job_city": "Arlington",
                "job_employment_type": "Full-time",
                "job_apply_link": long_url,
            }
        ]
    )

    assert pdf_bytes is not None
    reader = PdfReader(BytesIO(pdf_bytes))
    extracted_text = reader.pages[0].extract_text() or ""
    extracted_lines = [line.strip() for line in extracted_text.splitlines()]

    assert "Apply link:" in extracted_lines
    assert "Apply\nlink:" not in extracted_text
    assert long_url in extracted_text

    annotations = reader.pages[0].get("/Annots", [])
    link_uris = []
    for annotation_ref in annotations:
        annotation = annotation_ref.get_object()
        action = annotation.get("/A")
        if action and action.get("/URI"):
            link_uris.append(str(action["/URI"]))
    assert long_url in link_uris
