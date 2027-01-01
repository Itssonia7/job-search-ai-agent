"""Company research helpers for Careerly AI."""

from __future__ import annotations

from src.gemini_client import (
    generate_text,
    get_gemini_api_key,
    is_rate_limit_error,
)


def get_company_facts_from_jobs(company_name: str, jobs_list: list[dict]) -> dict:
    """Extract factual company details from matching job-search results."""
    factual_info = {
        "found": False,
        "employer_name": company_name,
        "locations": set(),
        "job_titles": set(),
        "employer_website": None,
        "job_types": set(),
    }

    normalized_company_name = (company_name or "").casefold()
    for job in jobs_list:
        employer = job.get("employer_name") or ""
        if normalized_company_name and normalized_company_name in employer.casefold():
            factual_info["found"] = True
            factual_info["employer_name"] = employer

            city = job.get("job_city")
            state = job.get("job_state")
            country = job.get("job_country")
            location_parts = [part for part in (city, state, country) if part]
            if location_parts:
                factual_info["locations"].add(", ".join(location_parts))

            title = job.get("job_title")
            if title:
                factual_info["job_titles"].add(title)

            website = job.get("employer_website")
            if website:
                factual_info["employer_website"] = website

            employment_type = job.get("job_employment_type")
            if employment_type:
                factual_info["job_types"].add(employment_type)

    factual_info["locations"] = sorted(factual_info["locations"])
    factual_info["job_titles"] = sorted(factual_info["job_titles"])
    factual_info["job_types"] = sorted(factual_info["job_types"])
    return factual_info


def generate_company_insights(company_name: str) -> str:
    """Generate an AI-assisted company overview and career insights."""
    if not get_gemini_api_key():
        return "⚠️ Gemini API key not configured. Cannot fetch AI insights."

    prompt = f"""
You are a corporate research analyst and professional career advisor.
Provide a detailed company research overview for: "{company_name}".

Please structure the output with the following markdown headings:

## Company Overview
A concise summary of what the company does, its mission, and its size.

## Industry & Sector
State the primary industry and sectors they operate in.

## Culture & Values
Highlight key cultural traits, workplace environment, and corporate values based on public information.

## AI-Generated Career Insights
- What are the growth prospects for professionals entering this company?
- What are the key skills they look for?
- Suggestions for someone applying here.

## Interview Preparation Tips
Specific, actionable advice on what to expect in their interview process and how to prepare.

Please make sure the response is concise and professional.
"""

    try:
        return generate_text(prompt)
    except Exception as exc:
        if is_rate_limit_error(exc):
            return "⚠️ **AI Rate Limit Exceeded**: Gemini rate limit was reached. Please wait a minute and try again."
        return f"⚠️ **AI Insight Error**: Could not generate insights: {exc}"
